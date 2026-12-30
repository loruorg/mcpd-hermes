"""A Hermes of its own for each group of tests: home folder, config, and the plugin installed from git."""

import json
import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from stubs import Model

ROOT = Path(__file__).parent.parent.parent
HERMES = os.environ.get("HERMES", "hermes")
MCPD = os.environ["MCPD_TEST_ENDPOINT"]
"""A daemon without keys. The tests read their runs back from it."""


def call(url, body=None, key=None):
    headers = {"content-type": "application/json"}
    if key:
        headers["authorization"] = f"Bearer {key}"
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=60) as response:
        return json.load(response)


def until(ready, seconds=60):
    end = time.monotonic() + seconds
    while True:
        found = ready()
        if found or time.monotonic() > end:
            return found
        time.sleep(0.25)


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class Run:
    """One trace, read back from mcpd."""

    def __init__(self, detail):
        if folder := os.environ.get("KEEP_RUNS"):
            Path(folder).mkdir(exist_ok=True)
            (Path(folder) / f"{detail['trace']['trace_id']}.json").write_text(json.dumps(detail, indent=1))
        self.trace = detail["trace"]
        self.spans = detail["spans"]
        (self.root,) = [span for span in self.spans if span["is_root"]]
        self.text = json.dumps(detail)

    def named(self, name):
        return [span for span in self.spans if span["name"] == name]

    def under(self, parent):
        return [span for span in self.spans if span.get("parent_span_id") == parent["span_id"]]


class Hermes:
    def __init__(self, folder, model, project, config=None, env=None):
        self.home = folder / "home"
        self.work = folder / "work"
        self.project = project
        self.gateway = None
        self.port = free_port()
        self.home.mkdir(parents=True)
        self.work.mkdir()
        (self.work / "a.txt").write_text("alpha\n")
        (self.work / "b.txt").write_text("beta\n")
        inherited = {key: value for key, value in os.environ.items() if not key.startswith("MCPD_")}
        self.env = {
            **inherited,
            "HERMES_HOME": str(self.home),
            "MCPD_ENDPOINT": MCPD,
            "MCPD_PROJECT": project,
            "NO_COLOR": "1",
            **(env or {}),
        }
        settings = {
            "model": {
                "provider": "custom",
                "default": "stub-1",
                "base_url": f"{model.url}/v1",
                "api_key": "stub",
                "context_length": 200_000,
            },
            "terminal": {"cwd": str(self.work)},
            **(config or {}),
        }
        (self.home / "config.yaml").write_text(json.dumps(settings))  # JSON is YAML
        self.cli("plugins", "install", f"file://{ROOT}", "--enable")

    def run(self, *args, timeout=180):
        done = subprocess.run(
            [HERMES, *args],
            env=self.env,
            cwd=self.work,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        print(f"$ hermes {' '.join(args)}\n{done.stdout}{done.stderr}")
        return done

    def cli(self, *args):
        done = self.run(*args)
        assert done.returncode == 0, done.stdout + done.stderr
        return done.stdout

    def start(self):
        """The gateway, with the API server on."""
        self.env |= {
            "API_SERVER_ENABLED": "true",
            "API_SERVER_KEY": "test-key-for-the-api-server",
            "API_SERVER_PORT": str(self.port),
        }
        self.output = (self.home / "gateway-output.txt").open("w")
        self.gateway = subprocess.Popen(
            [HERMES, "gateway", "run"],
            env=self.env,
            cwd=self.work,
            stdin=subprocess.DEVNULL,
            stdout=self.output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        def up():
            assert self.gateway.poll() is None, self.log()
            try:
                return call(f"http://127.0.0.1:{self.port}/health")
            except OSError:
                return None

        assert until(up, 120), self.log()

    def stop(self):
        if self.gateway is None:
            self.run("gateway", "stop", "--yes")  # `hermes -z` leaves one in the background
        elif self.gateway.poll() is None:
            self.gateway.send_signal(signal.SIGTERM)
            try:
                self.gateway.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(self.gateway.pid, signal.SIGKILL)
                raise

    def api(self, path, body=None):
        return call(f"http://127.0.0.1:{self.port}/v1/{path}", body, self.env["API_SERVER_KEY"])

    def finish(self, run_id):
        ended = ("completed", "failed", "cancelled", "interrupted")
        return until(lambda: (state := self.api(f"runs/{run_id}"))["status"] in ended and state, 120)

    def log(self):
        files = [*self.home.glob("logs/*.log"), *self.home.glob("gateway-output.txt")]
        return "\n".join(f"== {file.name}\n{file.read_text(errors='replace')}" for file in files)

    def lines(self):
        """What the plugin wrote to the logs, each line once."""
        found = [line for line in self.log().splitlines() if " mcpd: " in line]
        return sorted({line.partition(" mcpd: ")[2] for line in found}), found

    def runs(self, count=1, project=None):
        """The runs of this project, oldest first, once `count` of them are over."""
        where = f"project={project or self.project}"

        def over():
            found = call(f"{MCPD}/v1/api/traces?{where}&limit=100")["traces"]
            return found if len([one for one in found if one.get("end_time")]) >= count else None

        found = until(over)
        assert found, f"no {count} ended runs in {where}\n{self.log()[-6000:]}"
        found.sort(key=lambda one: one["start_time"])
        return [Run(call(f"{MCPD}/v1/api/traces/{one['trace_id']}?{where}")) for one in found]


@pytest.fixture(scope="session")
def model():
    stub = Model()
    yield stub
    stub.close()


@pytest.fixture
def hermes(tmp_path, model, request):
    """Makes a Hermes. The project in mcpd has the name of the test."""
    made = []

    def make(**more):
        name = "".join(part if part.isalnum() else "-" for part in request.node.name)
        one = Hermes(tmp_path / str(len(made)), model, f"{name}-{int(time.time())}", **more)
        made.append(one)
        return one

    yield make
    for one in made:
        one.stop()
