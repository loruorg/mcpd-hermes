"""Loads the plugin the way Hermes does, and gives it an mcpd that keeps what it gets."""

import gzip
import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from hermes_sdk.services import SessionOrigin
from hermes_sdk.testing import FakePolicy, FakeRedaction, FakeServices, FakeSession, TestHost

ROOT = Path(__file__).parent.parent.parent
SECRET = "sk-live-secret"


def load():
    spec = importlib.util.spec_from_file_location(
        "mcpd_hermes", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["mcpd_hermes"] = module
    spec.loader.exec_module(module)
    return module


MODULE = load()


class Mcpd:
    """Keeps the newest state of each span, as mcpd does."""

    def __init__(self):
        self.spans = {}
        self.keys = []
        self.batches = 0
        self.status = 200
        self.changed = threading.Condition()
        keeper = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["content-length"]))
                batch = json.loads(gzip.decompress(body))
                with keeper.changed:
                    keeper.batches += 1
                    keeper.keys.append(self.headers.get("authorization"))
                    if keeper.status == 200:
                        for span in batch["spans"]:
                            keeper.spans[span["span_id"]] = span
                    status = keeper.status
                    answer = {"accepted": len(batch["spans"]), "rejected": 0, "duplicate": 0}
                    if status != 200:
                        answer = {"error": "refused", "message": "not today"}
                    keeper.changed.notify_all()
                data = json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def named(self, name):
        return [span for span in self.spans.values() if span["name"] == name]

    def one(self, name):
        (span,) = self.named(name)
        return span

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def mcpd():
    server = Mcpd()
    yield server
    server.close()


class Hermes:
    """One profile with the plugin in it. Leaving it unloads the plugin, which sends everything."""

    def __init__(self, url, session=None, secrets=None, **settings):
        self.host = TestHost(
            MODULE.plugin,
            plugin_id="mcpd",
            services=FakeServices(
                settings={"endpoint": url, **settings},
                secrets=secrets,
                redaction=FakeRedaction(secrets=[SECRET]),
                policy=FakePolicy(version="1.1.2"),
                session=session,
            ),
        )

    def __enter__(self):
        self.host.__enter__()
        return self

    def __exit__(self, *exc):
        self.host.__exit__(*exc)

    def fire(self, hook, **fields):
        assert self.host.fire_hook(hook, fields) == [None]

    def request(self, call=1, *, turn="t1", session="s1", at=100.0, messages=None, **more):
        fields = {
            "session_id": session,
            "task_id": "task",
            "turn_id": turn,
            "api_request_id": f"{turn}:{call}",
            "model": "stub-1",
            "platform": "cli",
            "provider": "custom",
            "api_mode": "chat_completions",
            "api_call_count": call,
            "started_at": at,
        }
        sending = {
            "user_message": "Where is my order?",
            "conversation_history": [],
            "retry_count": 0,
            "request_messages": messages or [{"role": "user", "content": "Where is my order?"}],
            "message_count": 1,
            "tool_count": 2,
            "approx_input_tokens": 10,
            "request_char_count": 40,
        }
        self.fire("pre_api_request", **fields, **{**sending, **more})
        return fields

    def answer(self, fields, content="On its way.", took=1.0, **more):
        received = {
            "ended_at": fields["started_at"] + took,
            "api_duration": took,
            "finish_reason": "stop",
            "message_count": 1,
            "response_model": "stub-1-2027",
            "usage": {
                "input_tokens": 400,
                "output_tokens": 40,
                "cache_read_tokens": 600,
                "cache_write_tokens": 0,
                "reasoning_tokens": 8,
            },
            "assistant_message": {"role": "assistant", "content": content},
            "assistant_content_chars": len(content),
            "assistant_tool_call_count": 0,
        }
        self.fire("post_api_request", **fields, **{**received, **more})

    def tool(self, name="read_file", call="c1", *, turn="t1", session="s1", **args):
        fields = {
            "tool_name": name,
            "args": args,
            "session_id": session,
            "turn_id": turn,
            "tool_call_id": call,
            "conversation_id": session,
        }
        self.fire("on_tool_start", **fields)
        return fields

    def tool_done(self, fields, result='{"ok": true}', status="ok", **more):
        done = {"result": result, "duration_ms": 5, "status": status}
        self.fire("post_tool_call", **fields, **{**done, **more})

    def end(self, *, turn="t1", session="s1", **more):
        fields = {
            "session_id": session,
            "task_id": "task",
            "turn_id": turn,
            "model": "stub-1",
            "platform": "cli",
            "completed": True,
            "failed": False,
            "interrupted": False,
            "turn_exit_reason": "text_response",
            "conversation_id": session,
        }
        self.fire("on_session_end", **{**fields, **more})


@pytest.fixture
def hermes(mcpd):
    return lambda **more: Hermes(mcpd.url, **more)


def telegram(chat_type="dm"):
    """A chat whose ids are a phone number, as on WhatsApp and Signal."""
    origin = SessionOrigin(
        platform="telegram",
        chat_id="+4915112345678",
        chat_type=chat_type,
        user_id="4915199999999",
        user_name="Mia",
    )
    return FakeSession(session_id="s1", origin=origin, surface="telegram")
