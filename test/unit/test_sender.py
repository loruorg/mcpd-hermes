import threading
import time

import pytest
from conftest import MODULE

sender = __import__("mcpd_hermes.sender", fromlist=["sender"])
settings = __import__("mcpd_hermes.settings", fromlist=["settings"])


def span(number, **more):
    return {"trace_id": "a" * 32, "span_id": f"{number:016x}", "name": str(number), **more}


class Harness:
    def __init__(self, url, **more):
        self.lines = []
        self.sender = sender.Sender(settings.Settings(endpoint=url, **more), "0", self.lines.append)

    def send(self, *spans):
        for item in spans:
            self.sender.submit(lambda item=item: self.sender.send(item))


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(sender, "PAUSES", (0.05,))
    monkeypatch.setattr(sender, "INTERVAL", 0.02)


def test_the_newest_state_wins(mcpd):
    harness = Harness(mcpd.url)
    harness.send(span(1), span(1, status="ok"), span(2))
    harness.sender.close(3)
    assert mcpd.spans[f"{1:016x}"]["status"] == "ok"
    assert len(mcpd.spans) == 2


def test_the_end_of_a_turn_is_sent_at_once(mcpd):
    harness = Harness(mcpd.url)
    harness.send(span(1))
    with mcpd.changed:
        assert mcpd.changed.wait_for(lambda: mcpd.batches == 1, 5)
    harness.send(span(2))
    harness.sender.submit(harness.sender.hasten)
    with mcpd.changed:
        assert mcpd.changed.wait_for(lambda: mcpd.batches == 2, sender.INTERVAL / 2)
    harness.sender.close(3)


def test_one_line_for_a_dead_mcpd(mcpd, quick):
    mcpd.close()
    harness = Harness(mcpd.url)
    for number in range(5):
        harness.send(span(number))
        time.sleep(0.05)
    started = time.monotonic()
    harness.sender.close(3)
    assert time.monotonic() - started < 2
    assert len(harness.lines) == 1
    assert "no answer from" in harness.lines[0]


def test_spans_wait_for_mcpd_to_come_back(mcpd, quick):
    mcpd.status = 503
    harness = Harness(mcpd.url)
    harness.send(span(1), span(2))
    with mcpd.changed:
        assert mcpd.changed.wait_for(lambda: mcpd.batches >= 2, 5)
        mcpd.status = 200
    harness.send(span(1, status="ok"))
    harness.sender.close(3)
    assert {item.get("status") for item in mcpd.spans.values()} == {"ok", None}
    assert len(harness.lines) == 1


def test_a_wrong_key_gives_one_line_that_names_the_fix(mcpd, quick):
    mcpd.status = 401
    harness = Harness(mcpd.url, api_key="secret-key")
    for number in range(3):
        harness.send(span(number))
        time.sleep(0.05)
    harness.sender.close(3)
    (line,) = harness.lines
    assert "MCPD_API_KEY" in line
    assert "secret-key" not in line
    assert "secret-key" not in repr(settings.Settings(api_key="secret-key"))


def test_memory_is_bounded(mcpd, monkeypatch):
    monkeypatch.setattr(sender, "MAX_WAITING", 10_000)
    mcpd.close()
    harness = Harness(mcpd.url)
    harness.send(*(span(number, input="x" * 1_000) for number in range(100)))
    harness.sender.flush(3)
    assert harness.sender._size <= 10_000
    assert harness.sender._size == sum(len(body) for body in harness.sender._waiting.values())
    assert f"{99:016x}" in {key[1] for key in harness.sender._waiting}


def test_a_fault_costs_one_span(mcpd):
    harness = Harness(mcpd.url)
    harness.send(span(1, input=object()), span(2, input=object()), span(3))
    harness.sender.close(3)
    assert [item["name"] for item in mcpd.spans.values()] == ["3"]
    assert len(harness.lines) == 1


def test_a_redirect_is_not_followed(mcpd):
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(302)
            self.send_header("location", mcpd.url)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    harness = Harness(f"http://127.0.0.1:{server.server_port}", api_key="key")
    harness.send(span(1))
    harness.sender.close(3)
    server.shutdown()
    server.server_close()
    assert mcpd.batches == 0
    assert "302" in harness.lines[0]


@pytest.mark.parametrize("address", ["localhost:4317", "nonsense", "file:///etc/hosts"])
def test_an_address_that_is_none(address):
    harness = Harness(address)
    harness.send(span(1))
    harness.sender.close(3)
    assert len(harness.lines) == 1
    assert MODULE.VERSION
