"""One thread that runs the recorder's jobs and sends the spans, so that Hermes never waits for either."""

from __future__ import annotations

import gzip
import json
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict, deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from .settings import Settings

Span = dict[str, Any]

MAX_JOBS: Final = 1_000
"""Hook events that may wait. Hermes makes a few for each step of a turn."""
MAX_WAITING: Final = 16_000_000
"""Bytes of spans that may wait while mcpd does not answer. The oldest go first."""
BATCH: Final = 2_000_000
TIMEOUT: Final = 5.0
INTERVAL: Final = 1.0
PAUSES: Final = (2.0, 5.0, 15.0, 30.0, 60.0)
"""Seconds between two tries while mcpd does not answer."""


class _StayHere(urllib.request.HTTPRedirectHandler):
    """A redirect would take the key and the prompts to another address."""

    def redirect_request(self, *_args: object, **_kwargs: object) -> None:
        return None


class Refused(Exception):
    """mcpd answered, and the same batch will not pass the next time."""


class Unreachable(Exception):
    """No answer, or one that says to come back later."""


def post(settings: Settings, body: bytes, version: str, timeout: float = TIMEOUT) -> dict[str, Any]:
    """Send one batch to mcpd and return its answer."""
    headers = {
        "content-type": "application/json",
        "content-encoding": "gzip",
        "user-agent": f"mcpd-hermes/{version}",
    }
    if settings.api_key:
        headers["authorization"] = f"Bearer {settings.api_key}"
    try:
        request = urllib.request.Request(
            f"{settings.endpoint}/v1/ingest", gzip.compress(body, 5), headers, method="POST"
        )
        with urllib.request.build_opener(_StayHere).open(request, timeout=timeout) as response:
            answer = json.load(response)
    except urllib.error.HTTPError as error:
        with error:
            raise _judged(settings, error) from None
    except ValueError as error:
        raise Refused(f"{settings.endpoint} is not the address of an mcpd: {error}") from None
    except OSError as error:
        why = getattr(error, "reason", None) or error
        raise Unreachable(
            f"no answer from {settings.endpoint} ({why}). Start mcpd, or set the endpoint of the mcpd plugin"
        ) from None
    if not isinstance(answer, dict):
        raise Refused(f"{settings.endpoint} is not the address of an mcpd")
    return answer


def _judged(settings: Settings, error: urllib.error.HTTPError) -> Refused | Unreachable:
    if error.code in (401, 403):
        return Refused(
            f"{settings.endpoint} refused the key ({error.code}). "
            f"Set MCPD_API_KEY to an ingest key of the project {settings.project}"
        )
    try:
        message = str(json.loads(error.read(4_096))["message"])
    except (ValueError, KeyError, TypeError, OSError):
        message = "no reason given"
    line = f"{settings.endpoint} answered {error.code}: {message}"
    return Unreachable(line) if error.code in (408, 425, 429) or error.code >= 500 else Refused(line)


class Sender:
    def __init__(self, settings: Settings, version: str, warn: Callable[[str], None]) -> None:
        self._settings = settings
        self._version = version
        self._warn = warn
        self._jobs: deque[Callable[[], None]] = deque()
        self._waiting: OrderedDict[tuple[str, str], bytes] = OrderedDict()
        self._size = 0
        self._changed = threading.Condition()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._busy = False
        self._urgent = False
        """Somebody waits for everything to be sent, so the pauses do not count."""
        self._gave_up = False
        """A try that began in this hurry has failed."""
        self._failures = 0
        self._next_try = 0.0
        self._last = 0.0
        self._faults: set[str] = set()

    def submit(self, job: Callable[[], None]) -> None:
        """Queue one hook event. Runs on Hermes' thread, so it only appends."""
        with self._changed:
            if self._closed or len(self._jobs) >= MAX_JOBS:
                return
            self._jobs.append(job)
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="mcpd", daemon=True)
                self._thread.start()
            self._changed.notify_all()

    def send(self, span: Span) -> None:
        """Queue the state of a span. A newer state replaces one that still waits."""
        data = json.dumps(span, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        body = data.encode("utf-8", "replace")
        key = (span["trace_id"], span["span_id"])
        with self._changed:
            self._size += len(body) - len(self._waiting.pop(key, b""))
            self._waiting[key] = body
            while self._size > MAX_WAITING and len(self._waiting) > 1:
                self._size -= len(self._waiting.popitem(last=False)[1])

    def hasten(self) -> None:
        """Send what waits now. The gateway of Hermes can exit right after a turn, without a word."""
        with self._changed:
            self._last = 0.0
            self._changed.notify_all()

    def flush(self, limit: float) -> bool:
        """Wait until everything is sent, at most `limit` seconds. False when something still waits."""
        end = time.monotonic() + limit
        with self._changed:
            if self._thread is None:
                return True
            self._urgent, self._gave_up, self._next_try = True, False, 0.0
            self._changed.notify_all()
            while self._jobs or self._waiting or self._busy:
                left = end - time.monotonic()
                if left <= 0 or self._gave_up or not self._thread.is_alive():
                    break
                self._changed.wait(left)
            self._urgent = False
            return not (self._jobs or self._waiting or self._busy)

    def close(self, limit: float) -> None:
        self.flush(limit)
        with self._changed:
            self._closed = True
            self._changed.notify_all()

    def _run(self) -> None:
        while True:
            with self._changed:
                self._busy = False
                self._changed.notify_all()
                while not self._jobs:
                    if self._closed:
                        return
                    now = time.monotonic()
                    due = max(self._next_try, 0.0 if self._urgent else self._last + INTERVAL)
                    if self._waiting and now >= due:
                        break
                    self._changed.wait(due - now if self._waiting else None)
                self._busy = True
                job = self._jobs.popleft() if self._jobs else None
            if job is not None:
                self._guard(job)
                now = time.monotonic()
                if self._jobs or now < max(self._next_try, self._last + INTERVAL):
                    continue
            self._last = time.monotonic()
            self._guard(self._send_waiting)

    def _guard(self, job: Callable[[], None]) -> None:
        try:
            job()
        except Exception as error:  # a fault here must cost one span, never the thread
            fault = f"a step was not recorded ({type(error).__name__}). Please report it to hi@mcpd.sh"
            if fault not in self._faults:
                self._faults.add(fault)
                self._warn(fault)

    def _send_waiting(self) -> None:
        while batch := self._take():
            hurry = self._urgent
            body = b'{"spans":[' + b",".join(batch.values()) + b"]}"
            try:
                answer = post(self._settings, body, self._version)
            except Unreachable as error:
                self._put_back(batch)
                self._failed(str(error), hurry)
                return
            except Refused as error:
                self._failed(str(error), hurry)
                return
            if self._failures:
                self._failures, self._next_try = 0, 0.0
            errors = answer.get("errors")
            if isinstance(errors, list) and errors and isinstance(errors[0], dict):
                self._warn(f"mcpd did not take a span: {errors[0].get('message')}")

    def _take(self) -> OrderedDict[tuple[str, str], bytes]:
        batch: OrderedDict[tuple[str, str], bytes] = OrderedDict()
        size = 0
        with self._changed:
            while self._waiting and (not batch or size < BATCH):
                key, body = self._waiting.popitem(last=False)
                batch[key] = body
                size += len(body)
            self._size -= size
        return batch

    def _put_back(self, batch: OrderedDict[tuple[str, str], bytes]) -> None:
        """In front of the spans that came in the meantime, which are also the newer states."""
        with self._changed:
            for key, body in reversed(batch.items()):
                if key in self._waiting or self._size + len(body) > MAX_WAITING:
                    continue
                self._waiting[key] = body
                self._waiting.move_to_end(key, last=False)
                self._size += len(body)

    def _failed(self, line: str, hurry: bool) -> None:
        """One line for each outage, then silence until mcpd answers again."""
        pause = PAUSES[min(self._failures, len(PAUSES) - 1)]
        self._failures += 1
        if self._failures == 1:
            self._warn(f"runs are not recorded: {line}")
        with self._changed:
            self._gave_up = hurry
            again = self._urgent and not hurry
            self._next_try = 0.0 if again else time.monotonic() + pause
            self._changed.notify_all()
