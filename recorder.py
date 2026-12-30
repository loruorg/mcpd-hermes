"""Builds the spans of each turn from the events of Hermes. Runs on the sender's thread only."""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Final, TypeVar

from .privacy import Mask

if TYPE_CHECKING:
    from hermes_sdk.hooks import (
        ApiFailed,
        ApiReceived,
        ApiSending,
        Attempt,
        AuxFinished,
        AuxSending,
        Call,
        ChildRequested,
        Compacted,
        ToolFinished,
        ToolStarted,
        TurnEnded,
        TurnReply,
    )
    from hermes_sdk.models import UsageCost

    from .privacy import Alias

Span = dict[str, Any]
T = TypeVar("T")

MAX_TURNS: Final = 500
MAX_LINKS: Final = 2_000
"""Ended turns that a late sub-agent or side task still finds."""
MAX_TEXT: Final = 64_000
MAX_PAYLOAD: Final = 256_000
RECEIVED: Final = "1970-01-01T00:00:00Z"
"""mcpd puts its own clock here."""


@dataclass(frozen=True, slots=True)
class Scene:
    """Where an event happened, read on Hermes' thread because only that thread knows it."""

    at: float
    platform: str = ""
    chat_type: str = ""
    chat_id: str = ""
    user_id: str = ""
    cron: str = ""
    origin: str = ""
    """What started the turn when it was not a person: `delegation_result`, `process_notification` ..."""
    fork: str = ""
    """The label of an agent that Hermes forked for its own work, such as `background_review`."""


@dataclass(frozen=True, slots=True)
class Link:
    """What a child needs to know of its parent."""

    trace_id: str
    span_id: str
    correlation: dict[str, str]
    mask: Mask


@dataclass(slots=True)
class Turn:
    span: Span
    link: Link
    session: str
    fork: bool
    models: dict[str, Span] = field(default_factory=dict)
    tools: dict[str, Span] = field(default_factory=dict)
    failure: dict[str, Any] | None = None


class Recorder:
    def __init__(
        self,
        send: Callable[[Span], None],
        *,
        project: str,
        profile: str,
        content: bool,
        version: str,
        alias: Alias,
        redact: Callable[[Any], Any],
        lineage: Callable[[str], str | None],
    ) -> None:
        self._send = send
        self._project = project
        self._profile = profile
        self._content = content
        self._version = version
        self._alias = alias
        self._redact = redact
        self._lineage = lineage
        self._turns: OrderedDict[str, Turn] = OrderedDict()
        self._links: OrderedDict[str, Link] = OrderedDict()
        self._over: OrderedDict[str, None] = OrderedDict()
        """Turns that ended. An event that comes late must not open one again."""
        self._children: OrderedDict[str, tuple[Link, ChildRequested]] = OrderedDict()
        """By the session of the child."""
        self._threads: OrderedDict[str, str] = OrderedDict()
        """The conversation of each session. Hermes starts a new session when it shortens a conversation."""
        self._side: OrderedDict[str, tuple[Span, Mask]] = OrderedDict()

    # Turns

    def _turn(self, event: Attempt | Call | TurnReply, scene: Scene, start: float) -> Turn | None:
        """The turn of an event. The first event of a turn opens it."""
        turn_id = event.turn_id
        if not turn_id:
            return None
        known = self._turns.get(turn_id)
        if known or turn_id in self._over:
            return known
        session = event.session_id or ""
        parent, child = self._children.get(session, (None, None))
        mask = parent.mask if parent else Mask(self._redact, self._alias)
        platform = getattr(event, "platform", None) or scene.platform
        if parent:
            correlation = {**parent.correlation, "run_id": turn_id}
        else:
            correlation = self._correlation(session, turn_id, platform, scene, mask)
        name = "subagent" if child else scene.fork.partition(":")[0] or "hermes"
        span = self._span(name, "agent_run", start, parent, correlation)
        span |= {"entity_kind": "agent", "entity_name": (child and child.child_role) or self._profile}
        about = {
            "hermes.platform": platform,
            "hermes.chat_type": scene.chat_type,
            "hermes.cron_job": scene.cron,
            "hermes.started_by": scene.origin,
            "hermes.subagent": child.child_subagent_id if child else "",
            "hermes.session": session if child else "",
        }
        span["attributes"] = {key: value for key, value in about.items() if value}
        if not parent:
            tags = [platform, "cron" if scene.cron else "", scene.origin]
            span["tags"] = list(dict.fromkeys(tag for tag in tags if tag))
        link = Link(span["trace_id"], span["span_id"], correlation, mask)
        turn = Turn(span, link, session, fork=bool(scene.fork))
        if child:
            self._input(span, mask.clean(child.child_goal))
        self._turns[turn_id] = turn
        _keep(self._links, turn_id, link, MAX_LINKS)
        if len(self._turns) > MAX_TURNS:
            self._close(next(iter(self._turns)), scene.at, "unset")
        return turn

    def _correlation(
        self, session: str, turn_id: str, platform: str, scene: Scene, mask: Mask
    ) -> dict[str, str]:
        if scene.chat_id:
            mask.know("chat", scene.chat_id)
        mask.group = bool(scene.chat_type) and scene.chat_type not in ("dm", "private")
        found = {
            "project": self._project,
            "service_name": "hermes-agent",
            "session_id": session,
            "thread_id": "" if scene.fork else self._thread(session),
            "user_id": mask.know("user", scene.user_id) if scene.user_id else "",
            "run_id": turn_id,
        }
        return {key: value for key, value in found.items() if value}

    def _thread(self, session: str) -> str:
        if not session:
            return ""
        known = self._threads.get(session)
        if known is None:
            known = self._lineage(session) or session
            _keep(self._threads, session, known, MAX_LINKS)
        return known

    def reply(self, event: TurnReply, scene: Scene) -> None:
        turn = self._turn(event, scene, scene.at)
        if turn is None:
            return
        mask = turn.link.mask
        if "input" not in turn.span:
            self._input(turn.span, mask.clean(mask.message("user", event.user_message)))
        self._output(turn.span, mask.clean(event.assistant_response))
        self._send(turn.span)

    def ended(self, event: TurnEnded, scene: Scene) -> None:
        turn_id = event.turn_id or self._open_turn(event.session_id)
        if turn_id is None:
            return
        turn = self._turns.get(turn_id)
        if turn is None:  # stopped before its first request
            _keep(self._over, turn_id, None, MAX_LINKS)
            return
        if event.conversation_id and "thread_id" in turn.span["correlation"] and turn.span["is_root"]:
            turn.span["correlation"]["thread_id"] = event.conversation_id
            _keep(self._threads, event.session_id or "", event.conversation_id, MAX_LINKS)
        why = event.failure_class or event.turn_exit_reason or event.reason or "unknown"
        turn.span["attributes"]["hermes.exit_reason"] = why
        if event.interrupted:
            self._close(turn_id, scene.at, "cancelled")
        elif event.failed or event.completed is False:
            message = (turn.failure or {}).get("message") or f"The turn ended without an answer: {why}"
            turn.span["error"] = {"kind": why, "message": message}
            self._close(turn_id, scene.at, "error")
        else:
            self._close(turn_id, scene.at, "ok")

    def _open_turn(self, session: str | None) -> str | None:
        """The newest open turn of a session, for an exit that names no turn."""
        for turn_id, turn in reversed(self._turns.items()):
            if session and turn.session == session:
                return turn_id
        return None

    def _close(self, turn_id: str, at: float, status: str) -> None:
        turn = self._turns.pop(turn_id)
        _keep(self._over, turn_id, None, MAX_LINKS)
        for span in [*turn.models.values(), *turn.tools.values()]:
            self._finish(span, at, "cancelled" if status == "cancelled" else "unset")
        self._finish(turn.span, at, status)

    def close(self, at: float) -> None:
        """Hermes stops or reloads the plugin, so no more events come."""
        for turn_id in list(self._turns):
            self._close(turn_id, at, "cancelled")

    # Model calls

    def sending(self, event: ApiSending, scene: Scene) -> None:
        turn = self._turn(event, scene, event.started_at)
        if turn is None:
            return
        mask = turn.link.mask
        if "input" not in turn.span and not turn.fork:
            self._input(turn.span, mask.clean(mask.message("user", event.user_message)))
            self._send(turn.span)
        key = event.api_request_id or ""
        if replaced := turn.models.pop(key, None):
            self._finish(replaced, event.started_at, "unset")
        span = self._model("model_call", event, turn.link)
        if event.retry_count:
            span["attributes"]["hermes.retry"] = event.retry_count
        span["attributes"]["hermes.tools_offered"] = event.tool_count
        self._prompt(span, event, mask)
        turn.models[key] = span
        self._send(span)

    def received(self, event: ApiReceived, scene: Scene) -> None:
        turn = self._turn(event, scene, event.started_at)
        if turn is None:
            return
        span = self._called(turn, event)
        if event.first_chunk_at:
            waited = max(0.0, event.first_chunk_at - event.started_at)
            span["attributes"]["mcpd.time_to_first_token_ms"] = round(waited * 1000, 3)
        self._answer(span, event, turn.link.mask, event.assistant_message)
        self._finish(span, event.ended_at, "ok")
        self._extend(turn, event.ended_at)

    def failed(self, event: ApiFailed, scene: Scene) -> None:
        turn = self._turn(event, scene, event.started_at)
        if turn is None:
            return
        span = self._called(turn, event)
        kind = str(event.error.get("type") or event.reason or "error")
        error = self._error(kind, event.error.get("message"), turn.link.mask)
        if event.retryable is not None:
            error["retryable"] = event.retryable
        span["error"] = turn.failure = error
        if event.status_code:
            span["attributes"]["http.response.status_code"] = event.status_code
        self._finish(span, event.ended_at, "error")
        self._extend(turn, event.ended_at)

    def _called(self, turn: Turn, event: Attempt) -> Span:
        return turn.models.pop(event.api_request_id or "", None) or self._model(
            "model_call", event, turn.link
        )

    def side_sending(self, event: AuxSending, scene: Scene) -> None:
        """A call that Hermes makes for itself: a title, a summary of a long session, a look at an image."""
        self._turn(event, scene, event.started_at)
        link = self._links.get(event.turn_id or "")
        span = self._model(event.aux_task or "side_task", event, link, event.session_id or "")
        mask = link.mask if link else Mask(self._redact, self._alias)
        self._prompt(span, event, mask)
        _keep(self._side, f"{event.api_request_id}/{event.retry_count}", (span, mask), MAX_TURNS)
        self._send(span)

    def side_finished(self, event: AuxFinished, scene: Scene) -> None:
        span, mask = self._side.pop(f"{event.api_request_id}/{event.retry_count}", (None, None))
        if span is None or mask is None:
            return
        preview = event.response_preview or {}
        self._answer(span, event, mask, preview.get("assistant_message"))
        if event.error or event.error_type:
            span["error"] = self._error(event.error_type or "error", event.error, mask)
            self._finish(span, event.ended_at, "error")
        else:
            self._finish(span, event.ended_at, "ok")

    def _model(self, name: str, event: Attempt, link: Link | None, session: str = "") -> Span:
        correlation = link.correlation if link else {"project": self._project, "service_name": "hermes-agent"}
        if session and not link:
            correlation["session_id"] = session
        span = self._span(name, "model_generation", event.started_at, link, correlation)
        span |= {"provider": event.provider, "model": event.model or "unknown"}
        span["attributes"] = {"hermes.api": event.api_mode} if event.api_mode else {}
        return span

    def _prompt(self, span: Span, event: ApiSending | AuxSending, mask: Mask) -> None:
        body = (event.request_preview or {}).get("body")
        chosen: dict[str, Any] = {"max_tokens": event.max_tokens}
        if isinstance(body, dict):
            chosen |= {key: body.get(key) for key in ("temperature", "top_p", "seed")}
        numbers = {key: value for key, value in chosen.items() if type(value) in (int, float)}
        if numbers:
            span["model_parameters"] = {"has_response_format": False, **numbers}
        if not self._content:
            return
        messages = [message for message in event.request_messages if isinstance(message, dict)]
        first = messages[0].get("role") if messages else None
        if event.system_prompt and first not in ("system", "developer"):
            messages.insert(0, {"role": "system", "content": event.system_prompt})
        messages = [
            {**message, "content": mask.message(message.get("role"), message.get("content"))}
            if "content" in message
            else message
            for message in messages
        ]
        kept, left_out = _newest(messages)
        if left_out:
            span["attributes"]["hermes.messages_left_out"] = left_out
        self._input(span, mask.clean(kept))

    def _answer(self, span: Span, event: ApiReceived | AuxFinished, mask: Mask, message: Any) -> None:
        attributes = span["attributes"]
        if event.finish_reason:
            attributes["gen_ai.response.finish_reasons"] = [event.finish_reason]
        if event.response_model:
            attributes["gen_ai.response.model"] = event.response_model
        if usage := _usage(event.usage):
            span["usage"] = usage
        if cost := _cost(event.cost):
            span["cost"] = cost
        if self._content and isinstance(message, dict):
            self._output(span, mask.clean(_said(message)))

    # Tools and sub-agents

    def tool_started(self, event: ToolStarted, scene: Scene) -> None:
        turn = self._turn(event, scene, scene.at)
        if turn is None:
            return
        span = turn.tools[event.tool_call_id or event.tool_name] = self._tool(event, turn, scene.at)
        self._send(span)

    def tool_finished(self, event: ToolFinished, scene: Scene) -> None:
        start = scene.at - (event.duration_ms or 0) / 1000
        turn = self._turn(event, scene, start)
        if turn is None:
            return
        span = turn.tools.pop(event.tool_call_id or event.tool_name, None) or self._tool(event, turn, start)
        mask = turn.link.mask
        self._output(span, mask.clean(_parsed(event.result)))
        status = event.status or "ok"
        if status == "cancelled":
            self._finish(span, scene.at, "cancelled")
        elif status == "ok":
            self._finish(span, scene.at, "ok")
        else:
            kind = event.error_type if status == "error" and event.error_type else status
            span["error"] = self._error(kind, event.error_message, mask)
            self._finish(span, scene.at, "error")
        self._extend(turn, scene.at)

    def _tool(self, event: Call, turn: Turn, start: float) -> Span:
        prefix, _, rest = event.tool_name.partition("__")
        server = rest.partition("__")[0] if prefix == "mcp" else ""
        kind = "mcp_tool_call" if server else "tool_call"
        span = self._span(event.tool_name, kind, start, turn.link, turn.link.correlation)
        span |= {"entity_kind": "tool", "entity_name": event.tool_name}
        if server:
            span["attributes"] = {"mcp.server.name": server}
        self._input(span, turn.link.mask.clean(event.args))
        return span

    def child(self, event: ChildRequested, scene: Scene) -> None:
        """A sub-agent is about to run. Its turn goes under the tool call that asked for it."""
        turn = self._turns.get(event.parent_turn_id or "")
        link = turn.link if turn else self._links.get(event.parent_turn_id or "")
        if link is None or not event.child_session_id:
            return
        goal = json.dumps(event.child_goal, ensure_ascii=False)
        running = list(turn.tools.values()) if turn else []
        for span in running:
            if span["name"] == "delegate_task" and (len(running) == 1 or self._asked(span, goal)):
                link = Link(link.trace_id, span["span_id"], link.correlation, link.mask)
                break
        _keep(self._children, event.child_session_id, (link, event), MAX_LINKS)

    @staticmethod
    def _asked(span: Span, goal: str) -> bool:
        return goal in json.dumps(span.get("input"), ensure_ascii=False)

    def compacted(self, event: Compacted, scene: Scene) -> None:
        """Hermes shortened the conversation, which can move it to a new session."""
        old = event.old_session_id or event.session_id
        if old != event.session_id:
            _keep(self._threads, event.session_id, self._thread(old), MAX_LINKS)
        turn = self._turns.get(self._open_turn(old) or self._open_turn(event.session_id) or "")
        if turn is None:
            return
        span = self._span("compaction", "memory_operation", scene.at, turn.link, turn.link.correlation)
        about = {
            "hermes.kind": event.kind,
            "hermes.reason": event.reason,
            "hermes.tokens_before": event.before_tokens,
            "hermes.tokens_after": event.after_tokens,
            "hermes.messages_removed": event.messages_removed,
        }
        span |= {"is_event": True, "status": "ok"}
        span["attributes"] = {key: value for key, value in about.items() if value is not None}
        self._send(span)

    # Spans

    def _span(
        self, name: str, kind: str, start: float, parent: Link | None, correlation: dict[str, str]
    ) -> Span:
        span: Span = {
            "trace_id": parent.trace_id if parent else os.urandom(16).hex(),
            "span_id": os.urandom(8).hex(),
            "name": name,
            "kind": kind,
            "status": "unset",
            "start_time": _time(start),
            "is_root": parent is None,
            "is_event": False,
            "correlation": {**correlation, "service_version": self._version},
            "received_at": RECEIVED,
        }
        if parent:
            span["parent_span_id"] = parent.span_id
        return span

    def _finish(self, span: Span, at: float, status: str) -> None:
        span["end_time"] = max(_time(at), span["start_time"])
        span["status"] = status
        self._send(span)

    def _extend(self, turn: Turn, at: float) -> None:
        """Hermes tells no end of the turns that it makes for itself, so each step moves it."""
        if turn.fork:
            self._finish(turn.span, at, "ok")

    def _error(self, kind: str, message: Any, mask: Mask) -> dict[str, Any]:
        """The text of a failure can quote a file or a command, so it follows the content setting."""
        said = mask.clean(message)[:MAX_TEXT] if self._content and isinstance(message, str) else ""
        return {"kind": kind, "message": said or kind}

    def _input(self, span: Span, value: Any) -> None:
        if self._content and value not in (None, "", [], {}):
            span["input"] = _short(value)

    def _output(self, span: Span, value: Any) -> None:
        if self._content and value not in (None, "", [], {}):
            span["output"] = _short(value)


def _keep(store: OrderedDict[str, T], key: str, value: T, limit: int) -> None:
    store[key] = value
    store.move_to_end(key)
    if len(store) > limit:
        store.popitem(last=False)


def _time(at: float) -> str:
    return datetime.fromtimestamp(at, UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _parsed(result: Any) -> Any:
    """Hermes gives the result of a tool as text, which is JSON for most tools."""
    if isinstance(result, str) and result[:1] in "{[":
        try:
            return json.loads(result, parse_constant=str)
        except (ValueError, RecursionError):
            return result
    return result


def _said(message: dict[str, Any]) -> dict[str, Any]:
    """The answer in the shape of a chat message, without the fields that Hermes keeps for itself."""
    said = {key: message[key] for key in ("content", "reasoning", "reasoning_content") if message.get(key)}
    calls = message.get("tool_calls")
    if isinstance(calls, list) and calls:
        wanted = ("id", "type", "function")
        said["tool_calls"] = [
            {key: call[key] for key in wanted if key in call} if isinstance(call, dict) else call
            for call in calls
        ]
    return {"role": message.get("role") or "assistant", **said} if said else {}


def _length(value: Any) -> int:
    return len(value) if isinstance(value, str) else len(json.dumps(value, ensure_ascii=False))


def _short(value: Any) -> Any:
    """Cut the long texts of a value, and the value itself when it is still too long."""
    value = _cut(value)
    if _length(value) <= MAX_PAYLOAD:
        return value
    text = json.dumps(value, ensure_ascii=False)
    return f"{text[:MAX_PAYLOAD]}… [{len(text) - MAX_PAYLOAD} characters left out]"


def _cut(value: Any) -> Any:
    if isinstance(value, str) and len(value) > MAX_TEXT:
        return f"{value[:MAX_TEXT]}… [{len(value) - MAX_TEXT} characters left out]"
    if isinstance(value, dict):
        return {key: _cut(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cut(item) for item in value]
    return value


def _newest(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """The system prompt and the newest messages that fit, and how many did not."""
    head = 1 if messages and messages[0].get("role") in ("system", "developer") else 0
    room = MAX_PAYLOAD - sum(min(_length(message), MAX_TEXT) for message in messages[:head])
    start = len(messages)
    while start > head:
        room -= min(_length(messages[start - 1]), MAX_TEXT) + 2
        if room < 0:
            break
        start -= 1
    return messages[:head] + messages[start:], start - head


def _usage(tokens: dict[str, Any] | None) -> dict[str, Any] | None:
    """Hermes counts the cached tokens beside the input. mcpd counts them in it."""

    def count(name: str) -> int:
        value = (tokens or {}).get(name)
        return value if type(value) is int and value > 0 else 0

    fresh, output = count("input_tokens"), count("output_tokens")
    read, written, reasoning = (
        count("cache_read_tokens"),
        count("cache_write_tokens"),
        count("reasoning_tokens"),
    )
    total = fresh + read + written
    if total + output == 0:
        return None
    usage: dict[str, Any] = {
        "input_tokens": total,
        "output_tokens": output,
        "total_tokens": total + output,
        "input_details": {"text": fresh, "cache_read": read, "cache_write": written},
    }
    if reasoning:
        usage["output_details"] = {"text": max(0, output - reasoning), "reasoning": reasoning}
    return usage


def _cost(cost: UsageCost | None) -> dict[str, Any] | None:
    """Hermes' own price. Without one, mcpd uses its price book."""
    if not cost or cost["status"] == "unknown":
        return None
    amount = cost["amount_usd"]
    if cost["status"] == "included":
        amount = 0.0
    if amount is None:
        return None
    return {"currency": "USD", "total_cost": amount, "is_estimated": cost["status"] == "estimated"}
