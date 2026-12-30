"""Records each turn of Hermes Agent in mcpd. https://mcpd.sh/integrations/hermes-agent

Every hook here only observes. `turn.before_start` and `tool.before_call` are left out on purpose: Hermes
stops the turn or the tool when it cannot build the event for one of those.
"""

from __future__ import annotations

import atexit
import logging
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, Final, TypeVar

from hermes_sdk import (
    CliContext,
    CliResult,
    HookContext,
    Plugin,
    Services,
    model,
    session,
    subagent,
    tool,
    turn,
)
from hermes_sdk.hooks import (
    ApiFailed,
    ApiReceived,
    ApiSending,
    AuxFinished,
    AuxSending,
    ChildRequested,
    Compacted,
    SessionClosing,
    ToolFinished,
    ToolStarted,
    TurnEnded,
    TurnReply,
)
from hermes_sdk.services import SetupContext

from .privacy import create_alias
from .recorder import Recorder, Scene
from .sender import Refused, Sender, Unreachable, post
from .settings import read_settings

VERSION: Final = "0.1.0"
EXIT_LIMIT: Final = 3.0
"""Seconds that Hermes may wait for the last spans when it stops."""
MAX_SEEN: Final = 500

E = TypeVar("E")
Step = Callable[[Recorder, E, Scene], None]

plugin = Plugin()
log = logging.getLogger(__name__)


class Recording:
    """The recording of one Hermes profile, from the start of the plugin to its unload."""

    def __init__(self, services: Services) -> None:
        self._services = services
        self._settings = read_settings(services)
        self._sender = Sender(self._settings, VERSION, self._warn)
        self._recorder: Recorder | None = None
        self._seen: OrderedDict[str, None] = OrderedDict()

    def first(self, turn_id: str | None) -> bool:
        """Whether this is the first event of a turn. Later ones need no look at the chat."""
        if not turn_id or turn_id in self._seen:
            return False
        self._seen[turn_id] = None
        if len(self._seen) > MAX_SEEN:
            self._seen.popitem(last=False)
        return True

    def step(self, step: Step[E], event: E, scene: Scene) -> None:
        self._sender.submit(lambda: step(self._opened(), event, scene))

    def ended(self, event: TurnEnded, scene: Scene) -> None:
        self.step(Recorder.ended, event, scene)
        self._sender.submit(self._sender.hasten)

    def flush(self) -> None:
        self._sender.flush(EXIT_LIMIT)

    def close(self) -> None:
        at = time.time()
        if self._recorder:
            self._sender.submit(partial(self._recorder.close, at))
        self._sender.close(EXIT_LIMIT)

    def _opened(self) -> Recorder:
        """Made at the first event, because Hermes also loads plugins for commands that run no turn."""
        if self._recorder is None:
            services = self._services
            self._recorder = Recorder(
                self._sender.send,
                project=self._settings.project,
                profile=services.profile,
                content=self._settings.content,
                version=services.policy.version(),
                alias=create_alias(services.data_dir, self._warn),
                redact=self._redact,
                lineage=self._lineage,
            )
        return self._recorder

    def _redact(self, value: Any) -> Any:
        try:
            return self._services.redaction.redact_value(value)
        except (TypeError, ValueError):
            return "[not recorded: Hermes could not check it for secrets]"

    def _lineage(self, session_id: str) -> str | None:
        """The first session of a conversation that Hermes moved to a new session."""
        try:
            chain = self._services.sessions.lineage(session_id)
        except Exception as error:  # the store can be busy, and the session id is a good second choice
            log.debug("no lineage: %s", type(error).__name__)
            return None
        return chain[0] if chain else None

    @staticmethod
    def _warn(line: str) -> None:
        log.warning("mcpd: %s", line)


_recordings: dict[str, Recording] = {}
"""By profile, because one gateway can serve several."""


@plugin.setup
def start(ctx: SetupContext) -> None:
    recording = Recording(ctx.services)
    profile = ctx.services.profile
    _recordings[profile] = recording
    atexit.register(recording.close)

    def stop() -> None:
        atexit.unregister(recording.close)
        if _recordings.get(profile) is recording:
            del _recordings[profile]
        recording.close()

    ctx.on_cleanup(stop)


def _record(ctx: HookContext, step: Step[E], event: E, turn_id: str | None = None) -> None:
    at = time.time()
    recording = _recordings.get(ctx.services.profile)
    if recording:
        recording.step(step, event, _scene(ctx, at) if recording.first(turn_id) else Scene(at))


def _scene(ctx: HookContext, at: float) -> Scene:
    try:
        chat = ctx.session
        origin, cron = chat.origin, chat.cron
        return Scene(
            at,
            platform=chat.surface,
            chat_type=origin.chat_type if origin else "",
            chat_id=origin.chat_id if origin else "",
            user_id=origin.user_id if origin else "",
            cron=cron.job_id if cron else "",
            origin=chat.turn_origin or "",
            fork=chat.fork_origin,
        )
    except RuntimeError:  # no chat behind this call
        return Scene(at)


@plugin.on(model.request.started)
def model_started(ctx: HookContext, event: ApiSending) -> None:
    _record(ctx, Recorder.sending, event, event.turn_id)


@plugin.on(model.request.finished)
def model_finished(ctx: HookContext, event: ApiReceived) -> None:
    _record(ctx, Recorder.received, event)


@plugin.on(model.request.failed)
def model_failed(ctx: HookContext, event: ApiFailed) -> None:
    _record(ctx, Recorder.failed, event)


@plugin.on(model.auxiliary.started)
def side_started(ctx: HookContext, event: AuxSending) -> None:
    _record(ctx, Recorder.side_sending, event, event.turn_id)


@plugin.on(model.auxiliary.finished)
def side_finished(ctx: HookContext, event: AuxFinished) -> None:
    _record(ctx, Recorder.side_finished, event)


@plugin.on(tool.started)
def tool_started(ctx: HookContext, event: ToolStarted) -> None:
    _record(ctx, Recorder.tool_started, event)


@plugin.on(tool.finished)
def tool_finished(ctx: HookContext, event: ToolFinished) -> None:
    _record(ctx, Recorder.tool_finished, event)


@plugin.on(subagent.started)
def subagent_started(ctx: HookContext, event: ChildRequested) -> None:
    _record(ctx, Recorder.child, event)


@plugin.on(session.compacted)
def compacted(ctx: HookContext, event: Compacted) -> None:
    _record(ctx, Recorder.compacted, event)


@plugin.on(turn.reply_ready)
def replied(ctx: HookContext, event: TurnReply) -> None:
    _record(ctx, Recorder.reply, event)


@plugin.on(turn.end)
def ended(ctx: HookContext, event: TurnEnded) -> None:
    at = time.time()
    recording = _recordings.get(ctx.services.profile)
    if recording:
        recording.ended(event, Scene(at))


@plugin.on(session.close)
def closing(ctx: HookContext, event: SessionClosing) -> None:
    """The process can end right after this, without a word to its plugins."""
    recording = _recordings.get(ctx.services.profile)
    if recording and event.reason == "shutdown":
        recording.flush()


@plugin.cli_command("mcpd check", "Check that mcpd answers and takes the key")
def check(ctx: CliContext, args: Mapping[str, object]) -> CliResult:
    del args
    settings = read_settings(ctx.services)
    try:
        post(settings, b'{"spans":[]}', VERSION)
    except (Refused, Unreachable) as error:
        return CliResult(f"Not ready: {error}.", 1)
    texts = "with" if settings.content else "without"
    # A key of the hosted mcpd has a project of its own, which the plugin cannot see.
    known = settings.project != "default" or not settings.api_key
    where = f"the project {settings.project}" if known else "the project of the key"
    return CliResult(f"{settings.endpoint} answers. Turns go to {where}, {texts} prompts and answers.", 0)
