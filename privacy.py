"""Takes the people out of what is recorded: ids and names from the messaging platforms, and secrets."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

KEY_BYTES: Final = 32
MIN_ID: Final = 5
"""A shorter id would also be found inside other words and numbers."""

SESSION_CONTEXT: Final = re.compile(
    r"## Current Session Context\n.*?(?:\n\*For explicit targeting[^\n]*|(?=\n## )|\Z)", re.DOTALL
)
"""The part of the system prompt in which Hermes says who writes, in which chat, and where it can write."""
SENDER: Final = re.compile(r"\A\[([^\]\n]{1,80})\] ")
"""Hermes puts the name of the sender in front of each message of a group."""
DATA_URL: Final = re.compile(r"data:([\w.+-]+/[\w.+-]+);base64,[A-Za-z0-9+/=\s]{256,}")

Alias = Callable[[str, str], str]


def create_alias(folder: Path, warn: Callable[[str], None]) -> Alias:
    """Turn an id into a stand-in that is always the same for that id.

    A chat id is often a phone number, and a plain hash of one is found by trying them all. So the hash is
    keyed, and the key stays in the plugin's data folder.
    """
    key = _read_key(folder, warn)
    return lambda prefix, value: f"{prefix}_{hmac.new(key, value.encode(), hashlib.sha256).hexdigest()[:16]}"


def _read_key(folder: Path, warn: Callable[[str], None]) -> bytes:
    file = folder / "alias.key"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        try:
            handle = os.open(file, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(handle, "wb") as new:
                new.write(secrets.token_bytes(KEY_BYTES))
        for _ in range(10):  # another Hermes process can be writing it right now
            key = file.read_bytes()
            if len(key) == KEY_BYTES:
                return key
            time.sleep(0.02)
        problem = f"{file} is damaged. Delete it, and the plugin makes a new one"
    except OSError as error:
        problem = f"{file}: {error.strerror}"
    warn(f"chats and users get new stand-ins after a restart. {problem}")
    return secrets.token_bytes(KEY_BYTES)


@dataclass(slots=True)
class Mask:
    """Cleans the texts of one turn."""

    redact: Callable[[Any], Any]
    alias: Alias
    ids: dict[str, str] = field(default_factory=dict)
    group: bool = False

    def know(self, prefix: str, value: str) -> str:
        """Remember an id of this chat. Its stand-in replaces it in each text."""
        name = self.alias(prefix, value)
        if len(value) >= MIN_ID:
            self.ids[value] = name
        return name

    def clean(self, value: Any) -> Any:
        """A copy of a JSON value without secrets, ids and images."""
        return self._walk(self.redact(value))

    def text(self, value: str) -> str:
        for known, name in self.ids.items():
            value = value.replace(known, name)
        return DATA_URL.sub(lambda found: f"[{found[1]}, {len(found[0])} characters]", value)

    def message(self, role: object, content: Any) -> Any:
        """The content of a chat message, without the lines that Hermes adds about the sender and the chat."""
        if isinstance(content, list):
            return [
                {**part, "text": self.message(role, part["text"])}
                if isinstance(part, dict) and isinstance(part.get("text"), str)
                else part
                for part in content
            ]
        if not isinstance(content, str):
            return content
        if role in ("system", "developer"):
            return SESSION_CONTEXT.sub("## Current Session Context\n[not recorded]", content)
        if role == "user" and self.group:
            return SENDER.sub(lambda found: f"[{self.alias('user', found[1])}] ", content)
        return content

    def _walk(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {self.text(key): self._walk(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._walk(item) for item in value]
        return value
