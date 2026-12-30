"""What the user set: the plugin's own settings first, then the environment of the Hermes profile."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hermes_sdk import Services

DEFAULT_ENDPOINT = "http://localhost:4317"
OFF = frozenset({"0", "false", "no", "off"})


@dataclass(frozen=True, slots=True)
class Settings:
    endpoint: str = DEFAULT_ENDPOINT
    project: str = "default"
    content: bool = True
    api_key: str | None = None

    def __repr__(self) -> str:
        """Without the key, because a log can hold this text."""
        return f"Settings({self.endpoint!r}, project={self.project!r}, content={self.content})"


def read_settings(services: Services) -> Settings:
    def text(setting: str, variable: str) -> str | None:
        for value in (services.settings.get(setting), services.secrets.get(variable)):
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    content = services.settings.get("content")
    if not isinstance(content, bool):
        chosen = content if isinstance(content, str) else services.secrets.get("MCPD_CAPTURE_PAYLOADS")
        content = (chosen or "").strip().lower() not in OFF
    key = services.secrets.get("MCPD_API_KEY")
    return Settings(
        endpoint=(text("endpoint", "MCPD_ENDPOINT") or DEFAULT_ENDPOINT).rstrip("/"),
        project=text("project", "MCPD_PROJECT") or "default",
        content=content,
        api_key=key.strip() if key and key.strip() else None,
    )
