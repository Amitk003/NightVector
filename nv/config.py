"""Central configuration.

Reads runtime settings from the environment (usually loaded from a .env file
by the entry point) and exposes them through a typed view. Kept deliberately
small: a setting is only added here once the app actually consumes it, so the
startup path stays trivial and there is no dead config.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip().isdigit():
        return default
    return int(raw)


@dataclass(frozen=True)
class Settings:
    """Typed, immutable view of the runtime settings the app consumes."""

    top_n: int = 2
    tmdb_api_key: str = ''

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            top_n=_get_int('TOP_N', 2),
            tmdb_api_key=os.getenv('TMDB_API_KEY', ''),
        )


_SETTINGS: Settings | None = None


def get_settings() -> Settings:
    """Return the shared settings object, loading it once and caching it."""
    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = Settings.from_env()
    return _SETTINGS
