"""Central configuration.

Reads values from the environment (usually loaded from a .env file by the
entry point) and exposes them through typed helpers. Keeping settings in one
place makes the rest of the code free of magic numbers.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip().isdigit():
        return default
    return int(raw)


@dataclass(frozen=True)
class Settings:
    """Typed, immutable view of all runtime settings."""

    top_n: int = 2
    seed: int = 42
    log_level: str = "INFO"

    tmdb_api_key: str = ""
    llm_api_key: str = ""
    llm_base_url: str = ""
    llm_model: str = ""

    min_match_score: float = 0.55
    data_dir: str = "data"
    models_cache_dir: str = "models_cache"

    # Hybrid ranker weights. Tuned against the gold benchmark in a later step.
    weight_content: float = 0.4
    weight_collab: float = 0.3
    weight_context: float = 0.3

    # Collaborative model size
    collab_factors: int = 20
    collab_falloff_min_ratings: int = 20

    @classmethod
    def from_env(cls) -> "Settings":
        """Build settings from the process environment."""
        return cls(
            top_n=_get_int("TOP_N", 2),
            log_level=os.getenv("LOG_LEVEL", "INFO"),
            tmdb_api_key=os.getenv("TMDB_API_KEY", ""),
            llm_api_key=os.getenv("LLM_API_KEY", ""),
            llm_base_url=os.getenv("LLM_BASE_URL", ""),
            llm_model=os.getenv("LLM_MODEL", ""),
        )


_SETTINGS: Settings | None = None


def get_settings() -> Settings:
    """Return the shared settings object.

    Loads once and caches so callers always see the same view during a run.
    """
    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = Settings.from_env()
    return _SETTINGS