"""Sanity tests for the project skeleton.

These make sure the package imports cleanly and the environment loads
without secrets being required.
"""

from nv.config import Settings, get_settings


def test_settings_from_env_has_defaults() -> None:
    settings = Settings.from_env()
    assert settings.top_n == 2
    assert settings.seed == 42
    assert settings.collab_factors == 20


def test_get_settings_returns_cached_object() -> None:
    first = get_settings()
    second = get_settings()
    assert first is second
