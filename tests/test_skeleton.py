"""Tests for the project skeleton.

Checks the package imports cleanly and that configuration is read from the
environment (with sane defaults when nothing is set) without requiring secrets.
"""

from nv.config import Settings, get_settings


def test_settings_reads_env(monkeypatch) -> None:
    monkeypatch.setenv('TMDB_API_KEY', 'test-key')
    monkeypatch.setenv('TOP_N', '3')

    settings = Settings.from_env()

    assert settings.tmdb_api_key == 'test-key'
    assert settings.top_n == 3


def test_settings_defaults_without_env(monkeypatch) -> None:
    monkeypatch.delenv('TMDB_API_KEY', raising=False)
    monkeypatch.delenv('TOP_N', raising=False)

    settings = Settings.from_env()

    assert settings.tmdb_api_key == ''
    assert settings.top_n == 2


def test_get_settings_returns_cached_object() -> None:
    assert get_settings() is get_settings()
