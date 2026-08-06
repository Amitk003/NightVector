"""Tests for the input schema and its validation."""

from nv.features.schema import MOOD_SELECTORS, TonightInput, validate_input


def test_default_input_is_valid() -> None:
    assert validate_input(TonightInput()) == []


def test_negative_minutes_is_rejected() -> None:
    problems = validate_input(TonightInput(available_minutes=-5))
    assert any('negative' in problem for problem in problems)


def test_energy_out_of_range_is_rejected() -> None:
    assert validate_input(TonightInput(energy=0)) != []
    assert validate_input(TonightInput(energy=6)) != []
    assert validate_input(TonightInput(energy=3)) == []


def test_unknown_company_is_rejected() -> None:
    problems = validate_input(TonightInput(company='crowd'))
    assert any('Company' in problem for problem in problems)


def test_unknown_mood_selector_is_rejected() -> None:
    problems = validate_input(TonightInput(mood_selectors=('sleepy',)))
    assert any('mood selector' in problem for problem in problems)


def test_known_mood_selectors_pass() -> None:
    assert validate_input(TonightInput(mood_selectors=('cozy', 'want_to_laugh'))) == []


def test_unknown_language_is_rejected() -> None:
    problems = validate_input(TonightInput(language='fr'))
    assert any('Language' in problem for problem in problems)


def test_all_mood_selectors_are_known() -> None:
    for name in MOOD_SELECTORS:
        assert validate_input(TonightInput(mood_selectors=(name,))) == []
