"""Typed schema for the user's form input.

The form asks about tonight: how much time, the mood, who is watching, how
much energy, and any hard rules. This module defines one typed object that
holds all of it, plus a small validator that turns bad input into friendly
messages instead of crashes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

COMPANY_OPTIONS: tuple[str, ...] = ('solo', 'partner', 'friends', 'family', 'kids')
ENERGY_MIN = 1
ENERGY_MAX = 5
VALID_LANGUAGES: tuple[str, ...] = ('any', 'en')

# The canonical mood selectors. The mood bank (mood_bank.py) maps each of
# these to an embedding and genre weights.
MOOD_SELECTORS: tuple[str, ...] = (
    'tired',
    'stressed',
    'want_to_laugh',
    'meaningful',
    'scary',
    'cozy',
    'romantic',
    'adventurous',
    'thoughtful',
    'light',
)


@dataclass(frozen=True)
class TonightInput:
    """Everything the user tells the app about tonight."""

    available_minutes: int = 0  # 0 means no time limit
    mood_text: str = ''
    mood_selectors: tuple[str, ...] = field(default_factory=tuple)
    company: str = 'solo'
    energy: int = 3
    min_year: int = 0  # 0 means no year filter
    language: str = 'any'
    no_violence: bool = False
    no_sex: bool = False
    no_strong_language: bool = False
    adult_content_ok: bool = False
    kid_friendly: bool = False


def validate_input(user_input: TonightInput) -> list[str]:
    """Return friendly error messages for invalid input, empty when valid."""
    problems: list[str] = []

    if user_input.available_minutes < 0:
        problems.append('Time available cannot be negative.')

    if not (ENERGY_MIN <= user_input.energy <= ENERGY_MAX):
        problems.append(f'Energy must be between {ENERGY_MIN} and {ENERGY_MAX}.')

    if user_input.company not in COMPANY_OPTIONS:
        options = ', '.join(COMPANY_OPTIONS)
        problems.append(f'Company must be one of: {options}.')

    if user_input.language not in VALID_LANGUAGES:
        problems.append('Language must be "any" or "en".')

    for selector in user_input.mood_selectors:
        if selector not in MOOD_SELECTORS:
            options = ', '.join(MOOD_SELECTORS)
            problems.append(f'Unknown mood selector "{selector}". Pick from: {options}.')

    if user_input.min_year < 0:
        problems.append('Minimum year cannot be negative.')

    return problems
