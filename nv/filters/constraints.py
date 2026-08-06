"""Hard constraint filters.

Filters run before any ranking. A movie that breaks a hard rule is removed
and can never be a pick. Rules are only active when the user turns them on;
a disabled rule does not remove anything.

Safety semantics: content flags have three values (flag, no-flag, unknown).
When a safety rule is active (for example no_violence) and a movie's status
is unknown, the movie is excluded. Unknown means "could not be assessed",
and under an active safety rule that is never treated as safe.
"""

from __future__ import annotations

import pandas as pd

from nv.features.schema import TonightInput

FLAG_CATEGORIES = ('violence', 'sex', 'strong_language', 'adult')
_NO_FLAG = 'no-flag'

# Columns the filters rely on to apply their rules. They are produced by the
# clean dataset builder (metadata merge and content flags) before filtering.
REQUIRED_COLUMNS = (
    'runtime_minutes',
    'year',
    'original_language',
    *FLAG_CATEGORIES,
)


class MissingColumnError(ValueError):
    """Raised when the filterable columns are absent from the movies table."""


def _require_columns(movies: pd.DataFrame) -> None:
    """Raise a clear error when a column the filters need is missing.

    The filters never guess: if the safety flags or metadata were not merged
    in, the movies cannot be filtered safely, so filtering refuses to run.
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in movies.columns]
    if missing:
        names = ', '.join(missing)
        raise MissingColumnError(
            f'Cannot filter: movies table is missing columns: {names}. '
            'Merge metadata and content flags before applying hard filters.'
        )


def apply_hard_filters(movies: pd.DataFrame, user_input: TonightInput) -> pd.DataFrame:
    """Remove every movie that breaks the user's hard rules.

    Returns the movies that survive all active constraints. Empty rules (0
    minutes, 0 year, any language, all safety toggles off) keep everything.
    Raises MissingColumnError when the required columns are not present.
    """
    _require_columns(movies)
    filtered = movies

    if user_input.available_minutes > 0:
        filtered = _keep_runtime_within(filtered, user_input.available_minutes)

    if user_input.min_year > 0:
        filtered = _keep_year_at_least(filtered, user_input.min_year)

    if user_input.language != 'any':
        filtered = _keep_language(filtered, user_input.language)

    if user_input.no_violence:
        filtered = _exclude_flagged(filtered, 'violence')

    if user_input.no_sex:
        filtered = _exclude_flagged(filtered, 'sex')

    if user_input.no_strong_language:
        filtered = _exclude_flagged(filtered, 'strong_language')

    if not user_input.adult_content_ok:
        filtered = _exclude_flagged(filtered, 'adult')

    if user_input.kid_friendly:
        for category in FLAG_CATEGORIES:
            filtered = _exclude_flagged(filtered, category)

    return filtered


def _keep_runtime_within(movies: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Keep movies whose runtime is known and fits the time window.

    A movie without a runtime value cannot be checked, so it is removed when
    the time rule is active.
    """
    return movies[movies['runtime_minutes'].notna() & (movies['runtime_minutes'] <= minutes)]


def _keep_year_at_least(movies: pd.DataFrame, year: int) -> pd.DataFrame:
    """Keep movies whose release year is known and at least the given year."""
    return movies[movies['year'].notna() & (movies['year'] >= year)]


def _keep_language(movies: pd.DataFrame, language: str) -> pd.DataFrame:
    """Keep movies that match the requested language.

    A movie without a language value is removed when the language rule is
    active, because it cannot be checked.
    """
    return movies[movies['original_language'].notna() & (movies['original_language'] == language)]


def _exclude_flagged(movies: pd.DataFrame, category: str) -> pd.DataFrame:
    """Remove movies that are flagged or unknown for a content category.

    Only movies with a confident "no-flag" stay. Unknown is excluded: under
    an active safety rule, an unassessable movie is never assumed safe.
    """
    return movies[movies[category] == _NO_FLAG]
