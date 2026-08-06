"""Tests for the hard constraint filters.

The most important behaviors: a movie that breaks a hard rule never survives,
and an "unknown" flagged movie is excluded under an active safety rule,
never assumed safe.
"""

import pandas as pd
import pytest
from nv.features.schema import TonightInput
from nv.filters.constraints import MissingColumnError, apply_hard_filters


def _movies() -> pd.DataFrame:
    return pd.DataFrame(
        {
            'movieId': [1, 2, 3, 4, 5, 6],
            'title': ['A', 'B', 'C', 'D', 'E', 'F'],
            'runtime_minutes': [80, 110, None, 95, 90, 85],
            'year': [1995, 2005, 1990, 2015, 2000, None],
            'original_language': ['en', 'en', None, 'en', 'fr', 'en'],
            'violence': ['no-flag', 'flag', 'unknown', 'no-flag', 'no-flag', 'no-flag'],
            'sex': ['no-flag', 'no-flag', 'unknown', 'flag', 'no-flag', 'no-flag'],
            'strong_language': ['no-flag', 'flag', 'unknown', 'no-flag', 'no-flag', 'no-flag'],
            'adult': ['no-flag', 'no-flag', 'no-flag', 'flag', 'no-flag', 'no-flag'],
        }
    )


def test_no_rules_keeps_everything() -> None:
    result = apply_hard_filters(_movies(), TonightInput(adult_content_ok=True))
    assert len(result) == 6


def test_runtime_filter_removes_over_limit_and_unknown() -> None:
    result = apply_hard_filters(
        _movies(), TonightInput(available_minutes=90, adult_content_ok=True)
    )
    assert set(result['movieId']) == {1, 5, 6}  # 3 has unknown runtime, removed


def test_year_filter() -> None:
    result = apply_hard_filters(_movies(), TonightInput(min_year=2010, adult_content_ok=True))
    assert set(result['movieId']) == {4}


def test_language_filter_removes_non_matching_and_unknown() -> None:
    result = apply_hard_filters(_movies(), TonightInput(language='en', adult_content_ok=True))
    assert set(result['movieId']) == {1, 2, 4, 6}


def test_no_violence_excludes_flagged_and_unknown() -> None:
    result = apply_hard_filters(_movies(), TonightInput(no_violence=True, adult_content_ok=True))
    assert set(result['movieId']) == {1, 4, 5, 6}  # 2 flagged, 3 unknown removed


def test_unknown_is_never_silently_safe() -> None:
    # Movie 3 is violence-unknown. Under an active no_violence rule it must
    # be excluded, even though movie 5 (a clean thriller) stays.
    result = apply_hard_filters(_movies(), TonightInput(no_violence=True, adult_content_ok=True))
    assert 3 not in set(result['movieId'])


def test_no_sex_excludes_flagged_and_unknown() -> None:
    result = apply_hard_filters(_movies(), TonightInput(no_sex=True, adult_content_ok=True))
    # 3 has unknown sex (excluded), 4 is sex-flagged (excluded); 2 is clean.
    assert set(result['movieId']) == {1, 2, 5, 6}


def test_no_strong_language_excludes_flagged_and_unknown() -> None:
    result = apply_hard_filters(
        _movies(), TonightInput(no_strong_language=True, adult_content_ok=True)
    )
    assert set(result['movieId']) == {1, 4, 5, 6}


def test_adult_rule_off_excludes_adult_flagged() -> None:
    # adult_content_ok is False by default, so movie 4 (adult flagged) is out.
    result = apply_hard_filters(_movies(), TonightInput())
    assert 4 not in set(result['movieId'])


def test_adult_content_ok_keeps_adult_flagged() -> None:
    result = apply_hard_filters(_movies(), TonightInput(adult_content_ok=True))
    assert 4 in set(result['movieId'])


def test_kid_friendly_excludes_every_flagged_category() -> None:
    result = apply_hard_filters(_movies(), TonightInput(kid_friendly=True))
    assert set(result['movieId']) == {1, 5, 6}


def test_disabled_rule_has_no_effect() -> None:
    # no_sex is False here, so sex-flagged movie 4 is only kept if adult is ok.
    result = apply_hard_filters(_movies(), TonightInput(no_sex=False, adult_content_ok=True))
    assert 2 in set(result['movieId'])  # violence-flagged but no_violence off
    assert 4 in set(result['movieId'])


def test_filters_combine_in_order() -> None:
    user_input = TonightInput(
        available_minutes=100,
        no_violence=True,
        kid_friendly=True,
    )
    result = apply_hard_filters(_movies(), user_input)
    # Movies 1, 5, 6 fit the time window and are clean in every category.
    assert set(result['movieId']) == {1, 5, 6}


def test_missing_flag_column_raises_clear_error() -> None:
    bare = _movies().drop(columns=['violence', 'sex', 'strong_language', 'adult'])
    with pytest.raises(MissingColumnError, match='missing columns'):
        apply_hard_filters(bare, TonightInput(no_violence=True))
