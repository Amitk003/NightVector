"""Tests for the rule based content flags."""

import pandas as pd
from nv.data.content_flags import (
    KNOWN_FLAG,
    KNOWN_NO_FLAG,
    KNOWN_UNKNOWN,
    classify_flags,
)


def test_violent_overview_is_flagged() -> None:
    flags = classify_flags('A man seeks revenge after a brutal murder.', 'Drama|Crime')
    assert flags.violence == KNOWN_FLAG
    assert flags.sex == KNOWN_NO_FLAG


def test_clean_overview_is_not_flagged() -> None:
    flags = classify_flags('A quiet family learns to cook together.', 'Comedy|Family')
    assert flags.violence == KNOWN_NO_FLAG
    assert flags.sex == KNOWN_NO_FLAG
    assert flags.strong_language == KNOWN_NO_FLAG


def test_missing_overview_is_unknown() -> None:
    flags = classify_flags('', 'Comedy')
    assert flags.violence == KNOWN_UNKNOWN
    assert flags.sex == KNOWN_UNKNOWN
    assert flags.strong_language == KNOWN_UNKNOWN


def test_nan_string_is_treated_as_missing() -> None:
    flags = classify_flags('nan', 'Comedy')
    assert flags.violence == KNOWN_UNKNOWN


def test_violence_genre_flags_even_without_keyword() -> None:
    flags = classify_flags('A quiet night in a small town.', 'Horror')
    assert flags.violence == KNOWN_FLAG


def test_violence_genre_flags_without_overview() -> None:
    flags = classify_flags('', 'Horror')
    assert flags.violence == KNOWN_FLAG


def test_adult_genre_flags_without_overview() -> None:
    flags = classify_flags('', 'Erotica')
    assert flags.sex == KNOWN_FLAG
    assert flags.adult == KNOWN_FLAG


def test_unknown_overview_stays_unknown_without_genre_evidence() -> None:
    flags = classify_flags('', 'Comedy')
    assert flags.violence == KNOWN_UNKNOWN
    assert flags.strong_language == KNOWN_UNKNOWN
    assert flags.adult == KNOWN_NO_FLAG


def test_no_genres_and_no_overview_is_all_clear_default() -> None:
    flags = classify_flags('', '')
    assert flags.asdict() == {
        'violence': KNOWN_NO_FLAG,
        'sex': KNOWN_NO_FLAG,
        'strong_language': KNOWN_NO_FLAG,
        'adult': KNOWN_NO_FLAG,
    }


def test_adult_genre_sets_sex_and_adult() -> None:
    flags = classify_flags('A story about people at night.', 'Erotica')
    assert flags.sex == KNOWN_FLAG
    assert flags.adult == KNOWN_FLAG


def test_missing_overview_in_series_is_unknown() -> None:
    series = pd.Series(['nan', None, 'a normal story'])
    results = series.map(lambda v: classify_flags(str(v), 'Drama').violence)
    assert list(results) == [KNOWN_UNKNOWN, KNOWN_UNKNOWN, KNOWN_NO_FLAG]
