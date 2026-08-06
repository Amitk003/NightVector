"""Tests for the data loaders and clean dataset builder.

These tests never touch the downloaded MovieLens data. They point the
loaders at small fixture csv files under tests/fixtures/ so the suite is
hermetic and runs without network or a prior download.
"""

import pandas as pd
import pytest
from nv.data import loaders

FIXTURES = loaders.BUNDLED_DIR.parents[1] / 'tests' / 'fixtures'


@pytest.fixture
def use_fixture_raw(monkeypatch) -> None:
    monkeypatch.setattr(loaders, 'RAW_DIR', FIXTURES)
    monkeypatch.setattr(loaders, 'MOVIES_RAW', FIXTURES / 'movies.csv')


def test_load_movies_raw_parses_year_and_title(use_fixture_raw) -> None:
    movies = loaders.load_movies_raw()
    assert 'year' in movies.columns
    assert 'clean_title' in movies.columns
    row = movies[movies['movieId'] == 1].iloc[0]
    assert row['year'] == 1995
    assert row['clean_title'] == 'Toy Story'


def test_load_ratings_raw_reads_file(use_fixture_raw) -> None:
    ratings = loaders.load_ratings_raw()
    assert 'userId' in ratings.columns
    assert len(ratings) >= 2


def test_load_movies_raw_uses_bundled_sample_when_download_missing(monkeypatch) -> None:
    monkeypatch.setattr(loaders, 'MOVIES_RAW', loaders.RAW_DIR / 'does-not-exist.csv')
    movies = loaders.load_movies_raw()
    assert not movies.empty


def test_load_ratings_uses_bundled_sample_when_download_missing(monkeypatch) -> None:
    monkeypatch.setattr(loaders, 'RATINGS_RAW', loaders.RAW_DIR / 'does-not-exist.csv')
    ratings = loaders.load_ratings_raw()
    assert not ratings.empty


def test_apply_metadata_merges_on_movie_id() -> None:
    movies = pd.DataFrame(
        {'movieId': [1, 2], 'title': ['A (2000)', 'B (2001)'], 'genres': ['Comedy', 'Drama']}
    )
    metadata = pd.DataFrame(
        {
            'movieId': [1],
            'runtime_minutes': [90],
            'overview': ['A funny story.'],
            'original_language': ['en'],
            'vote_average': [7.5],
            'genres_tmdb': ['Comedy'],
        }
    )
    merged = loaders.apply_metadata(movies, metadata)
    assert merged.loc[0, 'runtime_minutes'] == 90
    assert merged.loc[0, 'vote_average'] == 7.5
    assert merged.loc[0, 'genres_tmdb'] == 'Comedy'
    assert pd.isna(merged.loc[1, 'runtime_minutes'])
    assert merged['has_metadata'].tolist() == [True, False]


def test_empty_metadata_adds_columns() -> None:
    movies = pd.DataFrame({'movieId': [1], 'title': ['A (2000)'], 'genres': ['Comedy']})
    merged = loaders.apply_metadata(movies, pd.DataFrame())
    assert merged['has_metadata'].tolist() == [False]
    assert 'overview' in merged.columns
    assert 'vote_average' in merged.columns


def test_add_genre_columns_multi_hot() -> None:
    movies = pd.DataFrame(
        {
            'movieId': [1, 2],
            'title': ['A (2000)', 'B (2001)'],
            'genres': ['Comedy|Drama', 'Comedy'],
        }
    )
    result = loaders.add_genre_columns(movies)
    assert bool(result.loc[0, 'Comedy']) is True
    assert bool(result.loc[0, 'Drama']) is True
    assert bool(result.loc[1, 'Drama']) is False


def test_build_clean_dataset_writes_parquet(tmp_path, monkeypatch, use_fixture_raw) -> None:
    monkeypatch.setattr(loaders, 'PROCESSED_DIR', tmp_path)
    movies, ratings = loaders.build_clean_dataset()
    assert (tmp_path / 'movies_clean.parquet').exists()
    assert (tmp_path / 'ratings_clean.parquet').exists()
    assert not movies.empty
    assert set(movies.columns) >= {'has_metadata', 'year', 'clean_title'}


def test_cache_rebuilds_when_source_is_newer(tmp_path, monkeypatch) -> None:
    """A newer raw file invalidates the cached clean dataset."""
    import os

    monkeypatch.setattr(loaders, 'RAW_DIR', tmp_path)
    movies_raw = tmp_path / 'movies.csv'
    ratings_raw = tmp_path / 'ratings.csv'
    links_raw = tmp_path / 'links.csv'
    movies_raw.write_text('movieId,title,genres\n1,A (2000),Comedy\n')
    ratings_raw.write_text('userId,movieId,rating\n1,1,4.0\n')
    links_raw.write_text('movieId,imdbId,tmdbId\n1,1,0\n')
    monkeypatch.setattr(loaders, 'MOVIES_RAW', movies_raw)
    monkeypatch.setattr(loaders, 'RATINGS_RAW', ratings_raw)
    monkeypatch.setattr(loaders, 'LINKS_RAW', links_raw)
    monkeypatch.setattr(loaders, 'PROCESSED_DIR', tmp_path / 'processed')
    monkeypatch.setattr(loaders, 'BUNDLED_METADATA', tmp_path / 'no_metadata.csv')

    movies, _ = loaders.build_clean_dataset()
    assert len(movies) == 1
    cache = loaders.movies_clean_path()

    # Make the raw file newer than the cache, then load again.
    future = cache.stat().st_mtime + 100
    os.utime(movies_raw, (future, future))
    refreshed = loaders.load_clean_movies()
    assert not refreshed.empty

    # A fresh raw file with two movies must invalidate the one movie cache.
    movies_raw.write_text('movieId,title,genres\n1,A (2000),Comedy\n2,B (2001),Drama\n')
    os.utime(movies_raw, (future + 100, future + 100))
    refreshed = loaders.load_clean_movies()
    assert len(refreshed) == 2


def test_content_flags_added_to_dataset(use_fixture_raw) -> None:
    movies = loaders.load_movies_raw()
    flagged = loaders.add_content_flags(movies)
    assert {'violence', 'sex', 'strong_language', 'adult'} <= set(flagged.columns)


def test_bundled_sample_files_are_readable() -> None:
    assert loaders.BUNDLED_MOVIES.exists()
    assert loaders.BUNDLED_RATINGS.exists()
    movies = pd.read_csv(loaders.BUNDLED_MOVIES)
    ratings = pd.read_csv(loaders.BUNDLED_RATINGS)
    assert not movies.empty
    assert not ratings.empty
    shared = set(movies['movieId']) & set(ratings['movieId'])
    assert len(shared) > 0
