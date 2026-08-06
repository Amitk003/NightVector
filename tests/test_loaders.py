"""Tests for the data loaders and clean dataset builder."""

import pandas as pd
from nv.data import loaders


def test_load_movies_raw_parses_year_and_title(tmp_path) -> None:
    movies = loaders.load_movies_raw()
    assert 'year' in movies.columns
    assert 'clean_title' in movies.columns
    row = movies[movies['movieId'] == 1].iloc[0]
    assert row['year'] == 1995
    assert row['clean_title'] == 'Toy Story'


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
        }
    )
    merged = loaders.apply_metadata(movies, metadata)
    assert merged.loc[0, 'runtime_minutes'] == 90
    assert pd.isna(merged.loc[1, 'runtime_minutes'])
    assert merged['has_metadata'].tolist() == [True, False]


def test_empty_metadata_adds_columns() -> None:
    movies = pd.DataFrame({'movieId': [1], 'title': ['A (2000)'], 'genres': ['Comedy']})
    merged = loaders.apply_metadata(movies, pd.DataFrame())
    assert merged['has_metadata'].tolist() == [False]
    assert 'overview' in merged.columns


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


def test_build_clean_dataset_writes_parquet(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(loaders, 'PROCESSED_DIR', tmp_path)
    movies, ratings = loaders.build_clean_dataset()
    assert (tmp_path / 'movies_clean.parquet').exists()
    assert (tmp_path / 'ratings_clean.parquet').exists()
    assert len(movies) > 1000
    assert len(ratings) > 1000


def test_bundled_metadata_is_readable() -> None:
    assert loaders.BUNDLED_METADATA.exists()
    metadata = pd.read_csv(loaders.BUNDLED_METADATA)
    assert len(metadata) >= 20
    assert {'movieId', 'runtime_minutes', 'overview'} <= set(metadata.columns)
