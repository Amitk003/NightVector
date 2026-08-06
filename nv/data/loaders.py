"""Data loading and feature engineering for the movie dataset.

The pipeline reads the raw MovieLens files plus any enriched metadata
(runtime, overview, language) and produces a clean movie table and a clean
ratings table saved as parquet files in data/processed/.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from nv.data.content_flags import classify_flags

RAW_DIR = Path('data/raw/ml-latest-small')
PROCESSED_DIR = Path('data/processed')
BUNDLED_DIR = Path(__file__).parent
BUNDLED_METADATA = BUNDLED_DIR / 'sample_metadata.csv'
BUNDLED_MOVIES = BUNDLED_DIR / 'sample_movies.csv'
BUNDLED_RATINGS = BUNDLED_DIR / 'sample_ratings.csv'

MOVIES_RAW = RAW_DIR / 'movies.csv'
RATINGS_RAW = RAW_DIR / 'ratings.csv'
LINKS_RAW = RAW_DIR / 'links.csv'

_TITLE_YEAR = re.compile(r'\((\d{4})\)\s*$')


def movies_clean_path() -> Path:
    return PROCESSED_DIR / 'movies_clean.parquet'


def ratings_clean_path() -> Path:
    return PROCESSED_DIR / 'ratings_clean.parquet'


def metadata_clean_path() -> Path:
    return PROCESSED_DIR / 'movies_metadata.parquet'


def _parse_year(title: str) -> int | None:
    match = _TITLE_YEAR.search(title)
    if match:
        return int(match.group(1))
    return None


def _clean_title(title: str) -> str:
    return _TITLE_YEAR.sub('', title).strip()


def load_movies_raw() -> pd.DataFrame:
    """Load the raw movies table and add parsed year and clean title.

    Falls back to the bundled sample when the full MovieLens download is
    not present, so the pipeline keeps working offline.
    """
    if MOVIES_RAW.exists():
        df = pd.read_csv(MOVIES_RAW)
    elif BUNDLED_MOVIES.exists():
        df = pd.read_csv(BUNDLED_MOVIES)
    else:
        return pd.DataFrame()
    df['year'] = df['title'].map(_parse_year)
    df['clean_title'] = df['title'].map(_clean_title)
    return df


def load_ratings_raw() -> pd.DataFrame:
    """Load the raw ratings table, falling back to the bundled sample."""
    if RATINGS_RAW.exists():
        return pd.read_csv(RATINGS_RAW)
    if BUNDLED_RATINGS.exists():
        return pd.read_csv(BUNDLED_RATINGS)
    return pd.DataFrame()


def load_links_raw() -> pd.DataFrame:
    """Load the raw links table (movieId to imdbId/tmdbId)."""
    if LINKS_RAW.exists():
        return pd.read_csv(LINKS_RAW)
    return pd.DataFrame()


def load_metadata() -> pd.DataFrame:
    """Load enriched metadata, falling back to the bundled sample.

    The bundled sample covers a curated set of well known movies so the app
    works offline. When the TMDB enrichment script has run, its cached
    parquet file is used instead.
    """
    if metadata_clean_path().exists():
        return pd.read_parquet(metadata_clean_path())
    if BUNDLED_METADATA.exists():
        return pd.read_csv(BUNDLED_METADATA)
    return pd.DataFrame()


def add_genre_columns(movies: pd.DataFrame) -> pd.DataFrame:
    """Expand the pipe separated genres string into multi-hot columns."""
    genre_cols = sorted(
        {
            genre
            for value in movies['genres'].dropna()
            for genre in str(value).split('|')
            if genre and genre != '(no genres listed)'
        }
    )
    for genre in genre_cols:
        movies[genre] = movies['genres'].map(
            lambda value, g=genre: g in str(value).split('|') if pd.notna(value) else False
        )
    return movies


def apply_metadata(movies: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """Merge enriched metadata into the movies table.

    Metadata is optional. When a movie has no metadata row, runtime and
    overview stay empty and the content flags become unknown.
    """
    if metadata.empty:
        for col in ('runtime_minutes', 'overview', 'original_language', 'vote_average'):
            movies[col] = pd.NA
        movies['genres_tmdb'] = pd.NA
        movies['has_metadata'] = False
        return movies

    meta_cols = [
        'movieId',
        'runtime_minutes',
        'overview',
        'original_language',
        'vote_average',
        'genres_tmdb',
    ]
    present = [c for c in meta_cols if c in metadata.columns]
    merged = movies.merge(metadata[present], on='movieId', how='left')
    merged['has_metadata'] = merged['runtime_minutes'].notna() | merged['overview'].notna()
    return merged


def add_content_flags(movies: pd.DataFrame) -> pd.DataFrame:
    """Add per category content flags using the rule based classifier."""

    def _safe_str(value) -> str:
        """Return a clean string, or empty for any missing value."""
        if value is None or pd.isna(value):
            return ''
        return str(value)

    flag_rows = movies.apply(
        lambda row: classify_flags(
            _safe_str(row.get('overview')),
            _safe_str(row.get('genres')),
        ).asdict(),
        axis=1,
    )
    flags = pd.DataFrame(list(flag_rows), index=movies.index)
    return pd.concat([movies, flags], axis=1)


def build_clean_dataset(metadata: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Produce and save the clean movies and ratings parquet files."""
    movies = load_movies_raw()
    movies = apply_metadata(movies, metadata if metadata is not None else load_metadata())
    movies = add_content_flags(movies)
    movies = add_genre_columns(movies)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    movies.to_parquet(movies_clean_path(), index=False)
    ratings = load_ratings_raw()
    ratings.to_parquet(ratings_clean_path(), index=False)
    return movies, ratings


def _source_paths() -> list[Path]:
    """Return the source files that feed the clean dataset."""
    paths = [MOVIES_RAW, RATINGS_RAW, LINKS_RAW]
    if metadata_clean_path().exists():
        paths.append(metadata_clean_path())
    return paths


def _is_cache_stale() -> bool:
    """Return True when the clean cache was built from older source data.

    The cache is rebuilt when any raw MovieLens file or the enriched metadata
    file is newer than the cached movies table. This keeps the loader honest
    after a new download or a new TMDB enrichment run, instead of silently
    serving a stale snapshot.
    """
    movies_cache = movies_clean_path()
    if not movies_cache.exists():
        return True
    cache_mtime = movies_cache.stat().st_mtime
    return any(path.stat().st_mtime > cache_mtime for path in _source_paths() if path.exists())


def load_clean_movies() -> pd.DataFrame:
    """Load the clean movie table, rebuilding it when the cache is stale."""
    if movies_clean_path().exists() and not _is_cache_stale():
        return pd.read_parquet(movies_clean_path())
    movies, _ = build_clean_dataset()
    return movies


def load_clean_ratings() -> pd.DataFrame:
    """Load the clean ratings table, rebuilding it when the cache is stale."""
    if ratings_clean_path().exists() and not _is_cache_stale():
        return pd.read_parquet(ratings_clean_path())
    _, ratings = build_clean_dataset()
    return ratings
