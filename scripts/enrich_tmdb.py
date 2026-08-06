"""Enrich MovieLens movies with TMDB metadata.

Usage:
    python scripts/enrich_tmdb.py

Reads the TMDB_API_KEY from the environment. When a key is present, it maps
each MovieLens movie to a TMDB id using links.csv and fetches runtime,
original language, overview, genres, and vote average. Results are cached in
data/processed/movies_metadata.parquet.

Without a key this script does nothing. The app then uses the bundled sample
metadata (nv/data/sample_metadata.csv), which covers a curated set of well
known movies so the app works fully offline.

TMDB metadata is subject to TMDB attribution rules.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nv.data.loaders import PROCESSED_DIR, load_links_raw, metadata_clean_path

TMDB_API_BASE = 'https://api.themoviedb.org/3/movie'
TMDB_RATE_DELAY_SECONDS = 0.25


def fetch_tmdb_metadata(tmdb_id: int, api_key: str) -> dict:  # noqa: C901 - retry bookkeeping
    """Fetch metadata for one TMDB movie id, or an empty dict on failure.

    TMDB limits requests to about 4 per second. The caller sleeps between
    calls; here we retry a 429/5xx a few times with backoff instead of
    silently dropping the movie.
    """
    url = f'{TMDB_API_BASE}/{tmdb_id}'
    attempts = 3
    for attempt in range(1, attempts + 1):
        response = requests.get(
            url,
            params={'api_key': api_key, 'language': 'en-US'},
            timeout=15,
        )
        if response.status_code == 200:
            return _parse_metadata(response.json())
        if response.status_code in (429, 500, 502, 503, 504) and attempt < attempts:
            wait = TMDB_RATE_DELAY_SECONDS * (2**attempt)
            time.sleep(wait)
            continue
        # 404 means the movie is not on TMDB; others (401, ...) are real problems.
        if response.status_code == 404:
            return {}
        print(
            f'TMDB request failed for movie {tmdb_id}: '
            f'{response.status_code}. Wrote it as missing metadata.'
        )
        return {}
    return {}


def _parse_metadata(data: dict) -> dict:
    genres = '|'.join(g['name'] for g in data.get('genres', []))
    return {
        'runtime_minutes': data.get('runtime'),
        'original_language': data.get('original_language'),
        'overview': data.get('overview'),
        'genres_tmdb': genres,
        'vote_average': data.get('vote_average'),
    }


def enrich_all(api_key: str, delay: float = TMDB_RATE_DELAY_SECONDS) -> pd.DataFrame:
    """Fetch metadata for every movie with a tmdb id, with rate limiting."""
    links = load_links_raw().dropna(subset=['tmdbId'])
    links['tmdbId'] = links['tmdbId'].astype(int)
    records: list[dict] = []
    for _, row in tqdm(links.iterrows(), total=len(links), desc='TMDB enrichment'):
        meta = fetch_tmdb_metadata(int(row['tmdbId']), api_key)
        if meta:
            records.append({'movieId': row['movieId'], **meta})
        time.sleep(delay)
    return pd.DataFrame(records)


def main() -> None:
    api_key = os.getenv('TMDB_API_KEY', '')
    if not api_key:
        print('No TMDB_API_KEY set. Skipping enrichment. The bundled sample metadata is used.')
        return

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    metadata = enrich_all(api_key)
    if metadata.empty:
        print('No metadata fetched. Check the API key and your network.')
        return

    metadata.to_parquet(metadata_clean_path(), index=False)
    print(f'Saved metadata for {len(metadata)} movies to {metadata_clean_path()}')


if __name__ == '__main__':
    main()
