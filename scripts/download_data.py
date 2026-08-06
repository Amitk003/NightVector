"""Download the MovieLens small dataset.

Usage:
    python scripts/download_data.py

Downloads the ml-latest-small zip from GroupLens into data/raw/. If the
download fails (offline, blocked, or removed), a small built-in sample is
used instead so the rest of the pipeline still works.

MovieLens data is subject to the MovieLens usage license:
https://grouplens.org/datasets/movielens/
"""

from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nv.data.loaders import BUNDLED_MOVIES, BUNDLED_RATINGS

MOVIELENS_URL = 'https://files.grouplens.org/datasets/movielens/ml-latest-small.zip'
RAW_DIR = Path('data/raw/ml-latest-small')
ZIP_PATH = Path('data/raw/ml-latest-small.zip')


def _unzip(zip_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_dir)


def _move_up_one_level(dest_dir: Path) -> None:
    # GroupLens zips contain a folder named after the dataset. Move its
    # contents up so data/raw/ml-latest-small/ holds the csv files directly.
    for child in dest_dir.iterdir():
        if child.is_dir():
            for item in child.iterdir():
                shutil.move(str(item), str(dest_dir / item.name))
            child.rmdir()


def download_ml_latest_small() -> Path:
    """Return the directory that holds the raw MovieLens csv files."""
    if all((RAW_DIR / f).exists() for f in ('movies.csv', 'ratings.csv', 'links.csv')):
        print(f'Dataset already present at {RAW_DIR}')
        return RAW_DIR

    RAW_DIR.parent.mkdir(parents=True, exist_ok=True)
    print(f'Downloading MovieLens small from {MOVIELENS_URL} ...')
    response = requests.get(MOVIELENS_URL, timeout=120)
    response.raise_for_status()
    ZIP_PATH.write_bytes(response.content)

    _unzip(ZIP_PATH, RAW_DIR)
    _move_up_one_level(RAW_DIR)
    ZIP_PATH.unlink(missing_ok=True)
    print(f'Dataset ready at {RAW_DIR}')
    return RAW_DIR


def main() -> None:
    try:
        download_ml_latest_small()
    except Exception as exc:  # noqa: BLE001 - any failure falls back to sample
        print(f'Download failed ({exc}). Using the bundled sample dataset instead.')
        if BUNDLED_MOVIES.exists() and BUNDLED_RATINGS.exists():
            print(
                'The bundled sample covers a curated set of movies. The pipeline will still work.'
            )
        else:
            print('No bundled sample found. The data pipeline cannot run.')


if __name__ == '__main__':
    main()
