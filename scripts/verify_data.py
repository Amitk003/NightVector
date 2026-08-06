"""Print a summary of the prepared dataset.

Usage:
    python scripts/verify_data.py

Builds the clean dataset if needed, then prints counts for movies, ratings,
metadata coverage, and content flag coverage, including how many movies have
"unknown" safety status (movies that could not be assessed).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nv.data.loaders import build_clean_dataset, load_clean_movies, load_clean_ratings


def main() -> None:
    if not load_clean_movies().empty:
        movies, ratings = load_clean_movies(), load_clean_ratings()
    else:
        movies, ratings = build_clean_dataset()

    print('NightVector data summary')
    print('========================')
    print(f'movies            : {len(movies)}')
    print(f'ratings           : {len(ratings)}')
    print(f'users             : {ratings["userId"].nunique() if not ratings.empty else 0}')
    print(f'movies with year  : {movies["year"].notna().sum()}')
    print(f'with metadata     : {movies["has_metadata"].sum()}')
    print(f'with overview     : {movies["overview"].notna().sum()}')
    print(f'with runtime      : {movies["runtime_minutes"].notna().sum()}')

    for category in ('violence', 'sex', 'strong_language', 'adult'):
        flagged = (movies[category] == 'flag').sum()
        unknown = (movies[category] == 'unknown').sum()
        print(f'flag {category:<15}: {flagged} flagged, {unknown} unknown')

    empty_genres = movies['genres'].isna().sum() + (movies['genres'] == '(no genres listed)').sum()
    print(f'no genres listed  : {empty_genres}')


if __name__ == '__main__':
    main()
