"""Train the collaborative SVD model and save it.

Usage:
    python scripts/train_collab.py

Trains an SVD model (20 factors) on the clean ratings table and saves the
foldable model plus the per-movie scores to models_cache/. Training is
deterministic given the seed, so re-running produces the same artifact.

The model is needed for the cold-start fold-in: a brand new user gets a
synthetic pseudo-user row built from the mood, which is folded into the
trained latent space (see nv/models/collaborative.py).
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nv.data.loaders import load_clean_ratings
from nv.models.collaborative import train_collaborative

MODELS_DIR = Path('models_cache')
MODEL_PATH = MODELS_DIR / 'collab_svd.pkl'
SCORES_PATH = MODELS_DIR / 'collab_scores.parquet'


def _save_scores(model, ratings: pd.DataFrame) -> None:
    """Save per-movie collaborative signals (item factors and popularity)."""
    rows = []
    for movie_id in model.movie_ids:
        rows.append(
            {
                'movieId': movie_id,
                'popularity_percentile': model.popularity_percentile.get(movie_id, 0.0),
            }
        )
    scores = pd.DataFrame(rows)
    scores.to_parquet(SCORES_PATH, index=False)


def main() -> None:
    ratings = load_clean_ratings()
    if ratings.empty:
        print('No ratings available. Run scripts/download_data.py first.')
        return

    print(f'Training SVD on {len(ratings)} ratings ...')
    model = train_collaborative(ratings)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open('wb') as handle:
        pickle.dump(model, handle)
    _save_scores(model, ratings)

    print(f'Saved model to {MODEL_PATH}')
    print(f'Saved scores to {SCORES_PATH}')
    print(f'Movies in model: {len(model.movie_ids)}')


if __name__ == '__main__':
    main()
