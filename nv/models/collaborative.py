"""Collaborative filtering model with a cold-start fold-in.

The model is an SVD (k factors) trained on the MovieLens ratings. It learns
per-movie item factors and biases. For a brand new user (no rating history)
the app builds a synthetic pseudo-user from the mood, then folds that user
into the trained latent space with a least-squares solve.

The prediction formula is:

    pred(movie) = mu + bu + bi + <pu, qi>

For the fold-in we treat the pseudo-user's user bias as zero (a new user),
center the known ratings by the global mean and item bias:

    y = r_pseudo - mu - bi

and solve for the user latent factor f with a ridge term:

    f = y . Vt . (V . Vt + lambda I)^-1

where V is the item factor matrix (k x n). The prediction for any candidate
movie is then:

    pred(movie) = mu + bi + f . V[:, movie]

The ridge term keeps the solve stable. When the pseudo-user has rated fewer
movies than the number of factors (n < k) the system is underdetermined and
the factor is an unstable minimum-norm estimate, so the code falls back to a
global popularity percentile and labels the pick honestly as popular.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from surprise import SVD, Dataset, Reader

K_FACTORS = 20
RIDGE_LAMBDA = 1.0
RATING_SCALE_MIN = 1.0
RATING_SCALE_MAX = 5.0


@dataclass(frozen=True)
class CollaborativeModel:
    """Trained SVD plus the data needed to fold in new users."""

    model: SVD
    global_mean: float
    movie_ids: tuple[int, ...]  # inner id -> MovieLens movieId
    item_factors: np.ndarray  # (n_movies, k)
    item_biases: np.ndarray  # (n_movies,)
    popularity_percentile: pd.Series  # movieId -> percentile 0..1


def _trainset_movie_ids(trainset) -> list[int]:
    """Return the MovieLens movieId for every inner id in the trainset."""
    ids: list[int] = []
    for inner in range(trainset.n_items):
        ids.append(int(trainset.to_raw_iid(inner)))
    return ids


def train_collaborative(
    ratings: pd.DataFrame,
    n_factors: int = K_FACTORS,
    random_state: int = 42,
    verbose: bool = False,
) -> CollaborativeModel:
    """Train the SVD model on the ratings and return a foldable model."""
    reader = Reader(rating_scale=(RATING_SCALE_MIN, RATING_SCALE_MAX))
    data = Dataset.load_from_df(ratings[['userId', 'movieId', 'rating']], reader)
    trainset = data.build_full_trainset()

    model = SVD(n_factors=n_factors, random_state=random_state, verbose=verbose)
    model.fit(trainset)

    movie_ids = _trainset_movie_ids(trainset)
    n_movies = len(movie_ids)

    item_factors = np.zeros((n_movies, n_factors), dtype=float)
    item_biases = np.zeros(n_movies, dtype=float)
    for inner, movie_id in enumerate(movie_ids):
        item_factors[inner] = model.qi[inner]
        item_biases[inner] = model.bi[inner]

    popularity = _popularity_percentile(ratings)

    return CollaborativeModel(
        model=model,
        global_mean=float(trainset.global_mean),
        movie_ids=tuple(movie_ids),
        item_factors=item_factors,
        item_biases=item_biases,
        popularity_percentile=popularity,
    )


def _popularity_percentile(ratings: pd.DataFrame) -> pd.Series:
    """Return a movieId indexed series with the rating-count percentile.

    A movie with a percentile of 1.0 is the most rated movie in the catalog.
    This is the honest fallback when the cold-start fold-in is unstable.
    """
    counts = ratings['movieId'].value_counts()
    # rank() with pct=True gives 1.0 to the most rated movie, 0.0 to the
    # least. Normalize so the range is (0, 1] instead of [0, 1].
    percentile = counts.rank(pct=True)
    return percentile


def _inner_index(model: CollaborativeModel, movie_id: int) -> int:
    """Return the row index for a movie id in the item factor matrix."""
    try:
        return model.movie_ids.index(movie_id)
    except ValueError:
        raise KeyError(f'Movie {movie_id} is not in the trained model.') from None


def fold_in_user(
    model: CollaborativeModel,
    pseudo_ratings: dict[int, float],
    ridge_lambda: float = RIDGE_LAMBDA,
) -> np.ndarray:
    """Fold a synthetic user into the latent space and return their factor.

    pseudo_ratings maps movieId to a 1-5 rating. The solve is the roadmap
    fold-in: center by mu and item bias, then least squares with a ridge.
    Returns the k-length user factor vector.
    """
    movie_ids = list(pseudo_ratings.keys())
    factor_count = model.item_factors.shape[1]
    if len(movie_ids) < factor_count:
        raise ValueError(
            f'Fold-in needs at least {factor_count} rated movies; got {len(movie_ids)}. '
            'Use the popularity fallback instead.'
        )

    rows = []
    y_values = []
    for movie_id in movie_ids:
        inner = _inner_index(model, movie_id)
        y = pseudo_ratings[movie_id] - model.global_mean - model.item_biases[inner]
        rows.append(model.item_factors[inner])
        y_values.append(y)

    V = np.asarray(rows)  # (n, k): item factors for the rated movies
    y = np.asarray(y_values)  # (n,)
    # f = y V (Vt V + lambda I)^-1 with V as (n, k) item factors. The
    # k-by-k gram keeps the ridge term on the factor space, matching the
    # roadmap form f = y Vt (V Vt + lambda I)^-1 with V as (k, n).
    k = V.shape[1]
    gram = V.T @ V + ridge_lambda * np.eye(k)
    f = (y @ V) @ np.linalg.inv(gram)
    return f


def predict_for_user(
    model: CollaborativeModel,
    user_factor: np.ndarray,
    movie_id: int,
) -> float:
    """Predict the rating for a movie given a folded-in user factor."""
    inner = _inner_index(model, movie_id)
    pred = (
        model.global_mean
        + model.item_biases[inner]
        + float(user_factor @ model.item_factors[inner])
    )
    return float(np.clip(pred, RATING_SCALE_MIN, RATING_SCALE_MAX))


def normalize_rating(rating: float) -> float:
    """Map a 1-5 rating to a 0-1 score."""
    return (rating - RATING_SCALE_MIN) / (RATING_SCALE_MAX - RATING_SCALE_MIN)


def popularity_score(model: CollaborativeModel, movie_id: int) -> float:
    """Return the popularity percentile for a movie, or 0 if unknown."""
    if movie_id not in model.popularity_percentile.index:
        return 0.0
    return float(model.popularity_percentile[movie_id])


def collab_score(
    model: CollaborativeModel,
    movie_id: int,
    user_factor: np.ndarray | None,
) -> float:
    """Return the 0-1 collaborative score for a movie.

    When a folded-in user factor is available, the predicted rating is
    normalized to 0-1. When not (the fallback path), the popularity
    percentile is used and the caller should label the pick as popular.
    Movies that are not in the trained model (never rated) score 0.
    """
    if movie_id not in model.movie_ids:
        return 0.0
    if user_factor is None:
        return popularity_score(model, movie_id)
    predicted = predict_for_user(model, user_factor, movie_id)
    return normalize_rating(predicted)
