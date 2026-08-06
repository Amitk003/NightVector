"""Cold-start scoring: build a pseudo-user from the mood and fold it in.

A brand new user has no rating history, so the collaborative model cannot
start from a known user. The chosen mechanism (decided, not accidental):

1. Build a synthetic pseudo-user. Take the mood selectors, get their genre
   weights from the mood bank, and rate the movies in those genres high and
   a contrast set low. This gives the fold-in real preference signal instead
   of a flat average.
2. Fold the pseudo-user into the trained SVD latent space with a ridge term
   (see collaborative.fold_in_user).
3. Score every candidate movie. When the pseudo-user cannot be folded
   (fewer rated movies than factors) fall back to the popularity percentile
   and label the pick honestly as popular.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nv.features.mood_bank import total_genre_weights
from nv.models.collaborative import (
    CollaborativeModel,
    collab_score,
    fold_in_user,
    popularity_score,
)

LIKED_RATING = 5.0
DISLIKED_RATING = 2.0
MAX_PSEUDO_RATED = 40  # enough to exceed any reasonable factor count
CONTRAST_SIZE = 40


def _genre_to_movies(movies: pd.DataFrame) -> dict[str, list[int]]:
    """Map each genre name to its movie ids."""
    mapping: dict[str, list[int]] = {}
    for _, row in movies.iterrows():
        if not row.get('genres'):
            continue
        for genre in str(row['genres']).split('|'):
            if genre and genre != '(no genres listed)':
                mapping.setdefault(genre, []).append(int(row['movieId']))
    return mapping


def build_pseudo_user(
    model: CollaborativeModel,
    movies: pd.DataFrame,
    selectors: tuple[str, ...],
) -> dict[int, float] | None:
    """Build the pseudo-user rating row from the mood selectors.

    Returns a dict of movieId -> rating, or None when no genre has enough
    movies to reach the fold-in threshold (the caller then uses the
    popularity fallback).
    """
    weights = total_genre_weights(selectors)
    if not weights:
        return None

    genre_movies = _genre_to_movies(movies)
    liked: list[int] = []
    for genre, weight in sorted(weights.items(), key=lambda pair: -pair[1]):
        if weight <= 0:
            continue
        for movie_id in genre_movies.get(genre, []):
            if movie_id in model.movie_ids and movie_id not in liked:
                liked.append(movie_id)
    liked = liked[:MAX_PSEUDO_RATED]

    factor_count = model.item_factors.shape[1]
    if len(liked) < factor_count:
        return None

    pseudo: dict[int, float] = {movie: LIKED_RATING for movie in liked}
    # A contrast set from other movies anchors the "not liked" direction.
    others = [m for m in model.movie_ids if m not in liked][:CONTRAST_SIZE]
    pseudo.update({movie: DISLIKED_RATING for movie in others})
    return pseudo


def cold_start_factor(
    model: CollaborativeModel,
    movies: pd.DataFrame,
    selectors: tuple[str, ...],
) -> np.ndarray | None:
    """Return the folded-in user factor for the mood, or None for fallback."""
    pseudo = build_pseudo_user(model, movies, selectors)
    if pseudo is None:
        return None
    return fold_in_user(model, pseudo)


def cold_start_score(
    model: CollaborativeModel,
    movies: pd.DataFrame,
    selectors: tuple[str, ...],
    movie_id: int,
    user_factor: np.ndarray | None = None,
) -> tuple[float, str]:
    """Score one movie for the cold-start user.

    Returns (score in [0, 1], source label). The label is "collaborative"
    when the fold-in was used and "popular" when the fallback ran, so
    explanations can be honest about where the score came from.
    """
    if user_factor is None:
        factor = cold_start_factor(model, movies, selectors)
    else:
        factor = user_factor

    if factor is None:
        return popularity_score(model, movie_id), 'popular'
    return collab_score(model, movie_id, factor), 'collaborative'
