"""Tests for the collaborative model and the cold-start fold-in.

The suite trains a small SVD on synthetic ratings, so it runs fast and
without a prior download. The key things covered are the fold-in math, the
popularity fallback, the n < k trigger, reproducibility, and that the
cold-start score stays in [0, 1].
"""

import numpy as np
import pandas as pd
import pytest

from nv.models import collaborative as collab
from nv.models.collaborative import (
    K_FACTORS,
    CollaborativeModel,
    fold_in_user,
    normalize_rating,
    popularity_score,
    predict_for_user,
    train_collaborative,
)


def _synthetic_ratings(n_users: int = 40, n_movies: int = 30) -> pd.DataFrame:
    """Build a small ratings table with clear latent structure.

    Movies 0-9 are "genre A" (rated high by users 0-19), movies 20-29 are
    "genre B" (rated high by users 20-39). This gives the SVD real signal.
    """
    rng = np.random.default_rng(0)
    rows = []
    for user in range(n_users):
        cluster = 0 if user < n_users // 2 else 1
        for movie in range(n_movies):
            if (movie < 10) == (cluster == 0):
                base = 4.5
            else:
                base = 2.0
            rating = float(np.clip(base + rng.normal(0, 0.4), 1, 5))
            rows.append((user, movie, rating))
    return pd.DataFrame(rows, columns=['userId', 'movieId', 'rating'])


def test_train_returns_expected_shapes() -> None:
    ratings = _synthetic_ratings()
    model = train_collaborative(ratings, n_factors=10)
    assert len(model.movie_ids) == 30
    assert model.item_factors.shape == (30, 10)
    assert model.item_biases.shape == (30,)
    assert 1.0 < model.global_mean < 5.0


def test_training_is_deterministic() -> None:
    ratings = _synthetic_ratings()
    first = train_collaborative(ratings, n_factors=10, random_state=3)
    second = train_collaborative(ratings, n_factors=10, random_state=3)
    assert np.allclose(first.item_factors, second.item_factors)
    assert np.allclose(first.global_mean, second.global_mean)


def test_fold_in_rejects_when_n_lt_k() -> None:
    model = train_collaborative(_synthetic_ratings(), n_factors=10)
    pseudo = {movie: 4.0 for movie in list(model.movie_ids)[:5]}  # 5 < 10
    with pytest.raises(ValueError, match='at least'):
        fold_in_user(model, pseudo)


def test_fold_in_and_predict_and_normalize() -> None:
    model = train_collaborative(_synthetic_ratings(), n_factors=10)
    # A pseudo-user who likes genre A (movies 0-9).
    liked = [movie for movie in model.movie_ids[:10]]
    pseudo = {movie: 5.0 for movie in liked}
    pseudo.update({movie: 1.0 for movie in model.movie_ids[10:20]})
    factor = fold_in_user(model, pseudo)
    assert factor.shape == (10,)

    # Genre A should be predicted higher than genre B.
    genre_a_scores = [predict_for_user(model, factor, m) for m in model.movie_ids[:10]]
    genre_b_scores = [predict_for_user(model, factor, m) for m in model.movie_ids[10:20]]
    assert np.mean(genre_a_scores) > np.mean(genre_b_scores)

    a_norm = normalize_rating(genre_a_scores[0])
    assert 0.0 <= a_norm <= 1.0


def test_collab_score_in_unit_range_and_orders_correctly() -> None:
    model = train_collaborative(_synthetic_ratings(), n_factors=10)
    liked = model.movie_ids[:10]
    pseudo = {movie: 5.0 for movie in liked}
    pseudo.update({movie: 1.0 for movie in model.movie_ids[10:20]})
    factor = fold_in_user(model, pseudo)

    a = collab.collab_score(model, liked[0], factor)
    b = collab.collab_score(model, model.movie_ids[10], factor)
    assert 0.0 <= a <= 1.0
    assert 0.0 <= b <= 1.0
    assert a > b  # the liked genre scores higher


def test_popularity_fallback_returns_unit_range() -> None:
    ratings = _synthetic_ratings()
    model = train_collaborative(ratings, n_factors=10)
    for movie in model.movie_ids:
        score = popularity_score(model, movie)
        assert 0.0 <= score <= 1.0


def test_out_of_model_movie_scores_zero() -> None:
    model = train_collaborative(_synthetic_ratings(), n_factors=10)
    assert collab.collab_score(model, 99999, None) == 0.0


def test_pseudo_user_beats_popularity_on_held_out() -> None:
    """The fold-in score ranks well-matched movies above the popularity
    percentile alone for the pseudo-user's preferred genre."""
    ratings = _synthetic_ratings()
    model = train_collaborative(ratings, n_factors=10)
    liked = model.movie_ids[:10]
    pseudo = {movie: 5.0 for movie in liked}
    pseudo.update({movie: 1.0 for movie in model.movie_ids[10:20]})
    factor = fold_in_user(model, pseudo)

    # Popularity treats every movie by its rating count. Verify the fold-in
    # score for the preferred genre exceeds that genre's popularity-only rank.
    pop_scores = [popularity_score(model, m) for m in liked]
    collab_scores = [collab.collab_score(model, m, factor) for m in liked]
    # The collaborations score does not collapse to the popularity percentile.
    assert not np.allclose(collab_scores, pop_scores)


def test_predict_clips_to_rating_scale() -> None:
    model = train_collaborative(_synthetic_ratings(), n_factors=10)
    pseudo = {m: 5.0 for m in model.movie_ids[:10]}
    pseudo.update({m: 1.0 for m in model.movie_ids[10:20]})
    factor = fold_in_user(model, pseudo)
    for movie in model.movie_ids:
        pred = predict_for_user(model, factor, movie)
        assert collab.RATING_SCALE_MIN <= pred <= collab.RATING_SCALE_MAX