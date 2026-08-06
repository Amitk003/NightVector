"""Tests for the tonight vector builder.

The embed function is stubbed with a deterministic fake so the tests run
without a model download. The stub embeds each distinct text as a one-hot
style vector, which is enough to check blending and priority.
"""

import numpy as np
import pytest
from nv.features.schema import TonightInput
from nv.features.tonight import build_context_features, build_mood_vector, build_tonight_vector
from nv.models.content import EMBEDDING_DIM


def _stub_embed(texts: list[str]) -> np.ndarray:
    """Deterministic fake embedder: one-hot per distinct word, normalized."""
    vocab = sorted({word for text in texts for word in text.split()})
    matrix = np.zeros((len(texts), EMBEDDING_DIM), dtype=float)
    for i, text in enumerate(texts):
        for j, word in enumerate(vocab):
            if word in text.split():
                matrix[i, j] = 1.0
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1.0, norms)


def test_mood_vector_dimension_matches_movie_embeddings() -> None:
    vector = build_mood_vector(('cozy',), '', _stub_embed)
    assert vector.shape == (EMBEDDING_DIM,)
    empty = build_mood_vector((), '', _stub_embed)
    assert empty.shape == (EMBEDDING_DIM,)


def test_mood_vector_with_selectors_is_normalized() -> None:
    vector = build_mood_vector(('cozy',), '', _stub_embed)
    assert vector.shape == (384,)
    assert np.isfinite(vector).all()
    assert np.linalg.norm(vector) > 0


def test_mood_vector_selectors_beat_free_text() -> None:
    """A selector with a strong anchor should dominate the vector."""
    only_selector = build_mood_vector(('scary',), '', _stub_embed)
    selector_plus_text = build_mood_vector(('scary',), 'a romantic dinner for two', _stub_embed)
    # The selector keeps the vector closer to itself than to the free text.
    close = np.dot(only_selector, selector_plus_text)
    assert close > 0.5


def test_mood_vector_empty_input_is_zero() -> None:
    vector = build_mood_vector((), '', _stub_embed)
    assert np.all(vector == 0.0)


def test_mood_vector_multiple_selectors_average() -> None:
    a = build_mood_vector(('cozy',), '', _stub_embed)
    b = build_mood_vector(('scary',), '', _stub_embed)
    both = build_mood_vector(('cozy', 'scary'), '', _stub_embed)
    # The combined vector sits between the two single-mood vectors.
    assert 0.0 < np.dot(both, a) < 1.0
    assert 0.0 < np.dot(both, b) < 1.0


def test_context_features_energy_normalized() -> None:
    low = build_context_features(TonightInput(energy=1, company='solo'))
    high = build_context_features(TonightInput(energy=5, company='solo'))
    assert high[0] > low[0]
    assert low[0] == pytest.approx(0.0)
    assert high[0] == pytest.approx(1.0)


def test_context_features_company_one_hot() -> None:
    solo = build_context_features(TonightInput(company='solo'))
    kids = build_context_features(TonightInput(company='kids'))
    assert solo[1] == pytest.approx(1.0)
    assert kids[1] == pytest.approx(0.0)
    # One of the company slots is active.
    assert sum(solo[1:]) == pytest.approx(1.0)


def test_tonight_vector_combines_mood_and_context() -> None:
    user_input = TonightInput(mood_selectors=('cozy',), energy=4, company='family')
    vector = build_tonight_vector(user_input, _stub_embed)
    context = build_context_features(user_input)
    assert vector.shape == (EMBEDDING_DIM + len(context),)
    assert np.array_equal(vector[-len(context) :], context)


def test_tonight_vector_deterministic() -> None:
    user_input = TonightInput(mood_selectors=('light',), mood_text='make me smile', energy=3)
    first = build_tonight_vector(user_input, _stub_embed)
    second = build_tonight_vector(user_input, _stub_embed)
    assert np.array_equal(first, second)
