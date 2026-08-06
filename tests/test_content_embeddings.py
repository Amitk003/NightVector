"""Tests for the content embedding module.

These tests never download the sentence transformer model. The heavy encode
step is replaced with a deterministic stub so the suite stays hermetic. The
pure math (cosine similarity, description building, incremental caching)
is what these tests cover.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from nv.models import content


def _stub_embed(descriptions: list[str], model_name: str) -> tuple[np.ndarray, str]:
    """Deterministic fake embedder: one hot vector per distinct word."""
    vocab = sorted({word for text in descriptions for word in text.split()})
    matrix = np.zeros((len(descriptions), 384), dtype=float)
    for i, text in enumerate(descriptions):
        for j, word in enumerate(vocab):
            if word in text.split():
                matrix[i, j] = 1.0
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9), model_name


@pytest.fixture
def stub_encode(monkeypatch) -> None:
    monkeypatch.setattr(content, '_encode', _stub_embed)


def _sample_movies() -> pd.DataFrame:
    return pd.DataFrame(
        {
            'movieId': [1, 2, 3],
            'title': ['Toy Story (1995)', 'Toy Story 2 (1999)', 'Saw (2004)'],
            'genres': [
                'Adventure|Animation|Children|Comedy|Fantasy',
                'Adventure|Animation|Children|Comedy|Fantasy',
                'Horror|Thriller',
            ],
            'overview': [
                'A cowboy doll comes to life and befriends other toys.',
                'The toys go on a rescue mission to save their friend.',
                'A killer traps victims in a room with deadly games.',
            ],
            'violence': ['no-flag', 'no-flag', 'flag'],
            'sex': ['no-flag', 'no-flag', 'no-flag'],
            'strong_language': ['no-flag', 'no-flag', 'no-flag'],
            'adult': ['no-flag', 'no-flag', 'no-flag'],
        }
    )


def test_cosine_similarity_bounds_and_identity() -> None:
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0])
    assert content.cosine_similarity(a, a) == pytest.approx(1.0)
    assert content.cosine_similarity(a, b) == pytest.approx(0.0)
    assert content.cosine_similarity(-a, a) == pytest.approx(-1.0)
    assert -1.0 <= content.cosine_similarity(a, -b) <= 1.0


def test_content_score_maps_cosine_to_unit_range() -> None:
    a = np.array([1.0, 0.0, 0.0])
    assert content.content_score(a, a) == pytest.approx(1.0)
    assert content.content_score(a, -a) == pytest.approx(0.0)
    assert 0.0 <= content.content_score(a, np.array([0.0, 1.0, 0.0])) <= 1.0


def test_cosine_to_matrix_returns_one_value_per_row() -> None:
    m1 = np.array([1.0, 0.0, 0.0])
    m2 = np.array([0.0, 1.0, 0.0])
    m3 = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    matrix = np.array([m1, m2, m3])
    vector = np.array([1.0, 0.0, 0.0])
    scores = content.cosine_similarity_to_matrix(vector, matrix)
    assert scores.shape == (3,)
    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == pytest.approx(0.0)
    assert scores[2] == pytest.approx(1.0 / np.sqrt(2))
    assert np.all((scores >= -1.0) & (scores <= 1.0))


def test_build_description_combines_sources() -> None:
    text = content.build_description(
        'A funny story.', 'Comedy|Drama', {'violence': 'flag', 'sex': 'no-flag'}
    )
    assert 'A funny story.' in text
    assert 'Comedy, Drama' in text
    assert 'violence' in text
    assert 'sex' not in text


def test_build_description_without_overview_uses_genres() -> None:
    text = content.build_description('', 'Comedy', {'violence': 'no-flag'})
    assert 'Comedy' in text
    assert 'genres' in text


def test_build_and_save_embeddings_shape_and_meta(stub_encode, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(content, 'MODELS_DIR', tmp_path)
    monkeypatch.setattr(content, 'EMBEDDINGS_PATH', tmp_path / 'movie_embeddings.npy')
    monkeypatch.setattr(content, 'EMBEDDINGS_META_PATH', tmp_path / 'embeddings_meta.json')

    count, model = content.build_and_save_embeddings(_sample_movies())
    assert count == 3

    matrix, movie_ids, meta = content.load_embeddings()
    assert matrix.shape == (3, 384)
    assert movie_ids == [1, 2, 3]
    assert meta['model'] == content.DEFAULT_MODEL_NAME
    assert len(meta['hashes']) == 3


def test_incremental_build_reuses_unchanged_vectors(stub_encode, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(content, 'MODELS_DIR', tmp_path)
    monkeypatch.setattr(content, 'EMBEDDINGS_PATH', tmp_path / 'movie_embeddings.npy')
    monkeypatch.setattr(content, 'EMBEDDINGS_META_PATH', tmp_path / 'embeddings_meta.json')

    movies = _sample_movies()
    content.build_and_save_embeddings(movies)
    first_matrix, _, _ = content.load_embeddings()

    # Change one overview: only that row should get a fresh embedding.
    movies.loc[0, 'overview'] = 'A completely different story about a cowboy.'
    call_log = {'count': 0}

    def counting_stub(descriptions, model_name):
        call_log['count'] = len(descriptions)
        return _stub_embed(descriptions, model_name)

    monkeypatch.setattr(content, '_encode', counting_stub)
    content.build_and_save_embeddings(movies)

    assert call_log['count'] == 1
    second_matrix, _, _ = content.load_embeddings()
    # Unchanged rows (indexes 1, 2) keep their vectors exactly.
    assert np.array_equal(second_matrix[1], first_matrix[1])
    assert np.array_equal(second_matrix[2], first_matrix[2])
    assert not np.array_equal(second_matrix[0], first_matrix[0])


def test_no_reembed_when_nothing_changed(stub_encode, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(content, 'MODELS_DIR', tmp_path)
    monkeypatch.setattr(content, 'EMBEDDINGS_PATH', tmp_path / 'movie_embeddings.npy')
    monkeypatch.setattr(content, 'EMBEDDINGS_META_PATH', tmp_path / 'embeddings_meta.json')

    movies = _sample_movies()
    content.build_and_save_embeddings(movies)

    def failing_stub(descriptions, model_name):  # pragma: no cover
        raise AssertionError('should not re-embed when nothing changed')

    monkeypatch.setattr(content, '_encode', failing_stub)
    count, _ = content.build_and_save_embeddings(movies)
    assert count == 3


def test_text_hash_is_stable() -> None:
    assert content.text_hash('same text') == content.text_hash('same text')
    assert content.text_hash('same text') != content.text_hash('other text')


def test_build_and_save_tfidf_fallback(monkeypatch, tmp_path) -> None:
    """When the sentence transformer is unavailable, TF-IDF still works."""
    monkeypatch.setattr(content, 'MODELS_DIR', tmp_path)
    monkeypatch.setattr(content, 'EMBEDDINGS_PATH', tmp_path / 'movie_embeddings.npy')
    monkeypatch.setattr(content, 'EMBEDDINGS_META_PATH', tmp_path / 'embeddings_meta.json')

    import builtins

    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == 'sentence_transformers':
            raise ImportError('sentence-transformers not installed')
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', blocked_import)
    count, model = content.build_and_save_embeddings(_sample_movies())
    assert model == 'tfidf-fallback'
    assert count == 3
    matrix, _, meta = content.load_embeddings()
    assert matrix.shape[0] == 3
    assert meta['model'] == 'tfidf-fallback'
