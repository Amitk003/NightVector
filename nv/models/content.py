"""Content based scoring: plot embeddings and cosine similarity.

A movie is turned into a text description (overview plus genres plus content
tags) and embedded into a dense vector. Similar movies sit close together in
that space. The mood side of the app produces its own vector, and the match
between a movie and the mood is the cosine similarity between the two.

The heavy embedding model is only loaded when a vector is actually needed.
The cosine math and the description builder are pure functions that are easy
to test.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nv.data.loaders import load_clean_movies

MODELS_DIR = Path('models_cache')
EMBEDDINGS_PATH = MODELS_DIR / 'movie_embeddings.npy'
EMBEDDINGS_META_PATH = MODELS_DIR / 'embeddings_meta.json'

DEFAULT_MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
EMBEDDING_DIM = 384

_FLAG_COLUMNS = ('violence', 'sex', 'strong_language', 'adult')


def embeddings_path() -> Path:
    """Return the path of the cached movie embeddings array."""
    return EMBEDDINGS_PATH


def embeddings_meta_path() -> Path:
    """Return the path of the sidecar json for the embeddings cache."""
    return EMBEDDINGS_META_PATH


def build_description(overview: str, genres: str, flags: dict[str, str]) -> str:
    """Build the text that represents a movie for embedding.

    The description combines the plot overview, the genre list, and any
    content flags that were raised. Movies without an overview still get a
    useful description from their genres and tags.
    """
    parts: list[str] = []
    if overview:
        parts.append(str(overview).strip())
    if genres:
        parts.append('genres: ' + str(genres).replace('|', ', '))
    flagged = [name for name, status in flags.items() if status == 'flag']
    if flagged:
        parts.append('contains: ' + ', '.join(flagged))
    return ' '.join(parts)


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector
    return vector / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors, in the range [-1, 1]."""
    a_norm = _normalize(np.asarray(a, dtype=float))
    b_norm = _normalize(np.asarray(b, dtype=float))
    return float(np.clip(np.dot(a_norm, b_norm), -1.0, 1.0))


def cosine_similarity_to_matrix(vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity of a vector against every row of a matrix.

    Returns one value per row. The matrix is expected to be already
    normalized (embeddings are stored normalized); the query vector is
    normalized here.
    """
    query = _normalize(np.asarray(vector, dtype=float))
    rows = np.asarray(matrix, dtype=float)
    dots = rows @ query
    return np.clip(dots, -1.0, 1.0)


def content_score(movie_vector: np.ndarray, mood_vector: np.ndarray) -> float:
    """How well a movie matches a mood vector, scaled to the range [0, 1]."""
    return (cosine_similarity(movie_vector, mood_vector) + 1.0) / 2.0


def text_hash(description: str) -> str:
    """Return a stable hash for a movie description."""
    return hashlib.sha256(description.encode('utf-8')).hexdigest()


def load_embeddings() -> tuple[np.ndarray, list[str], dict]:
    """Load the cached embeddings array, its movie ids, and its meta.

    Returns empty data when the cache is missing, so callers can fall back
    gracefully. The meta dict contains the model name and dimension.
    """
    if not EMBEDDINGS_PATH.exists() or not EMBEDDINGS_META_PATH.exists():
        return np.zeros((0, EMBEDDING_DIM), dtype=float), [], {}
    matrix = np.load(EMBEDDINGS_PATH)
    meta = json.loads(EMBEDDINGS_META_PATH.read_text(encoding='utf-8'))
    return matrix, list(meta.get('movie_ids', [])), meta


def build_description_rows(movies: pd.DataFrame) -> list[dict]:
    """Build one description record per movie row.

    Each record has the movie id, the description text, and a stable hash of
    that text so the embedding cache can tell when a movie changed.
    """

    def _safe_str(value) -> str:
        """Return a clean string, or empty for any missing value."""
        if value is None or pd.isna(value):
            return ''
        return str(value)

    rows = []
    for _, row in movies.iterrows():
        flags = {name: row.get(name, 'no-flag') for name in _FLAG_COLUMNS}
        description = build_description(
            _safe_str(row.get('overview')),
            _safe_str(row.get('genres')),
            flags,
        )
        rows.append(
            {
                'movie_id': int(row['movieId']),
                'description': description,
                'description_hash': text_hash(description),
            }
        )
    return rows


def _encode(descriptions: list[str], model_name: str) -> tuple[np.ndarray, str]:
    """Embed descriptions with the requested model, falling back to TF-IDF."""
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
        vectors = model.encode(descriptions, convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(vectors, dtype=float), model_name
    except Exception as exc:  # noqa: BLE001 - any failure falls back to TF-IDF
        from sklearn.feature_extraction.text import TfidfVectorizer

        print(f'Sentence transformer unavailable ({exc}). Using TF-IDF fallback.')
        vectorizer = TfidfVectorizer(max_features=EMBEDDING_DIM)
        matrix = vectorizer.fit_transform(descriptions)
        return matrix.toarray(), 'tfidf-fallback'


def build_and_save_embeddings(
    movies: pd.DataFrame | None = None,
    model_name: str = DEFAULT_MODEL_NAME,
) -> tuple[int, str]:
    """Embed every movie description and save the cache, incrementally.

    Descriptions that are already cached with the same hash are reused, so a
    small metadata change does not re-embed the whole catalog. Only new or
    changed movies are sent to the model. Returns (movies embedded, model
    used).
    """
    if movies is None:
        movies = load_clean_movies()

    rows = build_description_rows(movies)
    if not rows:
        return 0, model_name

    # Index the previous cache by movie id so unchanged vectors can be reused.
    old_matrix, old_ids, old_meta = load_embeddings()
    old_ids_str = [str(movie_id) for movie_id in old_ids]
    old_by_id = dict(zip(old_ids_str, old_matrix, strict=True)) if old_matrix.size else {}
    old_hashes = dict(zip(old_ids_str, old_meta.get('hashes', []), strict=True))

    # A row needs a fresh embedding when it is new or its text changed.
    changed_indexes = [
        i
        for i, row in enumerate(rows)
        if old_by_id.get(str(row['movie_id'])) is None
        or old_hashes.get(str(row['movie_id'])) != row['description_hash']
    ]

    if changed_indexes:
        fresh_matrix, used_model = _encode(
            [rows[i]['description'] for i in changed_indexes], model_name
        )
    else:
        fresh_matrix = np.zeros((0, EMBEDDING_DIM), dtype=float)
        used_model = old_meta.get('model', model_name)

    dimension = int(fresh_matrix.shape[1]) if fresh_matrix.size else EMBEDDING_DIM

    # Reassemble in catalog order, reusing unchanged vectors where possible.
    final_matrix = np.zeros((len(rows), dimension), dtype=float)
    fresh_index = 0
    reused = 0
    for i, row in enumerate(rows):
        movie_id = str(row['movie_id'])
        if old_hashes.get(movie_id) == row['description_hash'] and movie_id in old_by_id:
            final_matrix[i] = old_by_id[movie_id]
            reused += 1
        else:
            final_matrix[i] = fresh_matrix[fresh_index]
            fresh_index += 1

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_PATH, final_matrix)
    meta = {
        'model': used_model,
        'dimension': int(final_matrix.shape[1]),
        'movie_ids': [r['movie_id'] for r in rows],
        'hashes': [r['description_hash'] for r in rows],
    }
    EMBEDDINGS_META_PATH.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding='utf-8')
    print(f'Embedded {len(rows)} movies with {used_model} ({reused} reused).')
    return len(rows), used_model
