"""Build the tonight vector from the form input.

The tonight vector is a single mathematical snapshot of the current moment.
It has two parts:

- mood vector: the selected mood selectors are anchored by the mood bank,
  and free text is a soft modifier on top. Selector priority beats free text
  on purpose: "want to laugh" means comedy even if the free text is vague.
- context features: normalized numeric and one-hot fields (energy, company).

The mood vector lives in the same embedding space as the movie descriptions,
so cosine similarity between a movie vector and the mood vector measures how
well the movie fits the mood.
"""

from __future__ import annotations

import numpy as np

from nv.features.mood_bank import anchor_texts
from nv.features.schema import COMPANY_OPTIONS, ENERGY_MAX, ENERGY_MIN, TonightInput
from nv.models.content import EMBEDDING_DIM

# How much the free text counts against the selected mood selectors. The
# selectors anchor the mood; the free text only nudges it.
FREE_TEXT_WEIGHT = 0.3
SELECTOR_WEIGHT = 0.7


def _embed_texts(texts: list[str], embed_fn) -> np.ndarray:
    """Embed a list of texts into a matrix, one row per text."""
    if not texts:
        return np.zeros((0, EMBEDDING_DIM), dtype=float)
    return np.asarray(embed_fn(texts), dtype=float)


def build_mood_vector(
    selectors: tuple[str, ...],
    free_text: str,
    embed_fn,
) -> np.ndarray:
    """Return the mood vector for the selected moods and free text.

    The selectors anchor the mood; their anchor texts are averaged into one
    vector. Free text (when present) is embedded and blended in with a small
    weight. When nothing is selected or written, a zero vector is returned.
    """
    anchors = anchor_texts(selectors)
    parts: list[tuple[np.ndarray, float]] = []

    if anchors:
        anchor_matrix = _embed_texts(anchors, embed_fn)
        selector_vector = anchor_matrix.mean(axis=0)
        parts.append((selector_vector, SELECTOR_WEIGHT))

    text = free_text.strip()
    if text:
        text_matrix = _embed_texts([text], embed_fn)
        parts.append((text_matrix[0], FREE_TEXT_WEIGHT))

    if not parts:
        return np.zeros((EMBEDDING_DIM,), dtype=float)

    total = np.zeros_like(parts[0][0])
    weight_sum = 0.0
    for vector, weight in parts:
        total = total + vector * weight
        weight_sum += weight
    return total / weight_sum


def _one_hot_company(company: str) -> np.ndarray:
    return np.array([1.0 if company == option else 0.0 for option in COMPANY_OPTIONS])


def build_context_features(user_input: TonightInput) -> np.ndarray:
    """Return normalized numeric and one-hot features from the input."""
    energy_range = ENERGY_MAX - ENERGY_MIN
    normalized_energy = (user_input.energy - ENERGY_MIN) / energy_range
    features = np.concatenate(
        [
            np.array([normalized_energy]),
            _one_hot_company(user_input.company),
        ]
    )
    return features


def build_tonight_vector(user_input: TonightInput, embed_fn) -> np.ndarray:
    """Build the full tonight vector: mood vector plus context features."""
    mood = build_mood_vector(user_input.mood_selectors, user_input.mood_text, embed_fn)
    context = build_context_features(user_input)
    return np.concatenate([mood, context])
