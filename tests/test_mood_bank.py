"""Tests for the mood bank.

The mood bank is fixed data that bridges UI words and math. Each selector
must have a meaningful, distinct anchor text and non-empty genre weights,
so its vector is non-degenerate and far from its neighbors.
"""

from nv.features.mood_bank import (
    MOOD_BANK,
    anchor_texts,
    get_mood_entry,
    total_genre_weights,
)


def test_bank_is_not_empty() -> None:
    assert len(MOOD_BANK) >= 5


def test_every_entry_has_anchor_text_and_weights() -> None:
    for entry in MOOD_BANK:
        assert entry.anchor_text.strip()
        assert entry.genre_weights


def test_anchor_texts_distinct_between_entries() -> None:
    texts = [entry.anchor_text for entry in MOOD_BANK]
    assert len(set(texts)) == len(texts)


def test_genre_weights_non_degenerate() -> None:
    # The top genre of each mood should differ across the bank, so moods pull
    # toward different movies.
    top_genres = []
    for entry in MOOD_BANK:
        top = max(entry.genre_weights.items(), key=lambda pair: pair[1])[0]
        top_genres.append((entry.name, top))
    assert len({genre for _, genre in top_genres}) >= 4


def test_scary_pulls_toward_horror() -> None:
    scary = get_mood_entry('scary')
    assert scary is not None
    assert scary.genre_weights['Horror'] == 90


def test_want_to_laugh_pulls_toward_comedy() -> None:
    entry = get_mood_entry('want_to_laugh')
    assert entry is not None
    assert entry.genre_weights['Comedy'] == 100


def test_anchor_texts_orders_by_selector() -> None:
    texts = anchor_texts(('cozy', 'scary'))
    assert len(texts) == 2
    assert 'cozy' not in texts  # anchor texts are sentences, not names
    assert texts[0] != texts[1]


def test_total_genre_weights_sums_selected() -> None:
    totals = total_genre_weights(('want_to_laugh', 'scary'))
    assert totals.get('Comedy', 0.0) == 100
    assert totals.get('Horror', 0.0) == 90
    # Both moods overlap on Comedy only for want_to_laugh; check independence.
    assert totals.get('Thriller', 0.0) == 60


def test_unknown_selector_gives_empty() -> None:
    assert get_mood_entry('nope') is None
    assert anchor_texts(('nope',)) == []
    assert total_genre_weights(('nope',)) == {}
