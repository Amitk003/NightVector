"""The mood bank.

This is the fixed table that turns mood words into math. Each mood selector
has two pieces:

- anchor text: a short canonical phrase that describes the mood. It is
  embedded (with the same sentence transformer used for movie descriptions)
  to get the mood's canonical vector.
- genre weights: how strongly the mood pulls toward each genre (positive)
  or away from it (negative).

Selectors that are picked together are combined by averaging their anchor
text, so the resulting vector sits between the chosen moods. Free text is a
soft modifier on top (see tonight.py), not the whole signal.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MoodBankEntry:
    """One mood selector and its math."""

    name: str
    anchor_text: str
    genre_weights: dict[str, float]


# Weight scale: 100 is a strong pull, -100 a strong repulsion. Keep the
# values coarse so different moods stay far from each other in weight space.
MOOD_BANK: tuple[MoodBankEntry, ...] = (
    MoodBankEntry(
        name='tired',
        anchor_text='a low effort, gentle, easy movie that needs little attention',
        genre_weights={'Comedy': 40, 'Drama': 30, 'Animation': 20},
    ),
    MoodBankEntry(
        name='stressed',
        anchor_text='a calming, soothing movie to unwind and relax',
        genre_weights={'Drama': 30, 'Comedy': 30, 'Documentary': 20},
    ),
    MoodBankEntry(
        name='want_to_laugh',
        anchor_text='a funny comedy that makes me laugh out loud',
        genre_weights={'Comedy': 100, 'Animation': 40},
    ),
    MoodBankEntry(
        name='meaningful',
        anchor_text='a thoughtful and meaningful story with depth',
        genre_weights={'Drama': 80, 'Documentary': 50, 'Romance': 30},
    ),
    MoodBankEntry(
        name='scary',
        anchor_text='a scary horror movie that makes my heart race',
        genre_weights={'Horror': 90, 'Thriller': 60, 'Mystery': 40},
    ),
    MoodBankEntry(
        name='cozy',
        anchor_text='a warm, cozy, comforting movie to feel good',
        genre_weights={'Comedy': 40, 'Drama': 30, 'Romance': 40, 'Animation': 20},
    ),
    MoodBankEntry(
        name='romantic',
        anchor_text='a romantic movie full of love and connection',
        genre_weights={'Romance': 80, 'Drama': 50, 'Comedy': 30},
    ),
    MoodBankEntry(
        name='adventurous',
        anchor_text='an exciting adventure with action and surprises',
        genre_weights={'Adventure': 80, 'Action': 60, 'Sci-Fi': 40, 'Fantasy': 40},
    ),
    MoodBankEntry(
        name='thoughtful',
        anchor_text='a thought provoking movie that makes me think',
        genre_weights={'Drama': 70, 'Documentary': 60, 'Mystery': 30},
    ),
    MoodBankEntry(
        name='light',
        anchor_text='a light and playful movie, not too heavy',
        genre_weights={'Comedy': 70, 'Animation': 50, 'Family': 40},
    ),
)


def get_mood_entry(name: str) -> MoodBankEntry | None:
    """Return the bank entry for a mood selector name, or None if unknown."""
    for entry in MOOD_BANK:
        if entry.name == name:
            return entry
    return None


def anchor_texts(selectors: tuple[str, ...]) -> list[str]:
    """Return the anchor texts for the selected moods, in selector order."""
    texts: list[str] = []
    for name in selectors:
        entry = get_mood_entry(name)
        if entry is not None:
            texts.append(entry.anchor_text)
    return texts


def total_genre_weights(selectors: tuple[str, ...]) -> dict[str, float]:
    """Return the summed genre weights across the selected moods."""
    totals: dict[str, float] = {}
    for name in selectors:
        entry = get_mood_entry(name)
        if entry is None:
            continue
        for genre, weight in entry.genre_weights.items():
            totals[genre] = totals.get(genre, 0.0) + weight
    return totals
