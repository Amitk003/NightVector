"""Rule based content flags.

Each flag is one of three values:
    "flag"      - the rule found evidence in the movie text
    "no-flag"   - the rule found nothing in the movie text
    "unknown"   - the movie has no text to check, so it cannot be assessed

When a safety rule is active, a movie with "unknown" status is excluded. It is
never silently treated as safe. This is a best effort heuristic based on the
overview and genre names. It is not a substitute for real content advisory
data, and this limitation is documented.
"""

from __future__ import annotations

from dataclasses import dataclass

KNOWN_UNKNOWN = 'unknown'
KNOWN_NO_FLAG = 'no-flag'
KNOWN_FLAG = 'flag'

# Keywords are matched anywhere in the lowercase text.
VIOLENCE_KEYWORDS: tuple[str, ...] = (
    'murder',
    'murders',
    'killing',
    'kill',
    'violence',
    'violent',
    'blood',
    'bloody',
    'gore',
    'horror',
    'slasher',
    'torture',
    'war',
    'assassin',
    'serial killer',
)

SEX_KEYWORDS: tuple[str, ...] = (
    'sex',
    'sexual',
    'erotic',
    'porn',
    'nude',
    'nudity',
    'adult',
)

LANGUAGE_KEYWORDS: tuple[str, ...] = (
    'profanity',
    'foul language',
    'explicit lyrics',
    'strong language',
    'language',
)

# Genres that imply certain content even without a plot overview.
VIOLENCE_GENRES: tuple[str, ...] = ('Horror', 'Thriller', 'Crime', 'War')
EROTIC_GENRES: tuple[str, ...] = ()

ADULT_GENRES: tuple[str, ...] = ('Adult', 'Erotica')


@dataclass(frozen=True)
class ContentFlags:
    """Safety flags for a single movie."""

    violence: str = KNOWN_NO_FLAG
    sex: str = KNOWN_NO_FLAG
    strong_language: str = KNOWN_NO_FLAG
    adult: str = KNOWN_NO_FLAG

    def asdict(self) -> dict[str, str]:
        return {
            'violence': self.violence,
            'sex': self.sex,
            'strong_language': self.strong_language,
            'adult': self.adult,
        }


def _normalize_text(value: str) -> str:
    """Return clean lower text, or an empty string for missing values.

    pandas represents missing text as NaN, which becomes the literal string
    "nan" when converted. That must be treated as missing, never as real
    text, otherwise unassessable movies would look clean.
    """
    if value is None:
        return ''
    text = str(value).strip().lower()
    if text in {'', 'nan', 'none', 'nat'}:
        return ''
    return text


def _classify(text: str, keywords: tuple[str, ...]) -> str:
    """Return flag status for one category given a (possibly empty) text."""
    text = _normalize_text(text)
    if not text:
        return KNOWN_UNKNOWN
    for keyword in keywords:
        if keyword in text:
            return KNOWN_FLAG
    return KNOWN_NO_FLAG


def classify_flags(overview: str, genres: str) -> ContentFlags:
    """Return content flags based on overview text and genre list string.

    The genres string uses the MovieLens pipe format, for example
    "Adventure|Animation|Children|Comedy|Fantasy".
    """
    genre_names: list[str] = []
    if genres:
        genre_names = [g for g in str(genres).split('|') if g]

    if not _normalize_text(overview) and not genre_names:
        return ContentFlags()
    # Unknown if we have no text at all to reason about.
    if not _normalize_text(overview):
        return ContentFlags(
            violence=KNOWN_UNKNOWN,
            sex=KNOWN_UNKNOWN,
            strong_language=KNOWN_UNKNOWN,
        )

    violence = _classify(overview, VIOLENCE_KEYWORDS)
    sex = _classify(overview, SEX_KEYWORDS)
    strong_language = _classify(overview, LANGUAGE_KEYWORDS)

    if violence == KNOWN_NO_FLAG and any(g in VIOLENCE_GENRES for g in genre_names):
        violence = KNOWN_FLAG

    if any(g in ADULT_GENRES for g in genre_names):
        sex = KNOWN_FLAG
        adult = KNOWN_FLAG
    else:
        adult = KNOWN_NO_FLAG

    return ContentFlags(
        violence=violence,
        sex=sex,
        strong_language=strong_language,
        adult=adult,
    )
