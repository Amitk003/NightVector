# Data

This page explains where the data comes from, how it is prepared, and how the
app works offline.

## Sources

- MovieLens: a well known public dataset of user ratings for movies. It is
  used to train the collaborative model. It is subject to the MovieLens usage
  license. The download script records the license in the README.
- TMDB (The Movie Database): movie metadata such as runtime, language,
  overview, genres, and average vote. Posters and trailers come from TMDB at
  request time when an API key is present.

## How data is prepared

1. The download script fetches MovieLens ratings into data/raw/.
2. The enrichment script maps MovieLens movie ids to TMDB ids using the
  links file, then pulls runtime, language, overview, genres, and vote
  average. Results are cached to data/processed/.
3. Feature engineering creates:
   - runtime_minutes from the TMDB runtime value.
   - original_language (the movie's language).
   - multi-hot genre columns.
   - content flags (violence, sex, strong language) from a keyword rule
     based on overview and genres.
   - a third flag value: unknown, for movies with no overview.
4. The clean movie table and ratings table are saved as parquet files.

## Content flags and safety

Content flags have three values: flag, no-flag, unknown.

- flag means the rule based check found evidence in the overview or genres.
- no-flag means the check found nothing.
- unknown means the movie has no overview and could not be checked.

When a safety rule is active (for example "no violence"), movies with an
unknown flag are excluded. They are never silently treated as safe.

## Offline mode

The app works with no keys and no network at runtime:

- Metadata is cached locally in data/processed/.
- If the MovieLens download fails, the loaders fall back to a bundled sample
  of curated movies together with real ratings (nv/data/sample_movies.csv and
  nv/data/sample_ratings.csv), so the pipeline still produces a dataset.
- Posters fall back to local placeholder images.
- Explanations fall back to the rules based generator.

Keys only add extras: live posters, trailers, and richer LLM explanations.

## Data verification

The script scripts/verify_data.py prints a summary of the dataset: how many
movies have runtime and overview, how many are unknown for flags, and any
quality issues. It runs after the data pipeline is built.

## Where files live

- data/raw/: downloaded files (gitignored).
- data/processed/: cleaned parquet files (gitignored).
- models_cache/: embeddings and trained models (gitignored).
- nv/data/sample_metadata.csv, sample_movies.csv and sample_ratings.csv: a
  static sample dataset shipped in the repo for the offline, no-download case.