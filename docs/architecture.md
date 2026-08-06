# Architecture

This page explains how the code is organized and how a request moves through
the system.

## Folders

- app/ holds the Streamlit entry point and the UI.
- nv/ holds the core library. It is split by responsibility; see below.
- scripts/ holds CLI tools for downloading data and training models.
- tests/ holds the test suite.
- data/ and models_cache/ hold downloaded data and trained artifacts. They
  are gitignored and re-created at runtime.

## The core package (nv/)

The package is split by responsibility. Each submodule owns one job so it
stays small and testable:

- nv/config.py: all runtime settings in one typed place, read from the
  environment.
- nv/data/: loads and cleans the movie dataset, ratings, and metadata. It
  also holds the bundled offline sample data.
- nv/features/: turns form input into structured features and the tonight
  vector. It owns the input schema (schema.py), the mood bank
  (mood_bank.py), and the vector builder (tonight.py).
- nv/filters/: hard constraint filters applied before any scoring
  (constraints.py). A movie that breaks a rule never reaches the ranking
  step.
- nv/models/: the machine learning pieces. It has the content embedding
  module (nv/models/content.py) and the collaborative model with its
  cold-start fold-in (nv/models/collaborative.py and cold_start.py).

The planned subfolder below is added on the branch that builds it:

- nv/explain/: builds the plain language explanation for a pick.

## How a request flows

The whole flow lives in a single recommendation pipeline. In simple terms:

1. Parse. The form input from the UI becomes a structured object. This is
   done by code in nv/features/.
2. Build the tonight vector. The mood text and selectors become an embedding,
   and the numeric and one-hot fields are normalized. The compact mood
   sub-vector (same dimension as the movie embeddings) is what is matched
   against movies in the score step; the context fields are normalized
   alongside it for the downstream scoring. This is also in nv/features/.
3. Hard filter. Any movie that breaks the time, year, language, or content
   rules is removed. This is nv/filters/.
4. Score. The hybrid ranker in nv/models/ combines a content score, a
   collaborative score, and a context score into one final score.
5. Select. The top one or two movies above a minimum threshold are returned.
   If nothing is good enough, the app asks the user to loosen constraints.
6. Explain. nv/explain/ writes a short reason that references the user's own
   constraints (for example, runtime fits the time limit).

## Key rule: filters before scoring

Hard filters always run before the model scores the movies. A movie that
breaks a rule never reaches the scoring step, so it can never be a pick.

## Everything behind the scoring

- Content is precomputed as embeddings so scoring at request time is fast.
- The collaborative model is trained once and saved to models_cache/.
- The hybrid ranker uses three weights: content, collaborative, context.
  These weights are tuned against a small gold benchmark, not by hand.

## Config and env

All settings live in nv/config.py as a typed Settings object. Nothing in the
rest of the code uses magic numbers. Environment variables are read by the
entry point and passed in through Settings.

## Simplicity is on purpose

Each folder owns one concern. Functions stay small, typed, and tested. The
app path from form to pick is short and easy to follow.