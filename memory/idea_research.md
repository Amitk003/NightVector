# Idea and Research

This file captures the original idea for the project and the research notes
that shaped the design. It is the source of truth for WHY the project exists
and HOW it is supposed to behave.

## The problem

Most movie recommendation apps show long lists of "movies like X". That does
not help a person who is tired after work and just wants to pick a movie
tonight. The real problem is not finding similar movies. The real problem is
decision fatigue. Too many choices, no clear answer.

## The idea

NightVector (also called ContextRank) works the opposite way. Instead of
"movies like X", the user describes their situation right now:

- How much time they have (for example 95 minutes).
- Their mood or the feeling they want (tired, stressed, want to laugh, want
  something meaningful, and so on).
- Who they are with (alone, partner, friends, family).
- Their energy and attention level.
- Hard rules (no violence, max runtime, language, content warnings, and so on).

The system turns this situation into a temporary mathematical object called
the "tonight vector". Then a hybrid machine learning model finds the one or
two movies that best match that vector, under the hard rules. The goal is to
end endless scrolling and give a clear, justified decision quickly.

## How it works

1. The user fills a small form.
2. The system parses the input into structured features plus a text embedding
   of the mood.
3. The system builds the tonight vector.
4. The system applies hard filters first. Any movie that breaks the time or
   content rules is removed before scoring.
5. The system scores the remaining movies with a hybrid model.
6. The system returns the top 1 to 2 picks with a match score and a clear
   explanation that references the user's own constraints.
7. The user sees a focused result card and can accept or refine.

## Machine learning parts

- Content embeddings: a sentence transformer turns movie plots, genres and
  tags into vectors.
- Collaborative filtering: a trained model (matrix factorization) learns
  patterns like "people who liked these movies also liked those".
- Tonight vector: combines the mood embedding with numeric and one-hot
  features from the form.
- Hybrid ranker: a lightweight model that mixes content similarity,
  collaborative score, and how well the movie fits the current context.
- Optional light feedback loop inside a session.

Hard filters always come before ranking. The system never suggests a movie
that breaks the time or content rules.

## Design choices

- Pure content based systems (TF-IDF plus cosine) are everywhere and feel
  generic. NightVector adds real trained ML (collaborative signals plus
  context aware ranking) at an intermediate level.
- The "tonight vector" framing makes the fuzzy part (mood) concrete and easy
  to explain and demo.
- Returning only 1 to 2 options with explanations directly attacks decision
  fatigue instead of creating more choice.

## Data sources

- MovieLens: rating history used to train the collaborative model. Subject to
  the MovieLens usage license.
- TMDB: movie metadata such as runtime, overview, genres, posters, trailers.
  Subject to TMDB attribution rules.
- The app must work fully offline with cached data. TMDB and LLM keys are
  optional extras.

## Tech stack

- Python and Streamlit for the UI.
- sentence-transformers for embeddings.
- scikit-surprise or scikit-learn for the collaborative model.
- TMDB for metadata and posters.
- MovieLens for training data.
- Optional free tier LLM for nicer explanations, with a pure ML fallback.

## Key technical decisions (from roadmap review)

- Hard filters first, ranking second. This is a hard rule of the project.
- Unknown safety flags are treated as unsafe when a safety rule is active.
  A movie with no overview is never silently assumed safe.
- Nothing is better than a bad answer. If no movie clears the minimum score,
  the app says "loosen your constraints" instead of forcing a pick.
- Cold start for collaborative filtering is the hardest part. The chosen
  approach is a synthetic pseudo-user folded into the trained SVD latent
  space with a ridge term. If the pseudo-user rated fewer movies than the
  number of factors, fall back to popularity and label it honestly.
- A thin vertical slice (content only, TF-IDF) is built first to prove the
  product loop before building the heavy ML.
- Weight tuning uses a small gold benchmark collected from real user feedback.
  Session feedback never overwrites the tuned weights.
