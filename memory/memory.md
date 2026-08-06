# Memory

This folder is the memory of the project. If you take over this repo, read
this file first, then read the other files in this folder. They explain what
the project is, why it exists, how the owner works, and what decisions were
made. The git log tells you WHAT changed. This folder tells you WHY.

## What is this project

NightVector (also called ContextRank) is a Streamlit movie recommendation
app. It does not show long lists of similar movies. Instead the user tells
the app about their situation right now (time available, mood, company,
energy, hard rules). The app turns that situation into a mathematical object
called the tonight vector, applies hard filters, and returns one or two
justified picks with a match score and an explanation.

The one sentence purpose: kill decision fatigue. Give one clear choice, fast,
with a reason.

Read memory/idea_research.md for the full idea and design research.

## Repo structure

- app/           Streamlit entry point and UI code.
- nv/            Core library package. It holds nv/config.py today.
  Planned subfolders (added on the branches that build them), each with one
  job:
  - nv/data/       Load and clean datasets.
  - nv/features/   Input parsing, mood bank, tonight vector builder.
  - nv/filters/    Hard constraint filters.
  - nv/models/     Content, collaborative, and hybrid ranker models.
  - nv/explain/    Explanation generator (rules fallback plus optional LLM).
  - nv/utils/      Shared helpers.
- nv/config.py   All runtime settings in one typed place.
- scripts/       CLI tools (download data, train models, verify, evaluate).
- tests/         Test suite. Run with pytest.
- data/          Datasets. Gitignored (downloaded, not source).
- models_cache/  Trained models and embeddings. Gitignored.
- docs/          Project documentation in simple English.
- memory/        This folder. The project's own memory.

## Current build status

- Branch setup/skeleton is complete: project shell, config, dependencies,
  app entry point, tests, linting. App launches with
  `python -m streamlit run app/streamlit_app.py`.
- Branch docs-memory adds this memory folder, docs, and the README.
- Next branches (in order): data pipeline, content embeddings, tonight
  vector and filters, collaborative model, hybrid ranker, explanations,
  Streamlit UI, optional keys enhancements, evaluation and polish.

See memory/roadmap.md for the full plan.

## How the owner works (important patterns)

The owner has specific working rules. Follow them for every change:

1. Feature branches. Each piece of work is done on its own branch created
   from main. Branch names describe the feature and never contain the word
   "phase". Example: setup/skeleton, docs-memory, data, embeddings.
2. No merging. The developer never merges branches. The owner merges each
   branch into main manually, after review.
3. Push after every branch. Every completed branch is pushed to origin, then
   codex reviews it, then the owner reviews it. The developer waits for the
   owner's confirmation before starting the next branch.
4. Many small commits. One commit per logical change, with a clear message.
   The commit history is reviewed, so every commit should be meaningful and
   clean.
5. Best code quality. Follow the existing style. Run ruff and pytest before
   committing. Keep functions small, typed, and tested.
6. No em dashes. Never use the long dash character (U+2014) anywhere in code,
   docs, or README. Use commas, colons, or plain dashes instead.
7. No emojis. Never use emoji characters in code or docs.
8. Simple English. Documentation uses plain, simple language. No fancy words.
9. No sensitive topics. Never mention competitions, hackathons, or anything
   similar in docs or README.
10. Log everything. Every session writes to memory/logs/work.log: what
    commands were run, what was installed or removed, what was decided.
    Keep this file updated so the memory is always current.

## Key technical rules (decided and agreed)

- Hard filters first, ranking second. A movie that breaks a time or content
  rule must never appear as a pick.
- Safety is explicit. Content flags have three values: flag, no-flag,
  unknown. When a safety rule is active, a movie with unknown status is
  excluded, never assumed safe.
- Nothing is better than a bad answer. If the best movie scores below the
  minimum match threshold, the app returns zero picks and asks the user to
  loosen constraints.
- Cold start is the make or break part. The collaborative model must work for
  a brand new user with no rating history. The chosen mechanism is a
  synthetic pseudo-user folded into the trained SVD latent space with a ridge
  term. When the pseudo-user has rated fewer movies than the number of
  factors, fall back to popularity and label the pick honestly as popular.
- Dependencies are added to requirements.txt when the branch that uses them
  is built, not all at once. The skeleton stays light.
- The PyPI package named "surprise" is a broken dummy. The real package is
  "scikit-surprise" (imports as "surprise"). Never add "surprise" to
  requirements.txt.
- On Windows the streamlit command may not exist as an executable. Use
  `python -m streamlit` instead of `streamlit`.

## Useful commands

- Create venv: `python -m venv .venv`
- Install: `.venv/Scripts/python.exe -m pip install -r requirements.txt`
- Run app: `.venv/Scripts/python.exe -m streamlit run app/streamlit_app.py`
- Tests: `.venv/Scripts/python.exe -m pytest`
- Lint: `.venv/Scripts/python.exe -m ruff check .`
- Format: `.venv/Scripts/python.exe -m ruff format .`
