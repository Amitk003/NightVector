# Development

These are the rules for working on this codebase. Follow them for every
change.

## Coding style

- Keep functions small, typed, and focused on one thing.
- Follow the existing style. We use ruff for linting and formatting.
- Run the linter and tests before you commit.

```bash
python -m ruff check .
python -m ruff format .
python -m pytest
```

## Code rules

- No em dashes. The long dash character (U+2014) is not allowed in code or docs.
  Use commas, colons, or a plain hyphen instead.
- No emojis. No Unicode emoji characters in any file.
- No magic numbers. Put settings in nv/config.py and read them from there.
- Functions take typed inputs and return typed results. Add short docstrings.

## How a change is done

1. Create a feature branch from the latest main:
   `git switch -c <feature-name>`
2. Make small, focused commits. One commit does one thing, with a clear
   message. Do not bundle unrelated changes.
3. Keep all tests passing and the linter clean.
4. Push the branch to origin:
   git push -u origin <feature-name>
5. Do not merge. The owner reviews the branch and merges it into main.

## Branch naming

- Name the branch after the feature. Never use the word "phase".
- Examples that match the plan: setup, docs-memory, data, feelings,
  tonight-vector, filters, embeddings, collaborative, hybrid-rank,
  explanations, ui.

## Commits

- Each commit is a single logical change.
- Message format: a short verb phrase in the present tense, for example
  "add config", "fix runtime filter", "rename field".
- The commit history is reviewed, so keep every commit meaningful.

## Tests

- Put unit tests in tests/.
- Name the file after what is tested, for example tests/test_filters.py.
- Cover the main behaviors and the edges. Tests must run fast and without
  network or keys.

## Logging

- Write every session to memory/logs/work.log: what you did, commands run,
  things installed or removed, and decisions made. This folder stays local
  and is not part of the pushed repository.
- Keep the memory and docs files up to date when the design changes.

## Being careful with the repo

- Add data files and trained artifacts to data/ and models_cache/, which are
  gitignored. Do not commit downloaded data or large model files.
- Do not commit .env or any real keys.
- The memory folder is the owner's private project memory. Do not push
  secrets into it.