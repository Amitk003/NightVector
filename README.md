# NightVector (ContextRank)

A Streamlit movie recommendation app that fights **decision fatigue**. Instead of
returning a long list of "movies like X", you describe *tonight* — how much time you
have, your mood, who you're with, and any hard rules — and NightVector turns that into a
**tonight vector**, applies hard filters, and returns **one or two justified picks**.

## Quick start

```bash
# Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate      # macOS / Linux

# Install dependencies
pip install -r requirements.txt

# Configure (optional — the app runs fine with no keys)
copy .env.example .env         # Windows
cp .env.example .env           # macOS / Linux

# Run the app
make run                        # or: streamlit run app/streamlit_app.py
```

Without a `TMDB_API_KEY` the app runs in offline mode (no live posters/trailers).
Nothing else requires a key.

## Development

```bash
make lint    # ruff check
make test    # pytest
```

## Project structure

```
app/            Streamlit entry point and UI
nv/             Core library package (matching logic)
scripts/        CLI tooling (data download, training, eval)
data/           Datasets (gitignored)
models_cache/   Trained artifacts + embeddings (gitignored)
tests/          Test suite
```

See [ROADMAP.md](ROADMAP.md) for the phased build plan.

## License

MIT. MovieLens data is subject to the
[MovieLens usage license](https://grouplens.org/datasets/movielens/); TMDB metadata is
subject to [TMDB attribution requirements](https://www.themoviedb.org/documentation/api).