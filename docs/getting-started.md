# Getting started

This guide shows how to set up NightVector on your machine and run it.

## Requirements

- Python 3.11 or newer.
- git.
- A terminal (PowerShell on Windows, bash on Linux or macOS).

No API keys are required to run the app. Without keys the app runs in offline
mode using local data. Keys only add live posters, trailers and nicer
explanations.

## Step 1: get the code

```bash
git clone <repository-url>
cd NightVector0
```

## Step 2: create a virtual environment

```bash
python -m venv .venv
```

Activate it:

- Windows (PowerShell): `.venv\Scripts\activate`
- macOS/Linux: `source .venv/bin/activate`

## Step 3: install dependencies

```bash
pip install -r requirements.txt
```

This installs the libraries the app uses at the moment. Each feature branch
adds the dependencies it needs to requirements.txt.

## Step 4: optional configuration

Copy the example env file and fill in any keys you have.

```bash
copy .env.example .env   # Windows
cp .env.example .env     # macOS/Linux
```

The only key used today is TMDB_API_KEY. It enables live posters and
trailers. Without it the app still works.

## Step 5: run the app

```bash
python -m streamlit run app/streamlit_app.py
```

Open the browser at the address shown by Streamlit (usually
http://localhost:8501).

If you have make installed, `make run` does the same thing.

## Run the tests and linter

```bash
python -m pytest
python -m ruff check .
```

Or, if you have make installed:

```bash
make test
make lint
```

## Troubleshooting

- If `streamlit` is not found as a command, use `python -m streamlit`
  instead. On Windows the standalone command may not be created.
- If a collaborative training step later fails to find "surprise", the
  package must be declared as `scikit-surprise` in requirements.txt, not
  `surprise`. The package named "surprise" on PyPI is a broken dummy.
- If the app shows no data, run the data download script from the scripts
  folder (see data.md). The fallback sample data is used when download fails.