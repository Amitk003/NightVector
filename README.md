# NightVector

Stop scrolling. Start watching.

NightVector is a movie recommendation app that ends decision fatigue. Other
apps show you a long list of movies like the last one you liked. That just
moves the problem. You still have to choose. NightVector does the opposite.
You describe your night, and it gives you one clear, justified answer.

## How it works

You tell the app about tonight. Not about your taste in general, about right
now.

- How much time do you have? (for example 95 minutes)
- How do you feel? (tired, stressed, want to laugh, want something meaningful)
- Who are you with? (alone, partner, friends, family)
- How much energy and attention do you have?
- Any hard rules? (no violence, max runtime, language, content warnings)

NightVector turns that into a "tonight vector", a mathematical snapshot of
this exact moment. Then it filters out any movie that breaks your rules and
ranks what is left with a hybrid machine learning model. You get one or two
picks, a match score, and a plain language reason tied to your own
constraints. No endless scrolling. No 50 options. A decision.

## Why it is different

- Hard rules first. A movie that breaks your time or content rules never
  appears. Never.
- Real machine learning. Content embeddings, collaborative filtering, and a
  hybrid ranker work together. It is not just keyword matching.
- Built for cold starts. The collaborative model works even if you never
  rated a single movie.
- Honest answers. If nothing clears the quality bar, it says so and helps
  you loosen a constraint. It will not force a bad pick.
- Works offline. No API keys needed to run. Keys only add posters,
  trailers, and richer explanations.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate      # macOS / Linux

pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

Open the address Streamlit prints (usually http://localhost:8501).

See docs/getting-started.md for the full setup guide, including the optional
TMDB key.

## The product promise

Most recommenders answer "what should I watch someday?". NightVector answers
the question people actually ask at 9 pm: "what should I watch tonight?" It
gives you one answer, fast, with a reason you can trust. That is the whole
point.

## Documentation

- docs/ : architecture, ML design, data, and development guides.
- memory/ : the project's own memory (idea, roadmap, work log).

## License

MIT. MovieLens data is subject to the MovieLens usage license. TMDB metadata
is subject to TMDB attribution rules.
