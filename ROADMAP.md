# NightVector (ContextRank) — Development Roadmap

> Goal: a Streamlit movie recommendation app that turns "tonight's situation" into a
> **tonight vector**, applies hard filters, then ranks the survivors with a hybrid ML
> model to return 1–2 justified picks. Kills decision fatigue.

Environment: Windows / PowerShell 5.1, Python 3.11.9, pip 24.0, git available.

---

## Guiding Principles

- **Hard filters first, ranking second.** Never suggest something that breaks time/content rules.
- **Small, testable increments.** Every phase ends with something runnable and verifiable.
- **Local-first, API-light.** Offline data & cached embeddings so the app works with no keys;
  TMDB/LLM are optional enhancements behind fallbacks.
- **Deterministic where it matters.** Pin seeds so demos are reproducible.
- **Nothing is better than a bad answer.** If no candidate clears a minimum-quality bar, we say
  "loosen constraints" rather than force a pick. This is the product's whole point.
- **Safety is explicit, not implicit.** A movie we cannot assess for a safety rule is treated as
  "unknown", never silently passed. Unknowable ≠ safe.

---

## Phase 0 — Project Skeleton & Tooling

**Goal:** A runnable, well-structured Python project that installs and lints.

### Tasks
1. Init git repo (`.gitignore`, first commit).
2. Create project layout:
   ```
   NightVector0/
   ├── .gitignore
   ├── .env.example
   ├── README.md
   ├── ROADMAP.md
   ├── requirements.txt
   ├── Makefile (or scripts/run.ps1)
   ├── app/                # Streamlit app
   │   ├── streamlit_app.py
   │   ├── ui/             # form, result card components
   │   └── state.py        # session state
   ├── nv/                 # core library package
   │   ├── __init__.py
   │   ├── config.py
   │   ├── data/           # loaders, raw + processed data
   │   ├── features/       # parsing, tonight vector builder
   │   ├── filters/        # hard constraint filters
   │   ├── models/         # content, collaborative, hybrid ranker
   │   ├── explain/        # explanation generator (LLM + ML fallback)
   │   └── utils/
   ├── data/               # downloaded datasets (gitignored)
   ├── models_cache/       # trained artifacts + embeddings (gitignored)
   ├── scripts/            # download_data.py, train_*.py
   └── tests/
   ```
3. `requirements.txt` with pinned baseline: streamlit, pandas, numpy, scikit-learn,
   sentence-transformers, python-dotenv, requests, pytest, ruff.
4. Config via `nv/config.py` reading `.env` (TMDB key optional).
5. Basic `streamlit_app.py` placeholder + smoke test that it imports.
6. Ruff config + `pytest` scaffolding with one passing test.

### Deliverables
- Runnable `streamlit run app/streamlit_app.py` (empty shell).
- `pytest` passes; `ruff check` passes.

### Acceptance Criteria
- [ ] `pip install -r requirements.txt` works on this machine.
- [ ] App launches without errors.
- [ ] CI-equivalent local checks (`ruff`, `pytest`) green.

---

## Phase 0.5 — Thin Vertical Slice (Content-Only First Light)

**Goal:** A throwaway end-to-end loop *before* the heavy ML, so the product thesis
("one justified pick, never a list") is demoable within days and the ML matures under it.

This is deliberate de-risking: build the thinnest possible `parse → filter → score → card`
that feels like the product, using only TMDB overview + TF-IDF cosine (no sentence-transformers,
no collaborative, no LLM yet). It validates *UX and product* early without betting 14 days of
plumbing on the idea.

### Tasks
1. Reuse the barest data slice (movies with runtime + overview only).
   - **Bundle a tiny static dataset (~50–100 well-known movies with overview + runtime) into the
     slice** — Phase 0.5 depends only on Phase 0, *not* on Phase 1's pipeline, so it cannot borrow
     Phase 1 data. (This is consistent with its throwaway purpose and keeps it demoable day one.)
2. Minimal `recommend()` — hard filter (time/language) then TF-IDF cosine on `mood_text`
   (single input field) → top 2.
3. Minimal Streamlit page rendering one result card (title, runtime, match %, one-sentence
   template explanation).
4. Run it, demo to a real person, capture what they'd change. That feedback **creates the seed
   for `tonight_gold.json`** (Phase 5 later grows it) and informs the mood bank schema.

### Deliverables
- An ugly-but-working app that feels like the final product's cheapest version.

### Acceptance Criteria
- [ ] Someone without training can go form → 1–2 cards → refine in under a minute.
- [ ] The "one justified pick vs. a list" reaction is observed and noted.
- [ ] We learn what fields matter before betting on the full schema.

---

## Phase 1 — Data Pipeline (MovieLens + TMDB metadata)

**Goal:** A clean, offline movie dataset with ratings, plot, genres, runtime, language,
and content attributes (for filtering).

### Tasks
1. `scripts/download_data.py`:
   - MovieLens 100k/1M (or latest stable) → `data/raw/ml-latest-small/`.
   - **Record the MovieLens [usage license](https://grouplens.org/datasets/movielens/) and TMDB
     attribution in `README.md`** — required if this repo goes public.
   - Fallback: built-in mini sample if download fails.
2. **TMDB metadata enrichment** (`scripts/enrich_tmdb.py`):
   - Map MovieLens IDs → TMDB IDs via `links.csv`.
   - Pull `runtime`, `original_language`, `overview`, `genres`, `vote_average`.
   - Cache to `data/processed/movies_metadata.parquet`. Respect API limits (rate limit + retry).
   - **Offline fallback:** bundled static `data/processed/movies_metadata.csv` so no-key mode works.
3. Feature engineering:
   - `minutes` from runtime; `language` bucket (English / non-English).
   - Genre set → multi-hot columns; `content_flags` (violence, sex, language) from a curated
     keyword heuristic on overview/genres (flag file under `nv/data/content_flags.py`).
   - **Give `content_flags` a third value: `flag / no-flag / unknown`.** A movie with no overview is
     `unknown`, and *must never* be silently treated as safe (see Phase 3 filter semantics).
   - Merge ratings + metadata → `data/processed/movies_clean.parquet`,
     `data/processed/ratings_clean.parquet`.
4. Data quality checks (nulls, dupes, runtime range).
5. Tests: loader round-trip, filter correctness, min rows/movies thresholds.
6. **Flag-coverage assertion:** every `unknown`-flagged movie is counted and reported in
   `verify_data.py` so we know exactly how large the "can't assess" set is.

### Deliverables
- Processed parquet files; working no-key fallback.
- `scripts/verify_data.py` printing dataset summary.

### Acceptance Criteria
- [ ] ≥1000 movies with runtime + overview available without API keys.
- [ ] Every movie has a `minutes` value (invalid → excluded or defaulted deliberately).
- [ ] Data verify script prints clean summary.

---

## Phase 2 — Content Embeddings (Movie Plots → Vectors)

**Goal:** Precomputed vectors so runtime scoring is instant, plus movie-vector lookup.

### Tasks
1. `scripts/embed_movies.py`:
   - Load `sentence-transformers` model (e.g. `all-MiniLM-L6-v2`, ~80MB).
   - Build description text: `overview` + genre names + content tags.
   - Embed all movies → `models_cache/movie_embeddings.npy` + `movies_with_embedding.parquet`.
   - Deterministic seed; store model name + version in a sidecar JSON.
2. Cosine similarity lookup helper in `nv/models/content.py`
   (`content_score(movie, mood_vector)`).
3. Embedding caching: only re-embed changed movies (hash on overview).
4. Tests: embedding shape == n_movies × 384; cosine in [-1, 1]; similar-movie sanity check
   (e.g. "Toy Story" near "Monsters, Inc.").

### Deliverables
- `models_cache/movie_embeddings.npy`, lookup API, sanity tests.

### Acceptance Criteria
- [ ] Embedding build completes < 10 min on this machine.
- [ ] Similar-movie sanity test passes.
- [ ] Loading at app startup is fast (cache file, lazy load).

---

## Phase 3 — Tonight Vector & Hard Filters

**Goal:** Turn the form into a vector and enforce hard constraints before ranking.

### Tasks
1. Input schema (`nv/features/schema.py`):
   - `available_minutes` (int, 0 = no limit)
   - `mood_text` (free text) + `mood_selectors` (multi-select: tired, stressed, laugh, meaningful…)
   - `company` (solo / partner / friends / family / kids)
   - `energy` (1–5)
   - `min_year`, `max_runtime`, `language`, `no_violence`, `no_sex`, `no_strong_language`, `adult_content_ok`, `kid_friendly`
2. **THE MOOD BANK** (`nv/features/mood_bank.py`) — the bridge between UI words and math,
   owned here so it is *not* an afterthought:
   - A canonical table mapping every fixed `mood_selector` (tired, stressed, want to laugh,
     meaningful, scary, cozy…) to (a) a **canonical embedding vector** and (b) **genre/tone
     weights** (e.g. "want to laugh" → Comedy +90, feel-good Drama +40; "meaningful" → Drama,
     Documentary, Indie).
   - **Selection priority beats free text:** if `mood_selectors` is non-empty it anchors the
     vector; free `mood_text` is blended in with a smaller weight. Document this precedence.
   - Each mood bank entry ships with a one-line unit test proving the weights/embedding are
     non-degenerate and distinct from neighbors.
3. `nv/features/tonight.py` → **tonight vector**:
   - `mood_embedding` = weighted combination of mood-bank entries + mood_text embedding
     (mood bank anchor; free text as soft modifier, not the whole signal).
   - Numeric/one-hot: energy, company, selectors → normalized feature array.
   - Concatenate → single vector stored in session state.
4. `nv/filters/constraints.py`:
   - `apply_hard_filters(df, constraints) -> df` (runtime, year, language, content flags, kid-friendly).
   - **Explicit safety semantics:** if a rule is active (`no_violence`) and a movie's flag is
     `unknown`, that movie is **excluded**, not passed — no silent assumptions. Unknown ≠ safe.
   - A movie flagged `no` for a *disabled* rule is unaffected; flags only bite when the user turns
     the rule on.
5. Validation: bad input (runtime > max, empty everything) → friendly Streamlit errors.
6. Tests: each filter rule in isolation + combined ordering (filter before score).

### Deliverables
- `tonight_vector` builder + `apply_hard_filters` with unit tests.

### Acceptance Criteria
- [ ] A movie violating max_runtime is never in candidate set.
- [ ] no_violence removes flagged movies (heuristic caveat documented) **and excludes `unknown`-flagged movies when the rule is active.**
- [ ] Form validation produces friendly errors, not crashes.

---

## Phase 4 — Collaborative Model (MovieLens signals)

**Goal:** A trained model capturing "people who liked X also liked Y" — scored per candidate.

### Tasks
1. `scripts/train_collab.py`:
   - **Path A (recommended, light):** Surprise `SVD` (k=20) trained on MovieLens ratings.
   - Fallback: scikit-learn `TruncatedSVD` on the user–item matrix if Surprise is awkward to install.
2. **THE COLD-START PROBLEM — owned, not a sub-bullet.** A brand-new user has no rating history,
   so what feeds SVD? Concrete default strategy (in order):
   a. **Synthetic pseudo-user:** build a *virtual user row* = mean of all real users' ratings for
      movies matching the tonight vector's genre/mood weights (weighted by the mood-bank weights).
   b. **Score it through SVD via least-squares “fold-in”** (mechanism, not a hand-wave). Surprise SVD
      predicts `μ + b_u + b_i + ⟨p_u, q_i⟩`, so the fold-in must handle the biases, *not* treat ratings
      as raw values. With item factors `V` (k×n: k factors, n items) and the pseudo-user's known
      rating row `r_pseudo` (1×n):
      1. **Center** the known ratings first: `y = r_pseudo − μ − b_i` (item bias only; `b_u` ≈ 0 for a
         new user). This isolates the `⟨p_u, q_i⟩` term we are solving for.
      2. **Solve for the latent factor** `f` (1×k): `f = y · Vᵀ · (V·Vᵀ + λI)⁻¹`.
      3. **Predict each candidate** and re-apply the bias: `pred(movie) = μ + b_i + f · V[:,movie]`,
         then map to 0–1 for `collab_score`.
      Omitting `μ`/`b_i` is not a scale nitpick — item bias varies per movie, so it changes candidate
      *order*, not just magnitude. (Simpler alternative: append the pseudo-user row and refit — slower,
      simpler; **pick one and document it**.)
   c. Map the predicted rating to 0–1 `collab_score`.
   d. **Declared fallback (matches the math):** with `λI` the k×k inverse is technically always
      invertible — but when the pseudo-user has rated **`n < k`** movies the system is
      **underdetermined** (solving k factors from fewer than k observations), so `f` is an
      unstable minimum-norm estimate, not a trustworthy signal. Trigger on `n < k` (e.g. <20 for
      k=20) for that instability, not "impossible inversion". Drop to global **popularity percentile**
      and mark the explanation as "popular pick" (honest labeling).
   - `cold_start_score(movie, mood_vector)` is unit-tested so the *chosen* mechanism (fold-in vs
     refit) and the popularity fallback are explicit and covered, not emergent.
3. Per-candidate `collab_score(movie)`: the cold-start predicted rating (normalized 0–1) or the
   popularity-percentile fallback.
4. Persist model + per-movie scores → `models_cache/collab_*.joblib` + `collab_scores.parquet`.
5. Tests: scores in [0,1], pseudo-user path beats pure popularity on a held-out seed for a
   well-covered genre, reproducibility.

> **Cold-start is the make-or-break of this project.** The chosen pseudo-user mechanism
> (fold-in-vs-refit) is a written decision, not an accident. If it silently collapses to
> popularity, the "collaborative ML" selling point is gone. It must always run, always be
> labeled, and always have a covered fallback.

### Deliverables
- Trained artifact + per-movie collaborative score; training script idempotent.

### Acceptance Criteria
- [ ] Training runs < 15 min on MovieLens small.
- [ ] Scores deterministic given seed.
- [ ] Model loads fast at app start (or lazy-loaded).
- [ ] Cold-start path: pseudo-user score, popularity fallback, and the fallback trigger are all unit-tested and labeled in explanations.

---

## Phase 5 — Hybrid Ranker + Recommendation Endpoint

**Goal:** Combine content + collaborative + context-fit into one final score and return 1–2 picks.

### Tasks
1. `nv/models/hybrid.py`:
   - `hybrid_score = w_c·content + w_cf·collab + w_x·context_fit`
   - `context_fit`: how well movie matches energy/company (e.g. kid-friendly weight for family,
     shorter-runtime bonus when time is tight).
   - Weights from a small supervised model (optional, if training targets exist) or tuned
     constants in config. Start with constants, expose for tuning.
2. `nv/recommend.py`: pipeline `parse → vector → hard filter → score → top N (default 2)`.
   - Tie-break by global popularity; guard against empty candidate set (friendly "loosen constraints" message).
   - **Minimum-quality gate ("nothing is better than a bad answer"):** a `MIN_MATCH_SCORE` in
     config. If even the best < MIN_MATCH_SCORE, return zero picks + a *refine* prompt.
     Tests cover the case where every candidate is below the gate.
3. **Evaluation data collected DURING development, not just at the end.** Maintain a small
   labeled micro-benchmark (`tests/fixtures/tonight_gold.json`): ~15 hand-authored scenarios
   (e.g. "tired, solo, 90 min, no violence → expected cozy/no-brainer pick"). **Seeded in Phase 0.5
   from real demo feedback, then grown each phase**, so `tune_weights.py` and Phase 9 have ground
   truth to tune against.
4. `scripts/tune_weights.py` (**make this required, not optional**): grid search over
   `w_c / w_cf / w_x` against the gold micro-benchmark. If weights stay at defaults, the eval
   report says so explicitly instead of hoping.
5. Unit + integration tests (end-to-end pipeline with a stub dataset).

### Deliverables
- `recommend(constraints, n=2) -> list[Recommendation(movie, score, reasons)]`.

### Acceptance Criteria
- [ ] Top results always respect hard filters.
- [ ] Returns exactly 1–2 results, a refine prompt (best < MIN_MATCH_SCORE), or a graceful empty-state message — never a forced bad pick.
- [ ] Deterministic given same input (seed).
- [ ] `tune_weights.py` runs against `tonight_gold.json` and reports tuned vs. default weights.

---

## Phase 6 — Explanation Generator

**Goal:** Clear, constraint-referencing justification for each pick.

### Tasks
1. `nv/explain/rules.py` (ML fallback — always available):
   - Template explanations referencing actual constraints:
     e.g. *"94 min — fits your 95-min window."* / *"Drama + thoughtful tone matches 'want something meaningful'."* / *"High-energy comedy, good for friends."* / *"No violence per your filter."*
2. `nv/explain/llm.py` (optional):
   - Free-tier LLM (e.g. Groq/OpenRouter free models or local Ollama) generates 2–3 sentences.
   - Strict prompt schema; JSON validation; timeout; silent fallback to rules on any failure.
3. Score display: match % with breakdown (content/collab/context bars).
4. Tests: rules fallback always non-empty; LLM output validated or dropped.

### Deliverables
- `explain(recommendation, constraints) -> str` with guaranteed non-empty fallback.

### Acceptance Criteria
- [ ] Every explanation mentions at least one real constraint value.
- [ ] No API key → still works (rules only).
- [ ] LLM path never crashes the app.

---

## Phase 7 — Streamlit UI (Result Card + Feedback)

**Goal:** The full user-facing flow from form to decision.

### Tasks
1. **Input form** (`app/ui/form.py`):
   - Sidebar: time, mood text, mood selectors, company, energy slider, constraint toggles.
2. **Result card** (`app/ui/card.py`):
   - Poster (TMDB image URL w/ local placeholder fallback), title, year, runtime badge,
     match score, explanation, trailer button (TMDB videos), "Accept" and "Refine" buttons.
3. **Session state** (`app/state.py`):
   - Keep last vector + results; "Refine" re-renders form pre-filled; "Accept" closes the loop.
4. **Feedback loop (light) — session-only, explicitly walled off from Phase 5 tuning:**
   - Accept/reject buttons adjust weights within session (small delta on `w_c`/`w_cf`), re-rank same candidates.
   - These deltas live on the **session copy** of the weights (`session_state`) and are **never**
     written back to the persisted tuned config from `tune_weights.py`. Document this boundary:
     session feedback is ephemeral UX polish; the gold-benchmark tuning (Phase 5) is the source of
     truth for the shipped defaults.
5. Empty/edge states: no candidates, no posters, first-run embedding cache note.
6. Styling: dark theme, focused layout, one/two cards only.

### Deliverables
- Full app runnable with `streamlit run app/streamlit_app.py`.

### Acceptance Criteria
- [ ] End-to-end: form → 1–2 cards → accept/refine works locally.
- [ ] Poster/explanation render; graceful placeholders offline.
- [ ] Feedback changes the rank order on re-roll.

---

## Phase 8 — TMDB & LLM Enhancements (Optional, Behind Keys)

**Goal:** Richer metadata + nicer language when keys exist; zero-dependency otherwise.

### Tasks
1. Live TMDB:
   - Poster/trailer fetch at request time with caching in `models_cache/` or session.
   - On-demand metadata refresh for missing overviews.
2. LLM explanations with key rotation + usage guard (max calls/session).
3. Settings UI for keys (env or session) with status indicator.

### Deliverables
- `.env.example` documented keys; graceful feature-flag when absent.

### Acceptance Criteria
- [ ] App fully works with no keys; keys add posters/trailers/nice explanations only.
- [ ] LLM failures never affect core flow.

---

## Phase 9 — Evaluation, Polish & Packaging

**Goal:** Measure quality, harden UX, ship.

### Tasks
1. Evaluation notebook/script `scripts/evaluate.py`:
   - Offline: content sanity, CF hit-rate, filter violation rate (must be 0%), **minimum-gate
     "zero picks" rate** (should be >0% on hard inputs — proves rejection works).
   - Online: 10-scenario micro-survey against hand-picked "good tonight" picks.
   - **Report weight provenance:** tuned value vs. default constants, so we know if the ranker is
     actually tuned.
   - **Source-of-truth rule for tuning:** `tonight_gold.json` is seeded in Phase 0.5 and **grown from
     Phase 5 onward**; it is the canonical target for weight tuning. The 10-scenario online survey is
     for *product/UX* sanity, not for re-tuning. If the survey contradicts the gold set, refine the
     gold set — never silently re-tune on survey data — so weights stay reproducible.
2. Performance: embedding load, ranking latency (< 1 s after warm cache).
3. README: setup, keys, demos, architecture diagram.
4. Package as a single launch script (`run.ps1` / `Makefile`) with venv setup.
5. Final QA: fresh clone install → run → full flow.

### Deliverables
- Evaluation report, README, one-command run.

### Acceptance Criteria
- [ ] 0 filter violations in eval.
- [ ] Cold start → card under ~1 s after cache warm.
- [ ] Fresh-machine setup documented and reproducible.

---

## Suggested Sequencing & Checkpoints

Phases 5–7 share a single outcome vocabulary: **good pick (score ≥ MIN), refine (score < MIN, show
constraints to loosen), or empty (no candidates clear hard filters).** The UI must render all three
distinctly (Phase 7 acceptance).

| Phase | Depends on | Est. effort | Checkpoint demo |
|-------|-----------|-------------|-----------------|
| 0 Skeleton | — | S | app launches |
| 0.5 Vertical Slice | 0 | S | ugly-but-working product loop |
| 1 Data | 0 | M | dataset summary |
| 2 Embeddings | 1 | M | similar-movie sanity |
| 3 Vector + Filters | 1 | S–M | filter unit tests |
| 4 Collaborative | 1 | M–L (cold-start is real work) | trained model loads |
| 5 Hybrid + Endpoint | 2,3,4 | M | `recommend()` CLI output |
| 6 Explanations | 5 | S–M | explanation text |
| 7 UI | 3,5,6 | L–XL | full flow demo |
| 8 Keys/Enhancements | 7 | S–M | optional features on |
| 9 Eval + Polish | all | M–L | ship-ready |

S < 1 day · M ~1–2 days · L ~3–4 days · XL ~5+ days (single dev, intermediate ML)
Phase 0.5 is the cheap insurance that the product loop is proven before the heavy ML is built.
Plan for ~15–20 days using Windows/PowerShell quirks + first-run model and data downloads. If the
deadline is hard, cut scope (skip Phase 8; keep embeddings cache) — never cut the hard-filter
guarantee.

### Risks & Mitigations
- **Cold-start user for collaborative filtering** *(highest risk)* → owned pseudo-user strategy in
  Phase 4 with an explicitly chosen SVD fold-in mechanism (vs. refit) and an honest popularity
  fallback; never silent. The fold-in-vs-refit choice is a written decision, picked early, unit-tested.
- **MovieLens lacks plots/content flags** → TMDB enrich; heuristic flags documented as best-effort;
  **`unknown` rows are excluded under active safety rules, never assumed safe**.
- **Surprise install issues on Windows** → scikit-learn SVD fallback (Phase 4 Path B).
- **Embedding model size / first-run download** → show progress bar; lazy load; fallback TF-IDF if
  sentence-transformers unavailable.
- **TMDB rate limits / missing images** → caching + local placeholder posters.
- **LLM cost/key** → strict caps, rules fallback always primary path.
- **Weights untuned / ranker "just popularity"** → gold micro-benchmark + required `tune_weights.py`;
  eval must state whether weights were tuned or defaulted.
- **MovieLens/TMDB license & attribution** → README license note in Phase 1.

---

## Definition of Done (project-wide)
- `ruff check` clean, `pytest` green.
- No-key mode fully functional (posters/LLM optional).
- Hard-filter violation rate = 0% in evaluation, **including `unknown`-flagged movies excluded under active safety rules.**
- When no pick clears `MIN_MATCH_SCORE`, the app returns a "loosen constraints" prompt — it never forces a bad answer.
- Cold-start collaborative score is always computed via the pseudo-user + labeled fallback (never silent popularity).
- Weights are either tuned against the gold micro-benchmark or explicitly reported as defaults.
- Session feedback (Phase 7) never overwrites the persisted tuned weights; it is ephemeral session state.
- Fresh clone → one command → working app.
