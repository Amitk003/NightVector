# Machine learning design

This page explains the machine learning parts of NightVector in simple terms
and why they are shaped the way they are.

## The three scores

Each candidate movie is scored by three independent models. The final score
is a weighted sum of the three.

### 1. Content score

A sentence transformer turns a movie description (overview plus genres plus
content tags) into a vector. The user's mood is turned into a vector the same
way. The content score is the cosine similarity between the user mood vector
and the movie vector. Movies that feel like what the user wants rank higher.

The movie vectors are built in advance by scripts/embed_movies.py and cached
in models_cache/ (movie_embeddings.npy plus a sidecar json). The build is
incremental: only movies whose description changed are re-embedded. When the
sentence transformer model is not available (offline, no torch), the script
falls back to a TF-IDF embedding so the app still works.

### 2. Collaborative score

A matrix factorization model (SVD from scikit-surprise) is trained on MovieLens
ratings. It learns patterns such as "people who liked these movies also liked
those movies". The score says how much a certain movie fits the taste implied
by the user's situation. This is the part that makes the app not useless to
people who never rated anything.

### 3. Context score

A rule based score that captures the moment: how well a movie fits the
company and energy. For example, a family friendly movie gets a boost when
the user picks family, and a short movie gets a boost when the time window is
tight.

## The tonight vector

The tonight vector is the single vector that represents the current moment.
It is built by nv/features/tonight.py from two parts:

- the mood vector: the selected mood selectors are anchored by the mood bank
  (each selector has a canonical phrase embedded into the same space as the
  movie descriptions), and free text is a soft modifier on top. The
  selectors anchor the mood; free text only nudges it. This sub-vector keeps
  the same dimension as the movie embeddings, so it is the part matched
  against movies.
- context features: normalized numeric fields such as energy, plus one-hot
  fields such as company. They sit alongside the mood vector and feed the
  downstream scoring, not the movie matching.

## The mood bank

nv/features/mood_bank.py is a fixed table of the mood selectors (tired,
stressed, want to laugh, meaningful, scary, cozy, and so on). Each selector
has an anchor phrase and genre weights. Picking several moods averages their
anchors. The genre weights are reused later by the context score and the
collaborative cold start.

## Cold start (the hardest part)

A brand new user has no rating history. So the collaborative model cannot
start from a known user. The chosen approach:

1. Build a synthetic pseudo-user. Take the mood selectors and their genre
   weights from the mood bank. Movies in the top weighted genres are rated
   high (5.0), and a contrast set from other genres is rated low (2.0).
   The contrast is essential: a flat average rating carries no preference
   signal, so it would collapse the fold-in to pure popularity.
2. Fold the pseudo-user into the trained SVD latent space. The prediction
   formula is pred = mu + bu + bi + <pu, qi>. The known ratings are centered
   by mu and item bias, then solved with a ridge term:
   f = y V (Vt V + lambda I)^-1, and each candidate is scored as
   mu + bi + f . V[:, movie], mapped to 0-1.
3. When the pseudo-user has fewer rated movies than the number of latent
   factors (n < k), the solve is underdetermined and the factor is not
   trustworthy. Fall back to the global popularity percentile and honestly
   label the pick as "popular".

The pseudo-user path is always computed and always labeled. It is never
silently replaced by popularity.

## Hybrid ranker

The hybrid ranker combines the three scores:

final = w1 x content + w2 x collaborative + w3 x context

The weights are tuned against a small gold benchmark collected from real user
feedback. Session feedback (accept and reject buttons) adjusts a copy of the
weights for the session only, and never overwrites the tuned weights.

## Explanation

Each pick comes with a short, factual explanation that references the user's
real constraints. Examples: "this is 94 minutes and fits your 95 minute
window" or "no violence, matching your rule". A rules based generator always
works and does not need any key. An optional LLM can write a richer
explanation, and the app silently falls back to the rules generator if the
LLM fails.

## Hard filters come first

None of this scoring happens until the hard filters have removed every movie
that breaks a time or content rule. Filtering is separate from ranking and is
done first.

## Safety rule

Content flags have three values: flag, no-flag, unknown. When a safety rule is
active (for example no violence) and a movie has unknown status, the movie is
excluded. It is never assumed to be safe just because it is unknown.