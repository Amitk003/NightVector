"""Embed movie descriptions into dense vectors.

Usage:
    python scripts/embed_movies.py

Reads the clean movie table (or builds it), builds a text description for
each movie (overview plus genres plus content tags), and embeds the
descriptions with a sentence transformer model. The result is cached in
models_cache/movie_embeddings.npy with a sidecar json that records the model,
the movie ids, and a hash per description.

The build is incremental: a movie is only re-embedded when its description
hash changed, so a small metadata refresh does not re-embed the whole
catalog. When the sentence transformer model cannot be loaded (offline,
no torch), the script falls back to a TF-IDF embedding so the pipeline
still produces usable vectors.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nv.data.loaders import load_clean_movies
from nv.models import content


def main() -> None:
    movies = load_clean_movies()
    if movies.empty:
        print('No movies available. Run scripts/download_data.py first.')
        return

    count, used_model = content.build_and_save_embeddings(movies)
    print(f'Embedded {count} movies with {used_model}.')
    print(f'Cache written to {content.EMBEDDINGS_PATH}')


if __name__ == '__main__':
    main()
