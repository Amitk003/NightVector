"""Streamlit entry point for NightVector.

Run with: streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os

import streamlit as st

from dotenv import load_dotenv

from nv.config import get_settings

load_dotenv()


def _load_page_config() -> None:
    st.set_page_config(
        page_title="NightVector",
        page_icon="film",
        layout="centered",
        initial_sidebar_state="collapsed",
    )


def main() -> None:
    """Render the app shell."""
    _load_page_config()
    settings = get_settings()

    st.title("NightVector")
    st.caption("Tell us about tonight. Get one clear movie choice.")

    if not settings.tmdb_api_key:
        st.info("Running in offline mode. Add a TMDB key to enable live posters and trailers.")

    st.write("The recommendation form will appear here.")


if __name__ == "__main__":
    main()