"""Paths and environment for the prototype. Loads .env from the repo root."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
PDF_PATH = DATA_DIR / "2026-policy-address.pdf"
INDEX_DIR = DATA_DIR / "index"

load_dotenv(ROOT / ".env")


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def gemini_client(api_key: str):
    """Client for the Gemini Developer API.

    ``enterprise=False`` keeps a ``GEMINI_API_KEY`` on the public Gemini API
    even if a Vertex or enterprise variable is set in the environment.
    """
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is empty. Put a key in .env, or leave the paid path off."
        )
    from google import genai

    return genai.Client(api_key=api_key, enterprise=False)
