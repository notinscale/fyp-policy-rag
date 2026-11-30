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
