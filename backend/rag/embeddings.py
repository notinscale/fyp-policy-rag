"""Embedding providers.

OpenAI `text-embedding-3-small` is used when a key is configured.
Otherwise a deterministic hashed n-gram embedding runs offline. It matches
shared wording, not paraphrases. It is a fallback so the prototype still
retrieves without an API key, not a substitute semantic model.
"""

from __future__ import annotations

import hashlib
import math
import re
import warnings

from langchain_core.embeddings import Embeddings

from backend.rag.config import env

warnings.filterwarnings(
    "ignore",
    message=r"`langchain-community` is being sunset.*",
    category=DeprecationWarning,
)

LOCAL_DIM = 384
LOCAL_MODEL_NAME = f"hashed-ngram-{LOCAL_DIM}"


def resolve_provider() -> str:
    choice = env("EMBEDDING_PROVIDER", "auto").lower() or "auto"
    has_key = bool(env("OPENAI_API_KEY"))
    if choice == "auto":
        return "openai" if has_key else "local"
    if choice == "openai":
        if not has_key:
            raise RuntimeError(
                "EMBEDDING_PROVIDER=openai but OPENAI_API_KEY is empty. "
                "Put a key in .env, or set EMBEDDING_PROVIDER=local."
            )
        return "openai"
    if choice == "local":
        return "local"
    raise RuntimeError("EMBEDDING_PROVIDER must be auto, openai, or local.")


def embedding_model_name(provider: str | None = None) -> str:
    provider = provider or resolve_provider()
    if provider == "openai":
        return env("EMBEDDING_MODEL", "text-embedding-3-small") or "text-embedding-3-small"
    return LOCAL_MODEL_NAME


def build_embeddings(provider: str | None = None) -> Embeddings:
    provider = provider or resolve_provider()
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=embedding_model_name("openai"),
            api_key=env("OPENAI_API_KEY"),
        )
    return HashedNgramEmbeddings()


class HashedNgramEmbeddings(Embeddings):
    """Feature-hashing bag of word and neighbour tokens. No network, no key."""

    def __init__(self, dim: int = LOCAL_DIM) -> None:
        self.dim = dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            return vector
        for token in tokens:
            _accumulate(vector, token)
        for left, right in zip(tokens, tokens[1:]):
            _accumulate(vector, f"{left}_{right}")
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


def _accumulate(vector: list[float], feature: str) -> None:
    digest = hashlib.sha256(feature.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "little") % len(vector)
    sign = 1.0 if digest[4] % 2 == 0 else -1.0
    vector[bucket] += sign
