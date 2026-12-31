"""Embedding providers.

``gemini-embedding-2`` is used when ``GEMINI_API_KEY`` is set. It is Google's
current Gemini embeddings model. ``gemini-4-hydrogen`` is not an embedding
model and is never called from here.

With no key, a deterministic hashed n-gram embedding runs offline. It matches
shared wording, not paraphrases. It is a fallback so the prototype still
retrieves without an API key, not a substitute semantic model.
"""

from __future__ import annotations

import hashlib
import math
import re
import warnings

from langchain_core.embeddings import Embeddings

from backend.rag.config import env, gemini_client
from backend.rag.hkbu import (
    create_embeddings as hkbu_create_embeddings,
    hkbu_api_key,
    hkbu_embedding_model,
    hkbu_embeddings_available,
)

warnings.filterwarnings(
    "ignore",
    message=r"`langchain-community` is being sunset.*",
    category=DeprecationWarning,
)

LOCAL_DIM = 384
LOCAL_MODEL_NAME = f"hashed-ngram-{LOCAL_DIM}"

# Stable id from the Gemini API embeddings guide. 768 is one of the sizes
# that guide recommends (768, 1536, or 3072). Truncated vectors are normalized
# by the model.
GEMINI_EMBEDDING_MODEL = "gemini-embedding-2"
GEMINI_OUTPUT_DIM = 768
GEMINI_DOCUMENT_TITLE = "2026 Policy Address"

# One Content per passage. A bare list of strings is aggregated into a single
# vector by gemini-embedding-2, which would collapse the index.
_EMBED_BATCH = 32

_OPENAI_PROVIDER_ERROR = (
    "EMBEDDING_PROVIDER=openai is no longer supported. "
    "Set GEMINI_API_KEY and EMBEDDING_PROVIDER=gemini, or use local."
)


def format_gemini_document(text: str) -> str:
    """Prefix a passage for asymmetric retrieval.

    ``gemini-embedding-2`` does not accept ``task_type``. The embeddings guide
    uses ``title: ... | text: ...`` for the document side of question answering.
    """
    return f"title: {GEMINI_DOCUMENT_TITLE} | text: {text}"


def format_gemini_query(text: str) -> str:
    """Prefix a question for asymmetric retrieval.

    The embeddings guide uses ``task: question answering | query: ...`` for
    the query side. The same prefix is not applied to documents.
    """
    return f"task: question answering | query: {text}"


def resolve_provider() -> str:
    choice = env("EMBEDDING_PROVIDER", "auto").lower() or "auto"
    has_gemini = bool(env("GEMINI_API_KEY"))
    has_hkbu_embed = hkbu_embeddings_available()
    if choice == "auto":
        if has_hkbu_embed:
            return "hkbu"
        if has_gemini:
            return "gemini"
        return "local"
    if choice == "hkbu":
        if not hkbu_api_key():
            raise RuntimeError(
                "EMBEDDING_PROVIDER=hkbu but HKBU_GENAI_API_KEY is empty. "
                "Add your key to .env, or set EMBEDDING_PROVIDER=local."
            )
        if not hkbu_embedding_model():
            raise RuntimeError(
                "EMBEDDING_PROVIDER=hkbu requires HKBU_EMBEDDING_MODEL. "
                "Run `python -m backend.rag.hkbu --models` to discover the exact ID."
            )
        return "hkbu"
    if choice == "gemini":
        if not has_gemini:
            raise RuntimeError(
                "EMBEDDING_PROVIDER=gemini but GEMINI_API_KEY is empty. "
                "Put a key in .env, or set EMBEDDING_PROVIDER=local."
            )
        return "gemini"
    if choice == "local":
        return "local"
    if choice == "openai":
        raise RuntimeError(_OPENAI_PROVIDER_ERROR)
    raise RuntimeError("EMBEDDING_PROVIDER must be auto, hkbu, gemini, or local.")


def embedding_model_name(provider: str | None = None) -> str:
    provider = provider or resolve_provider()
    if provider == "hkbu":
        model = hkbu_embedding_model()
        if not model:
            raise RuntimeError("HKBU_EMBEDDING_MODEL is empty.")
        return model
    if provider != "gemini":
        return LOCAL_MODEL_NAME
    configured = env("EMBEDDING_MODEL", GEMINI_EMBEDDING_MODEL) or GEMINI_EMBEDDING_MODEL
    if configured != GEMINI_EMBEDDING_MODEL:
        raise RuntimeError(
            f"EMBEDDING_MODEL={configured!r} is not supported. "
            "Paid embeddings use gemini-embedding-2. "
            "gemini-4-hydrogen is a generative model and cannot embed."
        )
    return GEMINI_EMBEDDING_MODEL


def index_signature(provider: str | None = None) -> dict:
    """Fields that decide whether a saved FAISS index can be reused."""
    provider = provider or resolve_provider()
    signature = {
        "provider": provider,
        "model": embedding_model_name(provider),
    }
    if provider == "gemini":
        signature["dimensions"] = GEMINI_OUTPUT_DIM
    return signature


def build_embeddings(provider: str | None = None) -> Embeddings:
    provider = provider or resolve_provider()
    if provider == "hkbu":
        return HkbuEmbeddings(model=embedding_model_name("hkbu"))
    if provider == "gemini":
        return GeminiEmbeddings(
            model=embedding_model_name("gemini"),
            api_key=env("GEMINI_API_KEY"),
            output_dimensionality=GEMINI_OUTPUT_DIM,
        )
    return HashedNgramEmbeddings()


class HkbuEmbeddings(Embeddings):
    """Embeddings via the HKBU GenAI Public REST v1 ``/embeddings`` endpoint."""

    def __init__(self, model: str) -> None:
        self.model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return hkbu_create_embeddings(texts, model=self.model)

    def embed_query(self, text: str) -> list[float]:
        return hkbu_create_embeddings([text], model=self.model)[0]


class GeminiEmbeddings(Embeddings):
    """``gemini-embedding-2`` through the Gemini Developer API."""

    def __init__(self, model: str, api_key: str, output_dimensionality: int) -> None:
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is empty. Put a key in .env, or set EMBEDDING_PROVIDER=local."
            )
        self.model = model
        self.api_key = api_key
        self.output_dimensionality = output_dimensionality
        self._client = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._embed([format_gemini_document(text) for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([format_gemini_query(text)])[0]

    def _sdk(self):
        if self._client is None:
            self._client = gemini_client(self.api_key)
        return self._client

    def _embed(self, texts: list[str]) -> list[list[float]]:
        from google.genai import types

        client = self._sdk()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), _EMBED_BATCH):
            batch = texts[start : start + _EMBED_BATCH]
            contents = [
                types.Content(parts=[types.Part.from_text(text=text)]) for text in batch
            ]
            result = client.models.embed_content(
                model=self.model,
                contents=contents,
                config=types.EmbedContentConfig(
                    output_dimensionality=self.output_dimensionality
                ),
            )
            embeddings = list(result.embeddings or [])
            if len(embeddings) != len(batch):
                raise RuntimeError(
                    f"{self.model} returned {len(embeddings)} vectors for "
                    f"{len(batch)} passages. Refusing to build an index from that."
                )
            for item in embeddings:
                values = [float(value) for value in (item.values or [])]
                if len(values) != self.output_dimensionality:
                    raise RuntimeError(
                        f"{self.model} returned {len(values)} dimensions, "
                        f"expected {self.output_dimensionality}."
                    )
                vectors.append(values)
        return vectors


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
