"""Lightweight client for the HKBU GenAI Public REST v1 API.

Uses only the Python standard library so no extra packages are required.
Run from the repository root after setting HKBU_GENAI_API_KEY in .env to
discover exact deployment IDs:

    python -m backend.rag.hkbu --models
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.rag.config import env

DEFAULT_HKBU_BASE_URL = "https://genai.hkbu.edu.hk/api/v1"
DEFAULT_HKBU_LLM_MODEL = "gemini-4-hydrogen"
# Keep every POST /embeddings payload well under the 32 KB gateway body limit.
_EMBED_BATCH = 12
_EMBED_MAX_BYTES = 16_000
_TIMEOUT_SECONDS = 90


def hkbu_api_key() -> str:
    return env("HKBU_GENAI_API_KEY")


def hkbu_base_url() -> str:
    return (env("HKBU_BASE_URL", DEFAULT_HKBU_BASE_URL) or DEFAULT_HKBU_BASE_URL).rstrip("/")


def hkbu_llm_model() -> str:
    return env("HKBU_LLM_MODEL", DEFAULT_HKBU_LLM_MODEL) or DEFAULT_HKBU_LLM_MODEL


def hkbu_embedding_model() -> str:
    return env("HKBU_EMBEDDING_MODEL")


def hkbu_llm_available() -> bool:
    return bool(hkbu_api_key())


def hkbu_embeddings_available() -> bool:
    return bool(hkbu_api_key() and hkbu_embedding_model())


def _request_json(
    method: str,
    path: str,
    payload: dict | None = None,
    *,
    authenticated: bool = True,
    timeout: int = _TIMEOUT_SECONDS,
) -> dict:
    url = f"{hkbu_base_url()}{path}"
    headers = {"Accept": "application/json"}
    data: bytes | None = None
    if authenticated:
        key = hkbu_api_key()
        if not key:
            raise RuntimeError(
                "HKBU_GENAI_API_KEY is empty. Add your key to .env to use the HKBU REST API."
            )
        headers["Authorization"] = f"Bearer {key}"
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace").strip()
        if "<html" in body.lower():
            detail = ": HTML error page returned (possibly gateway/WAF limit or block)."
        elif body:
            detail = f": {body[:300]}"
        else:
            detail = ""
        raise RuntimeError(
            f"HKBU API {method} {path} failed with HTTP {exc.code}{detail}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Could not reach HKBU API at {hkbu_base_url()}: {exc.reason}"
        ) from exc

    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"HKBU API {method} {path} returned invalid JSON: {raw[:200]}"
        ) from exc


def health_check() -> dict:
    return _request_json("GET", "/health", authenticated=False, timeout=15)


def list_models() -> list[dict]:
    data = _request_json("GET", "/models", authenticated=True, timeout=30)
    models = data.get("data")
    if isinstance(models, list):
        return models
    return []


def chat_completion(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    max_tokens: int = 2048,
    response_format: dict | None = None,
) -> str:
    chosen_model = model or hkbu_llm_model()
    payload: dict = {
        "model": chosen_model,
        "messages": messages,
        "stream": False,
        "max_tokens": max_tokens,
    }
    if response_format is not None:
        payload["response_format"] = response_format
    data = _request_json("POST", "/chat/completions", payload)
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"HKBU API returned no choices for model {chosen_model!r}.")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError(
            f"HKBU API returned empty content for model {chosen_model!r}."
        )
    return content.strip()


def _embed_batches(
    texts: list[str],
    model: str,
    max_items: int = _EMBED_BATCH,
    max_bytes: int = _EMBED_MAX_BYTES,
) -> list[list[str]]:
    """Split texts into batches bounded by both item count and JSON byte size."""
    batches: list[list[str]] = []
    current: list[str] = []
    for text in texts:
        candidate = current + [text]
        payload_bytes = len(
            json.dumps({"model": model, "input": candidate}).encode("utf-8")
        )
        if current and (len(candidate) > max_items or payload_bytes > max_bytes):
            batches.append(current)
            current = [text]
        else:
            current = candidate
    if current:
        batches.append(current)
    return batches


def create_embeddings(
    texts: list[str],
    *,
    model: str | None = None,
) -> list[list[float]]:
    if not texts:
        return []
    chosen_model = model or hkbu_embedding_model()
    if not chosen_model:
        raise RuntimeError(
            "HKBU_EMBEDDING_MODEL is empty. Run `python -m backend.rag.hkbu --models` "
            "to find an embedding model ID and set HKBU_EMBEDDING_MODEL in .env."
        )
    vectors: list[list[float]] = []
    for batch in _embed_batches(texts, chosen_model):
        data = _request_json(
            "POST",
            "/embeddings",
            {"model": chosen_model, "input": batch},
        )
        items = data.get("data") or []
        if len(items) != len(batch):
            raise RuntimeError(
                f"HKBU embeddings ({chosen_model}) returned {len(items)} vectors "
                f"for {len(batch)} inputs."
            )
        items_sorted = sorted(items, key=lambda item: item.get("index", 0))
        for item in items_sorted:
            embedding = item.get("embedding")
            if not isinstance(embedding, list) or not embedding:
                raise RuntimeError(
                    f"HKBU embeddings ({chosen_model}) returned an empty vector."
                )
            vectors.append([float(value) for value in embedding])
    return vectors


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Inspect the HKBU GenAI Public REST v1 API."
    )
    parser.add_argument(
        "--health",
        action="store_true",
        help="Call unauthenticated GET /api/v1/health",
    )
    parser.add_argument(
        "--models",
        action="store_true",
        help="List exact deployment IDs from GET /api/v1/models (requires HKBU_GENAI_API_KEY)",
    )
    args = parser.parse_args(argv)
    if args.health:
        print(json.dumps(health_check(), indent=2))
        return 0
    if args.models or not args.health:
        models = list_models()
        if not models:
            print("No models returned.")
            return 0
        print(f"Found {len(models)} models at {hkbu_base_url()}:")
        for item in models:
            model_id = item.get("id") or item
            owned = item.get("owned_by") or ""
            suffix = f"  ({owned})" if owned else ""
            print(f"- {model_id}{suffix}")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
