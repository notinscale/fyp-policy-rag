"""Grounded answers. The model may only speak from retrieved paragraphs."""

from __future__ import annotations

from backend.rag.config import env, gemini_client
from backend.rag.store import Hit

REFUSAL = (
    "I do not have a concrete answer in the retrieved Policy Address passages."
)

# Hydrogen's default thinking level is HIGH. Thinking tokens are billed as
# output. MEDIUM is the level Google recommends for document question answering.
GEMINI_ANSWER_MODEL = "gemini-4-hydrogen"
THINKING_LEVEL = "MEDIUM"
MAX_OUTPUT_TOKENS = 8192

_SYSTEM = (
    "You answer questions about the Chief Executive's 2026 Policy Address. "
    "Use only the retrieved passages. Every factual claim must cite an "
    "official paragraph number in the form (paragraph N). "
    "If the passages do not contain a concrete answer, reply with exactly "
    "this sentence and nothing else:\n"
    f"{REFUSAL}\n"
    "Do not use outside knowledge. Do not guess figures, names, or measures."
)


def llm_available() -> bool:
    return bool(env("GEMINI_API_KEY"))


def llm_model_name() -> str:
    model = env("LLM_MODEL", GEMINI_ANSWER_MODEL) or GEMINI_ANSWER_MODEL
    if model != GEMINI_ANSWER_MODEL:
        raise RuntimeError(
            f"LLM_MODEL={model!r} is not supported. "
            "Paid answers use gemini-4-hydrogen."
        )
    return model


def generation_config():
    """Request config for a grounded answer.

    ``thinking_level`` is set explicitly because Hydrogen defaults to HIGH.
    ``thinking_budget`` is omitted: Hydrogen rejects it. Temperature is omitted
    because Hydrogen ignores sampling parameters.
    """
    from google.genai import types

    if THINKING_LEVEL not in {"LOW", "MEDIUM"}:
        raise RuntimeError(
            "Paid answers must set thinking_level to MEDIUM or LOW. "
            f"{THINKING_LEVEL} is not allowed."
        )
    return types.GenerateContentConfig(
        system_instruction=_SYSTEM,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        thinking_config=types.ThinkingConfig(thinking_level=THINKING_LEVEL),
    )


def _passage_block(hits: list[Hit]) -> str:
    blocks = []
    for hit in hits:
        where = hit.chunk.context() or "2026 Policy Address"
        blocks.append(
            f"[paragraph {hit.chunk.paragraph} | {where}]\n{hit.chunk.text}"
        )
    return "\n\n".join(blocks)


def _quote(hit: Hit, limit: int = 900) -> str:
    text = hit.chunk.text.strip()
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0] + "..."
    return f"(paragraph {hit.chunk.paragraph}) {text}"


def _finish_reason(response: object) -> str:
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return ""
    reason = getattr(candidates[0], "finish_reason", None)
    if reason is None:
        return ""
    value = getattr(reason, "value", None)
    return str(value if value is not None else reason).upper()


def _draft(query: str, supporting: list[Hit]) -> str:
    model_name = llm_model_name()
    client = gemini_client(env("GEMINI_API_KEY"))
    response = client.models.generate_content(
        model=model_name,
        contents=(
            f"Question: {query}\n\nRetrieved passages:\n{_passage_block(supporting)}"
        ),
        config=generation_config(),
    )
    reason = _finish_reason(response)
    if "MAX_TOKENS" in reason:
        raise RuntimeError(
            "Gemini stopped because the answer hit the output token cap "
            f"({MAX_OUTPUT_TOKENS}). No partial answer was returned."
        )
    if reason and reason not in {"STOP", "FINISH_REASON_UNSPECIFIED"}:
        raise RuntimeError(f"Gemini stopped with finish_reason={reason}.")
    text = getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("Gemini returned no answer text.")
    return text.strip()


def answer_question(query: str, hits: list[Hit]) -> dict:
    """Return a grounded answer, an extractive quote, or a refusal.

    Without an API key this does not invent a summary. It quotes supporting
    paragraphs or refuses.
    """
    supporting = [hit for hit in hits if hit.supports_answer]
    if not supporting:
        return {
            "answer": REFUSAL,
            "refused": True,
            "answer_mode": "refusal",
            "llm_model": None,
        }

    if not llm_available():
        quotes = "\n\n".join(_quote(hit) for hit in supporting[:3])
        return {
            "answer": (
                "No language model is configured, so this is quoted from the "
                "retrieved Policy Address paragraphs rather than summarised.\n\n"
                f"{quotes}"
            ),
            "refused": False,
            "answer_mode": "extractive",
            "llm_model": None,
        }

    model_name = llm_model_name()
    text = _draft(query, supporting)
    refused = text == REFUSAL or text.startswith(REFUSAL)
    return {
        "answer": REFUSAL if refused else text,
        "refused": refused,
        "answer_mode": "refusal" if refused else "llm",
        "llm_model": model_name,
    }
