"""Grounded answers. The model may only speak from retrieved paragraphs."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from backend.rag.config import env
from backend.rag.store import Hit

REFUSAL = (
    "I do not have a concrete answer in the retrieved Policy Address passages."
)

_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You answer questions about the Chief Executive's 2026 Policy Address. "
                "Use only the retrieved passages. Every factual claim must cite an "
                "official paragraph number in the form (paragraph N). "
                "If the passages do not contain a concrete answer, reply with exactly "
                "this sentence and nothing else:\n"
                f"{REFUSAL}\n"
                "Do not use outside knowledge. Do not guess figures, names, or measures."
            ),
        ),
        (
            "human",
            "Question: {question}\n\nRetrieved passages:\n{passages}",
        ),
    ]
)


def llm_available() -> bool:
    return bool(env("OPENAI_API_KEY"))


def llm_model_name() -> str:
    return env("LLM_MODEL", "gpt-4o-mini") or "gpt-4o-mini"


def _passage_block(hits: list[Hit]) -> str:
    blocks = []
    for hit in hits:
        where = hit.chunk.context() or "2026 Policy Address"
        blocks.append(
            f"[paragraph {hit.chunk.paragraph} | {where}]\n{hit.chunk.text}"
        )
    return "\n\n".join(blocks)


def _message_text(content: object) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", "")))
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()


def _quote(hit: Hit, limit: int = 900) -> str:
    text = hit.chunk.text.strip()
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0] + "..."
    return f"(paragraph {hit.chunk.paragraph}) {text}"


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

    from langchain_openai import ChatOpenAI

    model_name = llm_model_name()
    llm = ChatOpenAI(model=model_name, temperature=0, api_key=env("OPENAI_API_KEY"))
    message = (_PROMPT | llm).invoke(
        {"question": query, "passages": _passage_block(supporting)}
    )
    text = _message_text(message.content)
    refused = text == REFUSAL or text.startswith(REFUSAL)
    return {
        "answer": REFUSAL if refused else text,
        "refused": refused,
        "answer_mode": "refusal" if refused else "llm",
        "llm_model": model_name,
    }
