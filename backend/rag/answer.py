"""Grounded answers and persona-aware action checklists.

Supports three modes:
1. HKBU GenAI Public REST v1 API (preferred when ``HKBU_GENAI_API_KEY`` is set;
   defaults to ``gemini-4-hydrogen`` and can be switched to ``gemini-4-neon``
   via ``HKBU_LLM_MODEL``).
2. Direct Google Gemini API (when ``GEMINI_API_KEY`` is set).
3. Offline extractive mode (quotations + rule-based grounded checklist, no API calls).
"""

from __future__ import annotations

import json
import re

from backend.rag.config import env, gemini_client
from backend.rag.hkbu import (
    chat_completion as hkbu_chat_completion,
    hkbu_api_key,
    hkbu_llm_available,
    hkbu_llm_model,
)
from backend.rag.personas import (
    Persona,
    build_extractive_checklist,
    checklist_text_for_verification,
    get_persona,
)
from backend.rag.store import Hit

CITATION_RE = re.compile(r"\bparagraphs?\s+(\d{1,3})\b", flags=re.IGNORECASE)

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

_CHECKLIST_SYSTEM = (
    "You turn retrieved passages from the Chief Executive's 2026 Policy Address "
    "into a practical, grounded action checklist for the user's selected role. "
    "Use ONLY the retrieved passages. Every bullet in applies_to_you, "
    "whats_changing, timeline, and next_steps must cite an official paragraph "
    "number in the form (paragraph N). "
    "If the passages do not contain a concrete answer to the question, return "
    'JSON: {"refused": true, "answer": "'
    + REFUSAL
    + '"}. '
    "Otherwise return a JSON object with keys:\n"
    '- "refused": false\n'
    '- "answer": concise 2-4 sentence direct answer citing (paragraph N)\n'
    '- "applies_to_you": array of 1-3 short strings\n'
    '- "whats_changing": array of 1-3 short strings\n'
    '- "timeline": array of 1-3 short strings (explicitly state if no date is given)\n'
    '- "next_steps": array of 1-3 concrete, grounded actions referencing the relevant bureau/scheme\n'
    '- "not_specified": array of 1-3 important details users still need to check elsewhere (fees, exact deadlines, forms, etc.)\n'
    "Do not invent dates, fees, eligibility thresholds, or outside facts. "
    "Respond with valid JSON only."
)


def resolve_llm_provider() -> str:
    choice = env("LLM_PROVIDER", "auto").lower() or "auto"
    if choice == "auto":
        if hkbu_llm_available():
            return "hkbu"
        if env("GEMINI_API_KEY"):
            return "gemini"
        return "local"
    if choice == "hkbu":
        if not hkbu_api_key():
            raise RuntimeError(
                "LLM_PROVIDER=hkbu but HKBU_GENAI_API_KEY is empty. "
                "Add your key to .env, or set LLM_PROVIDER=local."
            )
        return "hkbu"
    if choice == "gemini":
        if not env("GEMINI_API_KEY"):
            raise RuntimeError(
                "LLM_PROVIDER=gemini but GEMINI_API_KEY is empty. "
                "Add your key to .env, or set LLM_PROVIDER=local."
            )
        return "gemini"
    if choice == "local":
        return "local"
    raise RuntimeError("LLM_PROVIDER must be auto, hkbu, gemini, or local.")


def llm_available() -> bool:
    return resolve_llm_provider() != "local"


def llm_model_name(provider: str | None = None) -> str:
    provider = provider or resolve_llm_provider()
    if provider == "hkbu":
        return hkbu_llm_model()
    if provider == "gemini":
        model = env("LLM_MODEL", GEMINI_ANSWER_MODEL) or GEMINI_ANSWER_MODEL
        if model != GEMINI_ANSWER_MODEL:
            raise RuntimeError(
                f"LLM_MODEL={model!r} is not supported. "
                "Paid answers use gemini-4-hydrogen."
            )
        return model
    return ""


def generation_config(system_instruction: str = _SYSTEM):
    """Request config for a grounded direct Gemini answer.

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
        system_instruction=system_instruction,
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


def _draft_gemini(query: str, supporting: list[Hit], system_prompt: str) -> str:
    model_name = llm_model_name("gemini")
    client = gemini_client(env("GEMINI_API_KEY"))
    response = client.models.generate_content(
        model=model_name,
        contents=(
            f"Question: {query}\n\nRetrieved passages:\n{_passage_block(supporting)}"
        ),
        config=generation_config(system_instruction=system_prompt),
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


def _draft_hkbu(
    query: str,
    supporting: list[Hit],
    system_prompt: str,
    *,
    json_mode: bool = False,
) -> str:
    model_name = llm_model_name("hkbu")
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"Question: {query}\n\nRetrieved passages:\n{_passage_block(supporting)}"
            ),
        },
    ]
    return hkbu_chat_completion(
        messages,
        model=model_name,
        max_tokens=4096,
        response_format={"type": "json_object"} if json_mode else None,
    )


def _clean_json_text(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _as_str_list(value: object, limit: int = 5) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()][:limit]


def _parse_checklist_response(
    raw: str,
    persona: Persona,
) -> tuple[str, bool, dict | None]:
    try:
        data = json.loads(_clean_json_text(raw))
    except json.JSONDecodeError:
        refused = raw == REFUSAL or raw.startswith(REFUSAL)
        return (REFUSAL if refused else raw), refused, None

    if not isinstance(data, dict):
        return raw, False, None

    if bool(data.get("refused")):
        return REFUSAL, True, None

    answer_text = str(data.get("answer") or "").strip()
    if not answer_text:
        return raw, False, None
    if answer_text == REFUSAL or answer_text.startswith(REFUSAL):
        return REFUSAL, True, None

    checklist = {
        "persona": persona.id,
        "persona_label": persona.label,
        "applies_to_you": _as_str_list(data.get("applies_to_you")),
        "whats_changing": _as_str_list(data.get("whats_changing")),
        "timeline": _as_str_list(data.get("timeline")),
        "next_steps": _as_str_list(data.get("next_steps")),
        "not_specified": _as_str_list(data.get("not_specified"))
        or list(persona.default_not_specified),
    }
    return answer_text, False, checklist


def verify_citations(text: str, allowed_paragraphs: set[int]) -> dict:
    """Check that every paragraph citation in an answer is in the supporting set."""
    found = sorted({int(num) for num in CITATION_RE.findall(text or "")})
    invalid = [num for num in found if num not in allowed_paragraphs]
    return {
        "cited_paragraphs": found,
        "invalid_citations": invalid,
        "all_citations_valid": not invalid,
        "has_citations": bool(found),
    }


def answer_question(
    query: str,
    hits: list[Hit],
    persona_id: str | None = None,
) -> dict:
    """Return a grounded answer, optional persona action checklist, or a refusal.

    Without an API key this does not invent a summary. It quotes supporting
    paragraphs (and builds a rule-based grounded checklist when a persona is
    selected) or refuses.
    """
    persona = get_persona(persona_id)
    supporting = [hit for hit in hits if hit.supports_answer]
    if not supporting:
        return {
            "answer": REFUSAL,
            "refused": True,
            "answer_mode": "refusal",
            "llm_provider": None,
            "llm_model": None,
            "action_checklist": None,
            "citation_verification": None,
        }

    allowed = {hit.chunk.paragraph for hit in supporting}
    provider = resolve_llm_provider()

    if provider == "local":
        quotes = "\n\n".join(_quote(hit) for hit in supporting[:3])
        answer_text = (
            "No language model is configured, so this is quoted from the "
            "retrieved Policy Address paragraphs rather than summarised.\n\n"
            f"{quotes}"
        )
        checklist = build_extractive_checklist(supporting, persona) if persona else None
        verifiable = "\n".join((answer_text, checklist_text_for_verification(checklist)))
        return {
            "answer": answer_text,
            "refused": False,
            "answer_mode": "extractive",
            "llm_provider": "local",
            "llm_model": None,
            "action_checklist": checklist,
            "citation_verification": verify_citations(verifiable, allowed),
        }

    model_name = llm_model_name(provider)
    system_prompt = _SYSTEM
    user_query = query
    if persona is not None:
        system_prompt = _CHECKLIST_SYSTEM
        user_query = (
            f"User role: {persona.label} ({persona.description})\n"
            f"Question: {query}"
        )

    if provider == "hkbu":
        raw = _draft_hkbu(
            user_query,
            supporting,
            system_prompt,
            json_mode=persona is not None,
        )
    else:
        raw = _draft_gemini(user_query, supporting, system_prompt)

    checklist: dict | None = None
    if persona is not None:
        text, refused, checklist = _parse_checklist_response(raw, persona)
    else:
        refused = raw == REFUSAL or raw.startswith(REFUSAL)
        text = REFUSAL if refused else raw

    verifiable = "\n".join((text, checklist_text_for_verification(checklist)))
    return {
        "answer": REFUSAL if refused else text,
        "refused": refused,
        "answer_mode": "refusal" if refused else "llm",
        "llm_provider": provider,
        "llm_model": model_name,
        "action_checklist": None if refused else checklist,
        "citation_verification": None if refused else verify_citations(verifiable, allowed),
    }
