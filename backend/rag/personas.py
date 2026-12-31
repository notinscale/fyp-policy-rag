"""Role/persona definitions and grounded action-checklist helpers.

Refocuses the Policy Address prototype from passive summaries to practical,
cited action checklists for students, graduates, founders, and operators.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from backend.rag.store import Hit


@dataclass(frozen=True)
class Persona:
    id: str
    label: str
    short_label: str
    description: str
    focus_paragraphs: tuple[int, ...]
    example_questions: tuple[str, ...]
    default_not_specified: tuple[str, ...]


PERSONAS: dict[str, Persona] = {
    "student": Persona(
        id="student",
        label="Incoming non-local student",
        short_label="Student",
        description=(
            "Study in Hong Kong promotion, recruitment activities, student "
            "hostels, hostel standards, DSS schools, and short-term training visas."
        ),
        focus_paragraphs=(145, 146, 147, 148, 149, 150, 152),
        example_questions=(
            "What measures establish the Study in Hong Kong brand and recruitment activities?",
            "What standards will the Code of Practice for Operating Student Hostels set for non-local students?",
            "What new visa category will allow non-locals to participate in short-term training programmes in Hong Kong?",
        ),
        default_not_specified=(
            "Exact tuition fees, scholarship amounts, or individual university admission deadlines.",
            "Application portals, document checklists, or processing times for student or short-term training visas.",
            "Finalised rent prices or booking dates for individual student hostels.",
        ),
    ),
    "gba_grad": Persona(
        id="gba_grad",
        label="GBA campus graduate",
        short_label="GBA graduate",
        description=(
            "Graduates from Greater Bay Area campuses of Hong Kong universities "
            "using the extended IANG pilot arrangement."
        ),
        focus_paragraphs=(147,),
        example_questions=(
            "Will the pilot for graduates from GBA campuses of Hong Kong universities under the Immigration Arrangements for Non-local Graduates be extended?",
            "How can graduates from GBA campuses stay or work in Hong Kong under the 2026 Policy Address?",
        ),
        default_not_specified=(
            "Exact start and end dates of the two-year pilot extension.",
            "Which specific GBA campuses or degree programmes qualify, and required supporting documents.",
            "Visa fees, permitted length of stay, and Immigration Department processing times.",
        ),
    ),
    "startup_ttps": Persona(
        id="startup_ttps",
        label="Tech start-up founder / TTPS",
        short_label="TTPS / Founder",
        description=(
            "Top Talent Pass Scheme extension-of-stay exemptions for technology "
            "start-ups, AI additions to the Talent List, and invited-person visas."
        ),
        focus_paragraphs=(152,),
        example_questions=(
            "What proof is relaxed for technology start-up proprietors applying for an extension of stay under the Top Talent Pass Scheme?",
            "How many professions does the Talent List cover, and will categories relating to AI application be added?",
            "How will the Immigration Facilitation Scheme for Invited Persons expand beyond the Member States of the ASEAN?",
        ),
        default_not_specified=(
            "Which specific public sector organisations are designated to support qualifying start-ups.",
            "Exact salary thresholds, capital requirements, or alternative documentation still required for TTPS extensions.",
            "Launch date for the expanded Talent List AI categories or short-term training visa.",
        ),
    ),
    "operator": Persona(
        id="operator",
        label="School / hostel operator",
        short_label="School / Hostel",
        description=(
            "Hostels in the City Scheme conversions, student hostel land sales, "
            "the hostel Code of Practice, DSS Expansion, and international school sites."
        ),
        focus_paragraphs=(148, 149, 150, 151),
        example_questions=(
            "How many bed spaces has the Hostels in the City Scheme secured, and when will the first student hostel site be put up for sale?",
            "What standards will the Code of Practice for Operating Student Hostels set for non-local students?",
            "How many Direct Subsidy Scheme schools have been allowed to admit non-local students, and when does their intake of new overseas students begin?",
            "Where does the Government plan to allocate sites for the development of international schools?",
        ),
        default_not_specified=(
            "Exact application fees, land sale reserve prices, or detailed planning/licensing steps.",
            "Specific compliance deadlines or inspection penalties under the Code of Practice for Operating Student Hostels.",
            "Full eligibility criteria for additional DSS schools joining future rounds.",
        ),
    ),
}

_TIME_RE = re.compile(
    r"\b(?:20\d{2}(?:/\d{2})?|july\s+\d{4}|september(?:\s+this\s+year)?|"
    r"this\s+financial\s+year|this\s+year|next\s+year|two\s+years?|"
    r"short-term|progressively|extend(?:ed|ing)?\s+for\s+two\s+years?)\b",
    re.IGNORECASE,
)

_CHANGE_RE = re.compile(
    r"\b(?:extend|exempt|relax|expand|introduce|launch|allocate|allow|"
    r"add(?:ing)?|put\s+.*up\s+for\s+sale|formulat|organis|establish|"
    r"plan(?:s)?\s+to|will|aim\s+to)\b",
    re.IGNORECASE,
)


def get_persona(persona_id: str | None) -> Persona | None:
    if not persona_id:
        return None
    return PERSONAS.get(persona_id.strip().lower())


def list_personas() -> list[dict]:
    return [
        {
            "id": p.id,
            "label": p.label,
            "short_label": p.short_label,
            "description": p.description,
            "focus_paragraphs": list(p.focus_paragraphs),
            "example_questions": list(p.example_questions),
        }
        for p in PERSONAS.values()
    ]


def _sentences(text: str) -> list[str]:
    clean = re.sub(r"\s+", " ", text.replace("\n", " ")).strip()
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"(])", clean)
    return [part.strip() for part in parts if len(part.strip()) >= 20]


def _cite_sentence(sentence: str, paragraph: int, limit: int = 240) -> str:
    body = sentence.strip()
    if len(body) > limit:
        body = body[:limit].rsplit(" ", 1)[0] + "..."
    return f"{body} (paragraph {paragraph})"


def _next_step_hint(persona: Persona | None, text: str, paragraph: int) -> str:
    lower = text.lower()
    if "immigration arrangements for non-local graduates" in lower or "iang" in lower:
        return (
            f"Check official Immigration Department / university GBA campus updates "
            f"for the extended pilot details (paragraph {paragraph})."
        )
    if "top talent pass scheme" in lower or "ttps" in lower:
        return (
            f"Confirm whether your start-up is supported by a designated public sector "
            f"organisation before preparing a TTPS extension (paragraph {paragraph})."
        )
    if "talent list" in lower:
        return (
            f"Monitor Talent List updates for newly added AI application categories "
            f"alongside the existing 60 professions (paragraph {paragraph})."
        )
    if "hostels in the city" in lower:
        return (
            f"Watch DEVB/EDB announcements on the first student hostel site sale and "
            f"private commercial-building conversion terms (paragraph {paragraph})."
        )
    if "code of practice for operating student hostels" in lower:
        return (
            f"Review accommodation, hygiene, safety, and warden standards once EDB "
            f"and the DSS Schools Council publish the Code (paragraph {paragraph})."
        )
    if "dss schools" in lower or "direct subsidy scheme" in lower:
        return (
            f"Check which of the 48 participating DSS schools are admitting overseas "
            f"students from September this year (paragraph {paragraph})."
        )
    if "international schools" in lower:
        return (
            f"Track next year's Northern Metropolis and other-area site allocations "
            f"for international school development (paragraph {paragraph})."
        )
    if "short-term training" in lower:
        return (
            f"Watch for Immigration Department implementation details on the new "
            f"short-term training visa category (paragraph {paragraph})."
        )
    if "invited persons" in lower:
        return (
            f"Check with the relevant Hong Kong Government bureau or department for "
            f"invitation eligibility under the expanded scheme (paragraph {paragraph})."
        )
    if persona is not None:
        return (
            f"Use paragraph {paragraph} as your official policy reference when checking "
            f"implementation details with the relevant bureau or institution."
        )
    return (
        f"Verify implementation details, dates, and application procedures using "
        f"paragraph {paragraph} as your official reference."
    )


def build_extractive_checklist(
    hits: list[Hit],
    persona: Persona | None,
) -> dict:
    """Build a strictly grounded, zero-API-call action checklist from hits."""
    applies: list[str] = []
    changing: list[str] = []
    timeline: list[str] = []
    next_steps: list[str] = []
    seen_steps: set[str] = set()

    for hit in hits[:3]:
        p = hit.chunk.paragraph
        sents = _sentences(hit.chunk.text)
        if not sents:
            continue
        applies.append(_cite_sentence(sents[0], p))
        for sent in sents:
            if _CHANGE_RE.search(sent) and len(changing) < 4:
                item = _cite_sentence(sent, p)
                if item not in changing:
                    changing.append(item)
            if _TIME_RE.search(sent) and len(timeline) < 4:
                item = _cite_sentence(sent, p)
                if item not in timeline:
                    timeline.append(item)
        step = _next_step_hint(persona, hit.chunk.text, p)
        if step not in seen_steps:
            seen_steps.add(step)
            next_steps.append(step)

    if not timeline:
        timeline.append(
            "No specific date or deadline is stated in the retrieved paragraphs."
        )
    if not changing and applies:
        changing.append(applies[0])

    not_specified = (
        list(persona.default_not_specified)
        if persona is not None
        else [
            "Detailed application forms, eligibility criteria, fees, and exact deadlines "
            "are not stated in the Policy Address paragraphs."
        ]
    )

    return {
        "persona": persona.id if persona else None,
        "persona_label": persona.label if persona else "General policy guidance",
        "applies_to_you": applies[:4],
        "whats_changing": changing[:4],
        "timeline": timeline[:4],
        "next_steps": next_steps[:4],
        "not_specified": not_specified[:4],
    }


def checklist_text_for_verification(checklist: dict | None) -> str:
    if not checklist:
        return ""
    parts: list[str] = []
    for key in ("applies_to_you", "whats_changing", "timeline", "next_steps"):
        values = checklist.get(key) or []
        if isinstance(values, list):
            parts.extend(str(v) for v in values)
    return "\n".join(parts)
