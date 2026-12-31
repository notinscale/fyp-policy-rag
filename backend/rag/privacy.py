"""Local regex-based PII redaction before queries reach external LLM APIs."""

from __future__ import annotations

import re

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_HKID_RE = re.compile(r"\b[A-Z]{1,2}\d{6}\s*\([0-9A]\)|\b[A-Z]{1,2}\d{6}[0-9A]\b")
# Labelled student ID (e.g. "student id 23236981", "SID: 23236981")
_STUDENT_ID_RE = re.compile(
    r"(\b(?:student\s*(?:id|no\.?|number)|sid)\s*[:#-]?\s*)(\d{8})\b",
    flags=re.IGNORECASE,
)
# Hong Kong 8-digit phone numbers (optional +852/852 prefix) starting with 2-9
# (avoids matching 4-digit years like 2026 or figures like 10 800).
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?852[\s-]?)?[2-9]\d{3}[\s-]?\d{4}(?!\d)"
)


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Strip common PII patterns from a user query.

    Returns ``(redacted_text, redaction_types)`` where ``redaction_types`` lists
    the unique categories removed (e.g. ``["email", "hkid"]``).
    """
    if not text:
        return text, []

    found: list[str] = []
    out = text

    if _EMAIL_RE.search(out):
        out = _EMAIL_RE.sub("[EMAIL]", out)
        found.append("email")

    if _HKID_RE.search(out):
        out = _HKID_RE.sub("[HKID]", out)
        found.append("hkid")

    if _STUDENT_ID_RE.search(out):
        out = _STUDENT_ID_RE.sub(r"\1[STUDENT_ID]", out)
        found.append("student_id")

    if _PHONE_RE.search(out):
        out = _PHONE_RE.sub("[PHONE]", out)
        found.append("phone")

    return out, found
