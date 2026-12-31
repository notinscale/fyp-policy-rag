"""Turn the 2026 Policy Address PDF into one chunk per official paragraph.

The corpus is the main address, paragraphs 1–449. The annex of indicators is
not indexed: its columns do not extract into reliable indicator numbers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pypdf import PdfReader

from backend.rag.config import PDF_PATH

CHAPTER_RE = re.compile(r"^Chapter (?:IX|VIII|VII|VI|IV|V|III|II|I)\b")
SECTION_RE = re.compile(r"^\([A-Z]\)\s+\S")
PARA_RE = re.compile(r"^(\d{1,3})\.\s+(.*)$")
SENTENCE_END_RE = re.compile(r"[.!?…](?:[\"')\]]+)?$")
PAGE_NUM_RE = re.compile(r"^\d{1,3}$")
BODY_START_RE = re.compile(r"1\.\s+The current.term Government has been in office")
ANNEX_RE = re.compile(r"Annex:\s+Indicators for Specified Tasks")
FOOTNOTE_RE = re.compile(r"([A-Za-z][A-Za-z\")\]]+)(\d{1,2})(?=[\s,.;:!?]|$)")
_KEEP_WORD_DIGITS = {"web3"}
SUBITEM_RE = re.compile(
    r"^\((?:i|ii|iii|iv|v|vi|vii|viii|ix|x)\)",
    re.IGNORECASE,
)
CONTINUATION_WORDS = {
    "a",
    "an",
    "and",
    "as",
    "by",
    "for",
    "from",
    "in",
    "into",
    "its",
    "of",
    "on",
    "or",
    "per",
    "the",
    "to",
    "two",
    "under",
    "via",
    "with",
}


@dataclass(frozen=True)
class PolicyChunk:
    paragraph: int
    text: str
    chapter: str
    section: str
    heading: str

    @property
    def citation(self) -> str:
        return f"2026 Policy Address, paragraph {self.paragraph}"

    def context(self) -> str:
        return " | ".join(part for part in (self.chapter, self.section, self.heading) if part)

    def embed_text(self) -> str:
        context = self.context()
        body = f"Paragraph {self.paragraph}. {self.text}"
        if context:
            return f"{context}\n{body}"
        return body


def _strip_footnotes(line: str) -> str:
    """Drop superscript footnote digits stuck to the end of words (e.g. Kong4)."""

    def _replace(match: re.Match[str]) -> str:
        word = match.group(1)
        full = match.group(0)
        if full.lower() in _KEEP_WORD_DIGITS or re.search(r"[A-Z]{2,}$", word):
            return full
        return word

    return FOOTNOTE_RE.sub(_replace, line)


def _clean_line(line: str) -> str:
    line = line.replace("\u00a0", " ").replace("\u202f", " ")
    line = (
        line.replace("\u2011", "-")
        .replace("\u2010", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    line = line.replace("\u2019", "'").replace("\u2018", "'")
    line = line.replace("\u201c", '"').replace("\u201d", '"')
    line = line.replace("\u00b7", " ")
    line = _strip_footnotes(line)
    return re.sub(r"\s+", " ", line).strip()


def _body_lines(full_text: str) -> list[str]:
    starts = list(BODY_START_RE.finditer(full_text))
    if not starts:
        raise RuntimeError(
            "Could not find paragraph 1 of the Policy Address in the PDF text."
        )
    start = starts[0].start()
    annexes = [match.start() for match in ANNEX_RE.finditer(full_text) if match.start() > start]
    if not annexes:
        raise RuntimeError("Could not find the annex that follows the Policy Address body.")
    window = full_text[max(0, start - 800) : annexes[0]]
    chapter = re.search(r"Chapter I\b", window)
    body = window[chapter.start() :] if chapter else full_text[start : annexes[0]]
    lines: list[str] = []
    for raw in body.splitlines():
        line = _clean_line(raw)
        if not line or PAGE_NUM_RE.fullmatch(line):
            continue
        lines.append(line)
    return lines


def _ends_sentence(line: str) -> bool:
    return SENTENCE_END_RE.search(line) is not None


def _peel_headings(lines: list[str]) -> tuple[list[str], list[str]]:
    """Split a trailing section heading off the paragraph that precedes it.

    Headings follow the paragraph's last sentence and do not end with
    sentence punctuation. Footnote sentences stay with the paragraph.
    """
    last_sentence = None
    for index, line in enumerate(lines):
        if _ends_sentence(line):
            last_sentence = index
    if last_sentence is None:
        return lines, []
    tail = lines[last_sentence + 1 :]
    if not tail or any(SUBITEM_RE.match(line) for line in tail):
        return lines, []
    return lines[: last_sentence + 1], tail


def _last_word(line: str) -> str:
    parts = line.replace('"', " ").replace("'", " ").split()
    if not parts:
        return ""
    return parts[-1].lower().strip(".,:;\"')")


def _continues_structural(block: list[str], line: str) -> bool:
    if line[:1].islower() or line[:1] in "\"'":
        return True
    if block[-1].endswith((",", ":")) or _last_word(block[-1]) in CONTINUATION_WORDS:
        return True
    # Chapter titles wrap across several lines. Section titles usually do not,
    # and the following line is the next subsection heading.
    if CHAPTER_RE.match(block[0]):
        joined = " ".join(block)
        return len(joined) < 110 and len(line.split()) <= 10
    # A long section line followed by a short line is a wrapped title, such as
    # "Legal and Dispute" / "Resolution Services Centre".
    if (
        SECTION_RE.match(block[0])
        and len(block) == 1
        and len(block[0]) >= 58
        and len(line.split()) <= 4
    ):
        return True
    return False


def _heading_blocks(lines: list[str]) -> list[str]:
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        is_marker = CHAPTER_RE.match(line) or SECTION_RE.match(line)
        if is_marker:
            if current:
                blocks.append(current)
            current = [line]
            continue
        if not current:
            current = [line]
            continue
        structural = CHAPTER_RE.match(current[0]) or SECTION_RE.match(current[0])
        if structural and _continues_structural(current, line):
            current.append(line)
        elif structural:
            blocks.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        blocks.append(current)
    return [" ".join(parts) for parts in blocks]


def _join_body(lines: list[str]) -> str:
    match = PARA_RE.match(lines[0])
    parts = [match.group(2) if match else lines[0]]
    for line in lines[1:]:
        if SUBITEM_RE.match(line) or line.startswith("•"):
            parts.append("\n" + line)
        else:
            parts.append(" " + line)
    text = "".join(parts)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def load_policy_chunks(pdf_path=PDF_PATH) -> list[PolicyChunk]:
    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"Missing corpus PDF at {pdf_path}. Expected data/2026-policy-address.pdf."
        )
    reader = PdfReader(str(pdf_path))
    pages = [(page.extract_text() or "") for page in reader.pages]
    lines = _body_lines("\n".join(pages))

    blocks: list[dict] = []
    preface: list[str] = []
    current: dict | None = None
    for line in lines:
        match = PARA_RE.match(line)
        if match:
            if current is not None:
                blocks.append(current)
            current = {"num": int(match.group(1)), "lines": [line], "pre": preface}
            preface = []
        elif current is None:
            preface.append(line)
        else:
            current["lines"].append(line)
    if current is not None:
        blocks.append(current)

    for index, block in enumerate(blocks):
        body, tail = _peel_headings(block["lines"])
        block["lines"] = body
        if tail and index + 1 < len(blocks):
            blocks[index + 1]["pre"] = tail + blocks[index + 1]["pre"]

    chapter = ""
    section = ""
    heading = ""
    chunks: list[PolicyChunk] = []
    for block in blocks:
        if block["pre"]:
            saw_structural = False
            subtitle = ""
            for item in _heading_blocks(block["pre"]):
                if CHAPTER_RE.match(item):
                    chapter = item
                    section = ""
                    heading = ""
                    subtitle = ""
                    saw_structural = True
                elif SECTION_RE.match(item):
                    section = item
                    heading = ""
                    subtitle = ""
                    saw_structural = True
                else:
                    subtitle = item
            if subtitle:
                heading = subtitle
            elif saw_structural:
                heading = ""
        chunks.append(
            PolicyChunk(
                paragraph=block["num"],
                text=_join_body(block["lines"]),
                chapter=chapter,
                section=section,
                heading=heading,
            )
        )

    numbers = [chunk.paragraph for chunk in chunks]
    expected = list(range(1, 450))
    if numbers != expected:
        missing = [number for number in expected if number not in set(numbers)]
        raise RuntimeError(
            "Policy Address chunking did not produce paragraphs 1-449 in order. "
            f"Got {len(chunks)} chunks. Missing: {missing[:12]}"
        )
    return chunks
