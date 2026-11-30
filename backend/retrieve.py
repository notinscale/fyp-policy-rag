"""Command-line retrieval over the 2026 Policy Address.

Run from the repository root:

    python -m backend.retrieve "What is the Study in Hong Kong brand?"
    python -m backend.retrieve --check
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.rag.answer import answer_question  # noqa: E402
from backend.rag.chunking import load_policy_chunks  # noqa: E402
from backend.rag.embeddings import resolve_provider  # noqa: E402
from backend.rag.store import retrieve  # noqa: E402


def _print_hits(query: str, hits) -> None:
    provider = resolve_provider()
    print(f"Embedding provider: {provider}")
    print(f"Query: {query}")
    if not hits:
        print("No paragraphs returned.")
        return
    for index, hit in enumerate(hits, start=1):
        chunk = hit.chunk
        support = "supports an answer" if hit.supports_answer else "nearest paragraph, not used as support"
        print()
        print(f"{index}. {chunk.citation} ({support})")
        if chunk.context():
            print(f"   {chunk.context()}")
        print(
            f"   distance={hit.distance:.4f}  cosine={hit.cosine:.3f}  "
            f"keyword_overlap={hit.lexical:.2f}"
        )
        preview = textwrap.shorten(chunk.text.replace("\n", " "), width=420, placeholder="...")
        print(textwrap.fill(preview, width=100, initial_indent="   ", subsequent_indent="   "))


def run_check() -> int:
    """Fail if paragraph numbers or the focus-topic retrieval are wrong."""
    chunks = load_policy_chunks()
    by_number = {chunk.paragraph: chunk for chunk in chunks}
    problems: list[str] = []
    if [chunk.paragraph for chunk in chunks] != list(range(1, 450)):
        problems.append(f"expected paragraphs 1-449, got {len(chunks)} chunks")
    for number in (145, 146):
        if "Study in Hong Kong" not in by_number[number].text:
            problems.append(f"paragraph {number} is missing 'Study in Hong Kong'")
    if "Top Talent Pass Scheme" not in by_number[152].text:
        problems.append("paragraph 152 is missing the Top Talent Pass Scheme")
    if "Chapter III" not in by_number[146].chapter:
        problems.append(
            f"paragraph 146 chapter label is {by_number[146].chapter!r}"
        )

    brand = retrieve(
        "What measures establish the Study in Hong Kong brand?",
        k=4,
        rebuild=True,
    )
    brand_numbers = [hit.chunk.paragraph for hit in brand if hit.supports_answer]
    if not brand_numbers or not set(brand_numbers) <= {145, 146, 147}:
        problems.append(
            "Study in Hong Kong query cited unexpected paragraphs: "
            + ", ".join(str(number) for number in brand_numbers)
        )

    talent = retrieve("Top Talent Pass Scheme for technology start-ups", k=4)
    if not any(hit.chunk.paragraph == 152 and hit.supports_answer for hit in talent):
        problems.append(
            "talent query did not cite paragraph 152: "
            + ", ".join(str(hit.chunk.paragraph) for hit in talent)
        )

    hostels = retrieve("Hostels in the City Scheme", k=4)
    if not any(hit.chunk.paragraph in (148, 149) and hit.supports_answer for hit in hostels):
        problems.append(
            "hostel query did not cite paragraph 148 or 149: "
            + ", ".join(str(hit.chunk.paragraph) for hit in hostels)
        )

    france = retrieve("What is the capital of France?", k=4)
    refusal = answer_question("What is the capital of France?", france)
    if any(hit.supports_answer for hit in france) or not refusal["refused"]:
        problems.append("out-of-corpus question was not refused")

    if problems:
        print("Self-check failed:")
        for problem in problems:
            print(f"- {problem}")
        return 1
    print(
        "Self-check passed: paragraphs 1-449, citations for paragraphs "
        "145-146, 148-149 and 152, and a refusal for an out-of-corpus question."
    )
    print(f"Paragraph 146 label: {by_number[146].context()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Retrieve top paragraphs from the 2026 Policy Address."
    )
    parser.add_argument("query", nargs="?", help="Question or search text")
    parser.add_argument("-k", type=int, default=4, help="Number of paragraphs to return (1-8)")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the FAISS index first")
    parser.add_argument(
        "--answer",
        action="store_true",
        help="Also print a grounded answer, or a refusal when the paragraphs do not support one",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check paragraph coverage and a few retrieval cases, then exit",
    )
    args = parser.parse_args(argv)
    if args.check:
        return run_check()
    if not args.query:
        parser.error("provide a query, or pass --check")
    hits = retrieve(args.query, k=args.k, rebuild=args.rebuild)
    _print_hits(args.query, hits)
    if args.answer:
        result = answer_question(args.query, hits)
        print()
        print(f"Answer mode: {result['answer_mode']}")
        print(result["answer"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
