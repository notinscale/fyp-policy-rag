"""Score the Study in Hong Kong gold set against retrieval.

By default this runs on the offline hashed n-gram embeddings and blanks
OPENAI_API_KEY and GEMINI_API_KEY inside this process so nothing calls a paid
model. It does not edit .env.

Pass ``--provider gemini`` to benchmark ``gemini-embedding-2`` retrieval using
your local ``GEMINI_API_KEY`` (answer drafting stays offline so no LLM tokens
are billed).

From the repository root:

    python -m backend.evaluate
    python -m backend.evaluate --provider gemini

Hit rate and recall use the paragraphs returned at k (default 4, the same
default as POST /query). A hit is at least one expected paragraph anywhere
in those results. Recall for a question is the share of its expected
paragraphs that appear there. Mean recall is the unweighted average of
those shares.

Citation recall uses only paragraphs marked supports_answer, which are the
ones the prototype will quote. Refusal for an out-of-corpus question uses
that same decision.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.rag.answer import answer_question, llm_available  # noqa: E402
from backend.rag.chunking import PolicyChunk, load_policy_chunks  # noqa: E402
from backend.rag.config import ROOT as REPO_ROOT  # noqa: E402
from backend.rag.embeddings import embedding_model_name, resolve_provider  # noqa: E402
from backend.rag.store import retrieve  # noqa: E402


def _configure_provider(provider_choice: str) -> None:
    """Select the embedding provider for this process without editing .env."""
    os.environ["OPENAI_API_KEY"] = ""
    os.environ["LLM_PROVIDER"] = "local"
    if provider_choice == "local":
        os.environ["EMBEDDING_PROVIDER"] = "local"
        os.environ["GEMINI_API_KEY"] = ""
        os.environ["HKBU_GENAI_API_KEY"] = ""
    elif provider_choice == "gemini":
        os.environ["EMBEDDING_PROVIDER"] = "gemini"
        if not os.getenv("GEMINI_API_KEY", "").strip():
            raise SystemExit(
                "EMBEDDING_PROVIDER=gemini requires GEMINI_API_KEY in .env."
            )
    elif provider_choice == "hkbu":
        os.environ["EMBEDDING_PROVIDER"] = "hkbu"
        if not os.getenv("HKBU_GENAI_API_KEY", "").strip():
            raise SystemExit(
                "EMBEDDING_PROVIDER=hkbu requires HKBU_GENAI_API_KEY in .env."
            )
        if not os.getenv("HKBU_EMBEDDING_MODEL", "").strip():
            raise SystemExit(
                "EMBEDDING_PROVIDER=hkbu requires HKBU_EMBEDDING_MODEL in .env."
            )
    else:
        raise SystemExit(f"Unsupported provider: {provider_choice}")

DEFAULT_GOLD = REPO_ROOT / "eval" / "study_in_hong_kong.json"
OFFICIAL_FOCUS = range(145, 153)
MIN_EVIDENCE_CHARS = 20


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).casefold()


def _haystack(chunk: PolicyChunk) -> str:
    return "\n".join((chunk.chapter, chunk.section, chunk.heading, chunk.text))


def _contains(haystack: str, quote: str) -> bool:
    return _normalise(quote) in _normalise(haystack)


def _load_gold(path: Path) -> dict:
    try:
        gold = json.loads(path.read_text())
    except FileNotFoundError:
        raise SystemExit(f"Gold set not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Gold set is not valid JSON: {path}: {exc}") from exc
    if not isinstance(gold, dict) or not isinstance(gold.get("items"), list):
        raise SystemExit("Gold set must be an object with an items list.")
    return gold


def _check_labels(gold: dict, chunks: list[PolicyChunk]) -> list[str]:
    """Return label errors. Expected paragraphs have to contain their quotes."""
    problems: list[str] = []
    by_number = {chunk.paragraph: chunk for chunk in chunks}
    haystacks = {chunk.paragraph: _haystack(chunk) for chunk in chunks}
    seen_ids: set[str] = set()

    for item in gold["items"]:
        item_id = str(item.get("id") or "")
        prefix = item_id or "<missing id>"
        if not item_id:
            problems.append("an item is missing id")
            continue
        if item_id in seen_ids:
            problems.append(f"{prefix}: duplicate id")
        seen_ids.add(item_id)

        kind = item.get("kind")
        question = str(item.get("question") or "").strip()
        expected = item.get("expected_paragraphs")
        if kind not in {"in_corpus", "out_of_corpus"}:
            problems.append(f"{prefix}: kind must be in_corpus or out_of_corpus")
            continue
        if not question:
            problems.append(f"{prefix}: question is empty")
        if not isinstance(expected, list):
            problems.append(f"{prefix}: expected_paragraphs must be a list")
            continue

        if kind == "out_of_corpus":
            if expected:
                problems.append(f"{prefix}: an out-of-corpus item cannot expect paragraphs")
            quotes = item.get("absent_quotes")
            if not isinstance(quotes, list) or not quotes:
                problems.append(f"{prefix}: an out-of-corpus item needs absent_quotes")
                continue
            for quote in quotes:
                if not isinstance(quote, str) or not quote.strip():
                    problems.append(f"{prefix}: absent quote is empty")
                    continue
                found = [
                    number
                    for number, haystack in haystacks.items()
                    if _contains(haystack, quote)
                ]
                if found:
                    problems.append(
                        f"{prefix}: absent quote {quote!r} is in paragraph(s) "
                        + ", ".join(str(number) for number in found)
                    )
            continue

        wording = item.get("wording")
        if wording not in {"official", "paraphrase"}:
            problems.append(f"{prefix}: wording must be official or paraphrase")
        if not expected:
            problems.append(f"{prefix}: an in-corpus item needs expected paragraphs")
            continue
        if wording == "official":
            outside = [number for number in expected if number not in OFFICIAL_FOCUS]
            if outside:
                problems.append(
                    f"{prefix}: official items stay on paragraphs 145-152, got {outside}"
                )

        evidence = item.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            problems.append(f"{prefix}: an in-corpus item needs evidence quotes")
            continue
        covered: list[int] = []
        for entry in evidence:
            if not isinstance(entry, dict):
                problems.append(f"{prefix}: evidence entry is not an object")
                continue
            number = entry.get("paragraph")
            quote = entry.get("quote")
            if not isinstance(number, int) or number not in by_number:
                problems.append(f"{prefix}: evidence paragraph {number!r} is not in the corpus")
                continue
            if not isinstance(quote, str) or len(quote.strip()) < MIN_EVIDENCE_CHARS:
                problems.append(
                    f"{prefix}: evidence quote for paragraph {number} is shorter than "
                    f"{MIN_EVIDENCE_CHARS} characters"
                )
                continue
            if not _contains(haystacks[number], quote):
                problems.append(
                    f"{prefix}: paragraph {number} does not contain {quote!r}"
                )
                continue
            extras = [
                other
                for other, haystack in haystacks.items()
                if other != number and _contains(haystack, quote)
            ]
            unexpected = [other for other in extras if other not in expected]
            if unexpected:
                problems.append(
                    f"{prefix}: quote {quote!r} also appears in paragraph(s) "
                    + ", ".join(str(other) for other in unexpected)
                    + ", which are not expected"
                )
            if number not in covered:
                covered.append(number)

        if len(expected) != len(set(expected)):
            problems.append(f"{prefix}: expected paragraphs are duplicated")
        elif set(covered) != set(expected):
            problems.append(
                f"{prefix}: evidence covers {sorted(covered)} but expected "
                f"{sorted(expected)}"
            )
    return problems


def _numbers(values: list[int]) -> str:
    if not values:
        return "none"
    return ", ".join(str(value) for value in values)


def _ratio(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "n/a"
    return f"{numerator}/{denominator} ({numerator / denominator:.3f})"


def _score(gold: dict, k: int, rebuild: bool, expected_provider: str) -> dict:
    provider = resolve_provider()
    if provider != expected_provider:
        raise SystemExit(
            f"Expected provider {expected_provider!r}, resolved {provider!r}."
        )
    if expected_provider == "local" and llm_available():
        raise SystemExit(
            "Refusing to score: local runs must keep answer generation offline."
        )

    # Keep LLM answer drafting disabled even when benchmarking API embeddings.
    os.environ["LLM_PROVIDER"] = "local"
    rows: list[dict] = []
    for index, item in enumerate(gold["items"]):
        hits = retrieve(item["question"], k=k, rebuild=rebuild and index == 0)
        result = answer_question(item["question"], hits)
        if result["answer_mode"] == "llm" or result["llm_model"]:
            raise SystemExit("Refusing to score: a language model was invoked.")
        retrieved = [hit.chunk.paragraph for hit in hits]
        cited = [hit.chunk.paragraph for hit in hits if hit.supports_answer]
        expected = list(item["expected_paragraphs"])
        found = [number for number in expected if number in retrieved]
        cited_found = [number for number in expected if number in cited]
        outside = [number for number in cited if number not in expected]
        refused = bool(result["refused"])
        if refused != (not cited) or (refused and result["answer_mode"] != "refusal"):
            raise SystemExit(
                f"{item['id']}: refusal does not match the cited paragraphs."
            )
        rows.append(
            {
                "id": item["id"],
                "kind": item["kind"],
                "wording": item.get("wording"),
                "question": item["question"],
                "expected": expected,
                "retrieved": retrieved,
                "cited": cited,
                "found": found,
                "cited_found": cited_found,
                "outside": outside,
                "refused": refused,
                "answer_mode": result["answer_mode"],
            }
        )
    return {
        "title": gold.get("title") or "Policy Address evaluation",
        "provider": provider,
        "model": embedding_model_name(provider),
        "k": k,
        "rows": rows,
    }


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _print_report(report: dict) -> None:
    rows = report["rows"]
    in_corpus = [row for row in rows if row["kind"] == "in_corpus"]
    out_of_corpus = [row for row in rows if row["kind"] == "out_of_corpus"]

    print(report["title"])
    mode_note = (
        "No API calls."
        if report["provider"] == "local"
        else "Embeddings via API; answer drafting kept offline."
    )
    print(
        f"Embedding provider: {report['provider']} ({report['model']}). "
        f"{mode_note}"
    )
    print(f"k = {report['k']} (same default as POST /query)")
    print()

    for row in rows:
        if row["kind"] == "in_corpus":
            if not row["found"]:
                status = "miss"
            elif row["cited_found"] and row["outside"]:
                status = "hit, extra citation"
            elif row["cited"] and not row["cited_found"]:
                status = "hit, wrong citation"
            elif not row["cited_found"]:
                status = "hit, not cited"
            else:
                status = "hit"
            label = f"[{status}] {row['id']} ({row['wording']})"
        else:
            status = "refused" if row["refused"] else "NOT REFUSED"
            label = f"[{status}] {row['id']}"
        print(label)
        print(f"  {row['question']}")
        if row["kind"] == "in_corpus":
            print(
                f"  recall {len(row['found'])}/{len(row['expected'])}"
                f"    citation recall {len(row['cited_found'])}/{len(row['expected'])}"
                f"    answer {row['answer_mode']}"
            )
            print(f"  expected {_numbers(row['expected'])}")
        else:
            print(f"  answer {row['answer_mode']}")
        print(f"  retrieved {_numbers(row['retrieved'])}")
        print(f"  cited {_numbers(row['cited'])}")
        if row["outside"]:
            print(f"  cited outside the expected paragraphs: {_numbers(row['outside'])}")
        print()

    hits = sum(1 for row in in_corpus if row["found"])
    citation_hits = sum(1 for row in in_corpus if row["cited_found"])
    recalls = [
        len(row["found"]) / len(row["expected"]) for row in in_corpus
    ]
    citation_recalls = [
        len(row["cited_found"]) / len(row["expected"]) for row in in_corpus
    ]
    outside_rows = [row for row in in_corpus if row["outside"]]
    refused = sum(1 for row in out_of_corpus if row["refused"])
    false_answers = [row for row in out_of_corpus if not row["refused"]]
    refused_in_corpus = [row for row in in_corpus if row["refused"]]
    wrong_citation = [
        row for row in in_corpus if row["cited"] and not row["cited_found"]
    ]

    print("In-corpus retrieval")
    print(f"  questions: {len(in_corpus)}")
    print(f"  hit rate: {_ratio(hits, len(in_corpus))}")
    print(f"  mean recall: {_mean(recalls):.3f}")
    print(f"  citation hit rate: {_ratio(citation_hits, len(in_corpus))}")
    print(f"  mean citation recall: {_mean(citation_recalls):.3f}")
    print(
        "  questions with a citation outside the expected paragraphs: "
        f"{_ratio(len(outside_rows), len(in_corpus))}"
    )
    print()
    for wording in ("official", "paraphrase"):
        group = [row for row in in_corpus if row["wording"] == wording]
        if not group:
            continue
        group_hits = sum(1 for row in group if row["found"])
        group_citation_hits = sum(1 for row in group if row["cited_found"])
        group_recall = _mean(
            [len(row["found"]) / len(row["expected"]) for row in group]
        )
        print(
            f"  {wording}: hit rate {_ratio(group_hits, len(group))}, "
            f"mean recall {group_recall:.3f}, "
            f"citation hit rate {_ratio(group_citation_hits, len(group))}"
        )
    print()
    print("Out-of-corpus refusal")
    print(f"  questions: {len(out_of_corpus)}")
    print(f"  refused: {_ratio(refused, len(out_of_corpus))}")
    if false_answers:
        print(
            "  answered instead of refused: "
            + ", ".join(row["id"] for row in false_answers)
        )
    else:
        print("  answered instead of refused: none")
    print()
    print(
        "Hit rate and mean recall count an expected paragraph anywhere in the "
        "top k. Citation figures count only paragraphs marked supports_answer. "
        "Those are the paragraphs the offline answer will quote. A language "
        "model is not called."
    )
    if wrong_citation:
        print(
            "In-corpus questions answered from other paragraphs only: "
            + ", ".join(row["id"] for row in wrong_citation)
        )
    if refused_in_corpus:
        print(
            "In-corpus questions the prototype still refused: "
            + ", ".join(row["id"] for row in refused_in_corpus)
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Score Study in Hong Kong retrieval. Defaults to offline embeddings "
            "(no API calls); pass --provider gemini to benchmark Gemini embeddings."
        )
    )
    parser.add_argument(
        "--provider",
        choices=("local", "gemini", "hkbu"),
        default="local",
        help="Embedding provider to benchmark (default: local)",
    )
    parser.add_argument(
        "--gold",
        type=Path,
        default=DEFAULT_GOLD,
        help="Path to the gold JSON (default: eval/study_in_hong_kong.json)",
    )
    parser.add_argument(
        "-k",
        type=int,
        default=4,
        help="Paragraphs to retrieve, from 1 to 8 (default 4, matching POST /query)",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild the FAISS index before scoring",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.k <= 8:
        parser.error("-k must be from 1 to 8, matching the query API")
    _configure_provider(args.provider)

    gold_path = args.gold if args.gold.is_absolute() else REPO_ROOT / args.gold
    gold = _load_gold(gold_path)
    print("Checking gold labels against the extracted paragraphs...")
    chunks = load_policy_chunks()
    problems = _check_labels(gold, chunks)
    if problems:
        print("Gold labels do not match the Policy Address chunks:")
        for problem in problems:
            print(f"- {problem}")
        return 1
    print(
        f"Labels checked: {len(gold['items'])} questions, "
        f"{len(chunks)} paragraphs."
    )
    print(f"Retrieving with {args.provider} embeddings...")
    report = _score(gold, k=args.k, rebuild=args.rebuild, expected_provider=args.provider)
    print()
    _print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
