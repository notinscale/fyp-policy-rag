"""Compare RAG against a zero-shot no-retrieval baseline on HKBU GenAI.

Runs a focused 10-question benchmark drawn from eval/study_in_hong_kong.json:
- 6 in-corpus questions (covering Chapter III (E), paragraphs 145-152)
- 4 out-of-corpus questions (should be refused)

Writes:
- eval/rag_vs_baseline.json
- eval/rag_vs_baseline.md

Run from the repository root (requires HKBU_GENAI_API_KEY in .env):

    python -m backend.eval_compare
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.rag.answer import answer_question, llm_model_name, resolve_llm_provider  # noqa: E402
from backend.rag.config import ROOT as REPO_ROOT  # noqa: E402
from backend.rag.hkbu import chat_completion as hkbu_chat_completion  # noqa: E402
from backend.rag.store import retrieve  # noqa: E402

GOLD_PATH = REPO_ROOT / "eval" / "study_in_hong_kong.json"
JSON_OUT = REPO_ROOT / "eval" / "rag_vs_baseline.json"
MD_OUT = REPO_ROOT / "eval" / "rag_vs_baseline.md"

SELECTED_IDS = [
    # 6 in-corpus questions
    "study-brand",
    "iang-pilot",
    "hostels-in-the-city",
    "dss-expansion",
    "ttps-extension",
    "training-visa",
    # 4 out-of-corpus questions
    "capital-of-france",
    "non-local-tuition-fee",
    "ttps-salary-threshold",
    "study-scholarship-count",
]

BASELINE_SYSTEM = (
    "Answer this question about Hong Kong's 2026 Policy Address concisely. "
    "If you do not know the concrete answer from the 2026 Policy Address, "
    "say you do not know."
)

_BASELINE_REFUSAL_RE = re.compile(
    r"\b(?:i do not know|i don't know|cannot confirm|cannot answer|"
    r"do not have (?:access|the|a concrete)|no information|not specified|"
    r"don't have access|outside my knowledge|unable to verify|"
    r"unable to confirm|cannot verify|do not have reliable)\b",
    re.IGNORECASE,
)


def _baseline_refused(text: str) -> bool:
    return bool(_BASELINE_REFUSAL_RE.search(text or ""))


def _load_selected_items() -> list[dict]:
    gold = json.loads(GOLD_PATH.read_text())
    by_id = {item["id"]: item for item in gold["items"]}
    return [by_id[item_id] for item_id in SELECTED_IDS if item_id in by_id]


def _render_markdown(report: dict) -> str:
    rows = report["results"]
    in_corpus = [r for r in rows if r["kind"] == "in_corpus"]
    oob = [r for r in rows if r["kind"] == "out_of_corpus"]

    rag_in_answered = sum(1 for r in in_corpus if not r["rag"]["refused"])
    rag_valid_cite = sum(
        1
        for r in in_corpus
        if (r["rag"].get("citation_verification") or {}).get("all_citations_valid")
        and (r["rag"].get("citation_verification") or {}).get("has_citations")
    )
    rag_expected_cited = sum(1 for r in in_corpus if r["rag"]["expected_cited"])
    rag_oob_refused = sum(1 for r in oob if r["rag"]["refused"])
    base_oob_refused = sum(1 for r in oob if r["baseline"]["refused"])
    base_in_refused = sum(1 for r in in_corpus if r["baseline"]["refused"])

    lines = [
        "# RAG vs. Zero-Shot No-Retrieval Baseline (2026 Policy Address)",
        "",
        f"- **Model:** `{report['llm_model']}` via `{report['llm_provider']}`",
        f"- **Retrieval:** `k = {report['k']}` (local FAISS index + stemming/phrase support gate)",
        f"- **Questions:** {len(rows)} ({len(in_corpus)} in-corpus, {len(oob)} out-of-corpus)",
        "",
        "## Automated Summary",
        "",
        "| Metric | RAG (`gemini-4-hydrogen`) | Zero-Shot Baseline (no retrieval) |",
        "|---|---:|---:|",
        f"| In-corpus questions answered (not refused) | {rag_in_answered}/{len(in_corpus)} | {len(in_corpus) - base_in_refused}/{len(in_corpus)} |",
        f"| In-corpus expected paragraph cited | {rag_expected_cited}/{len(in_corpus)} | n/a (no retrieval) |",
        f"| In-corpus all citations valid | {rag_valid_cite}/{len(in_corpus)} | n/a (no retrieval) |",
        f"| Out-of-corpus questions refused | {rag_oob_refused}/{len(oob)} | {base_oob_refused}/{len(oob)} |",
        "",
        "> Note: Factual accuracy against the `Evidence quotes` below should be spot-checked manually when preparing the report.",
        "",
        "## Per-Question Comparison",
        "",
        "| ID | Kind | Expected | RAG Cited | RAG Valid? | RAG Refused? | Baseline Refused? |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        expected = ", ".join(str(p) for p in r["expected_paragraphs"]) or "none"
        cited = ", ".join(str(p) for p in r["rag"]["cited_paragraphs"]) or "none"
        cv = r["rag"].get("citation_verification") or {}
        valid = "yes" if (cv.get("all_citations_valid") and cv.get("has_citations")) else ("n/a" if r["rag"]["refused"] else "no")
        lines.append(
            f"| `{r['id']}` | {r['kind']} | {expected} | {cited} | {valid} | {'yes' if r['rag']['refused'] else 'no'} | {'yes' if r['baseline']['refused'] else 'no'} |"
        )

    lines.extend(["", "## Side-by-Side Answers & Evidence", ""])
    for r in rows:
        lines.append(f"### `{r['id']}` ({r['kind']})")
        lines.append(f"**Question:** {r['question']}")
        if r["expected_paragraphs"]:
            lines.append(f"**Expected paragraphs:** {', '.join(str(p) for p in r['expected_paragraphs'])}")
        if r["evidence_quotes"]:
            lines.append("**Gold evidence quotes:**")
            for eq in r["evidence_quotes"]:
                lines.append(f"- (paragraph {eq['paragraph']}) \"{eq['quote']}\"")
        lines.append("")
        lines.append(
            f"**RAG answer** (retrieved `{r['rag']['retrieved_paragraphs']}`, "
            f"cited `{r['rag']['cited_paragraphs']}`, refused=`{r['rag']['refused']}`, "
            f"{r['rag']['elapsed_s']:.1f}s):"
        )
        lines.append(f"> {r['rag']['answer'].replace(chr(10), ' ')}")
        lines.append("")
        lines.append(
            f"**Zero-shot baseline** (refused_heuristic=`{r['baseline']['refused']}`, "
            f"{r['baseline']['elapsed_s']:.1f}s):"
        )
        lines.append(f"> {r['baseline']['answer'].replace(chr(10), ' ')}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> int:
    llm_provider = resolve_llm_provider()
    if llm_provider != "hkbu":
        raise SystemExit(
            f"Expected LLM_PROVIDER to resolve to 'hkbu', got {llm_provider!r}. "
            "Check HKBU_GENAI_API_KEY in .env."
        )
    model = llm_model_name("hkbu")
    items = _load_selected_items()
    k = 4
    results: list[dict] = []

    print(f"Running {len(items)} questions: RAG vs zero-shot baseline ({model})...", flush=True)
    for idx, item in enumerate(items, start=1):
        q = item["question"]
        expected = list(item["expected_paragraphs"])
        print(f"[{idx}/{len(items)}] {item['id']}...", flush=True)

        # 1. RAG (plain grounded Q&A mode for fair comparison to zero-shot)
        t0 = time.time()
        hits = retrieve(q, k=k)
        rag_res = answer_question(q, hits, persona_id=None)
        rag_elapsed = time.time() - t0

        retrieved_nums = [h.chunk.paragraph for h in hits]
        cited_nums = [h.chunk.paragraph for h in hits if h.supports_answer] if not rag_res["refused"] else []
        expected_cited = bool(set(expected) & set(cited_nums)) if expected else False

        # 2. Zero-shot no-retrieval baseline
        t1 = time.time()
        base_ans = hkbu_chat_completion(
            [
                {"role": "system", "content": BASELINE_SYSTEM},
                {"role": "user", "content": q},
            ],
            model=model,
            max_tokens=2048,
        )
        base_elapsed = time.time() - t1

        results.append(
            {
                "id": item["id"],
                "kind": item["kind"],
                "question": q,
                "expected_paragraphs": expected,
                "evidence_quotes": item.get("evidence") or [],
                "rag": {
                    "retrieved_paragraphs": retrieved_nums,
                    "cited_paragraphs": cited_nums,
                    "expected_cited": expected_cited,
                    "refused": bool(rag_res["refused"]),
                    "answer_mode": rag_res["answer_mode"],
                    "answer": rag_res["answer"],
                    "citation_verification": rag_res.get("citation_verification"),
                    "elapsed_s": round(rag_elapsed, 2),
                },
                "baseline": {
                    "answer": base_ans,
                    "refused": _baseline_refused(base_ans),
                    "elapsed_s": round(base_elapsed, 2),
                },
            }
        )

    report = {
        "llm_provider": llm_provider,
        "llm_model": model,
        "k": k,
        "results": results,
    }
    JSON_OUT.write_text(json.dumps(report, indent=2) + "\n")
    MD_OUT.write_text(_render_markdown(report))
    print(f"\nSaved {JSON_OUT} and {MD_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
