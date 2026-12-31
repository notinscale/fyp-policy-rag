# 2026 Policy Address Action Guide (RAG)

Kenneth Leung's HKBU CST final-year project. This repository is a retrieval-augmented generation (RAG) web application over the Chief Executive's 2026 Policy Address, *A Strategic Vision for a Bright New Era*, with an applied focus on Chapter III (E) — the "Study in Hong Kong" brand and high-calibre talent measures (paragraphs **145–152**).

Rather than only summarising the Policy Address, the app turns retrieved official paragraphs into **grounded, cited action checklists** tailored to four user roles, verifies every paragraph citation against the retrieved support set, redacts common PII before queries leave the backend, and refuses when the retrieved passages do not support an answer.

## What runs

- **Corpus:** `data/2026-policy-address.pdf`, paragraphs **1–449**, stored as one chunk each with its official paragraph number preserved for citations. Trailing superscript footnote digits stuck to words (for example `Kong4`) are stripped during extraction while keeping terms such as `Web3` and ALL-CAPS acronyms intact.
- **Hybrid retrieval:** Local FAISS vector index combined with IDF-weighted content-term overlap, light suffix/silent-`e` stemming (so forms such as `extended`/`extend`, `secured`/`securing`, `placed`/`place`, and `organised`/`organise` match), and query bigram phrase boosting.
- **Local PII redaction:** `backend/rag/privacy.py` strips emails, HKID numbers, labelled 8-digit student IDs, and Hong Kong phone numbers from `POST /query` requests *before* retrieval or any external API call.
- **Role-based Action Checklists:** `backend/rag/personas.py` supports four personas — `student` (Incoming non-local student), `gba_grad` (GBA campus graduate), `startup_ttps` (Tech start-up founder / TTPS), and `operator` (School / hostel operator) — producing structured five-part guidance: *What applies to you*, *What's changing*, *Timeline*, *Next steps*, and *What the Policy Address doesn't specify yet*.
- **HKBU GenAI Public REST v1 integration (preferred):** `backend/rag/hkbu.py` calls `https://genai.hkbu.edu.hk/api/v1` using only the Python standard library. Defaults to `gemini-4-hydrogen` (Express tier) and can be switched to `gemini-4-neon` (Expert tier) via `HKBU_LLM_MODEL`.
- **Direct Gemini fallback:** When `HKBU_GENAI_API_KEY` is empty and `GEMINI_API_KEY` is set, embeddings use `gemini-embedding-2` (768-dim) and answers use `gemini-4-hydrogen` (`thinking_level="MEDIUM"`).
- **Offline default:** With no API key set, retrieval uses local `hashed-ngram-384` embeddings and answers return verbatim quotations plus a rule-based extractive action checklist. Nothing is sent to an external API.
- **Citation verification:** `verify_citations()` in `backend/rag/answer.py` parses every `(paragraph N)` reference in the answer and checklist items and reports whether all cited paragraphs belong to the retrieved `supports_answer` set.
- **API & Web UI:** FastAPI exposes `GET /health`, `GET /personas`, and `POST /query`. `frontend/` is a clean white, interactive two-step React + Vite app: Step 1 picks a role ("Who are you?"), and Step 2 renders the interactive Action Checklist, verified citation and PII badges, expandable source paragraphs, in-session history, and a collapsible inspector for non-supporting retrieved paragraphs.
- **Evaluation scripts:**
  - `python -m backend.evaluate` scores retrieval hit rate, recall, citation hit rate, and out-of-corpus refusal on `eval/study_in_hong_kong.json` (defaults to offline `local` mode; supports `--provider {local,gemini,hkbu}`).
  - `python -m backend.eval_compare` runs a 10-question RAG vs. zero-shot no-retrieval comparison via the active HKBU `gemini-4-hydrogen` model and writes `eval/rag_vs_baseline.md` and `eval/rag_vs_baseline.json`.

## What is not done

- No multi-turn conversation memory yet (each query is answered independently, though the UI keeps an in-session *Recent* strip to switch between answered queries).
- No automated RAGAS scoring yet. Factual accuracy is spot-checked manually against the gold evidence quotes in `eval/rag_vs_baseline.md` alongside automated citation verification.
- Paraphrase retrieval on the offline `hashed-ngram-384` embeddings is still `0/2` (see [Evaluate retrieval](#evaluate-retrieval)). Dense HKBU embeddings (`text-embedding-3-large`) hit an Akamai WAF `HTTP 403` during bulk indexing on batch `P360–P371`, so `HKBU_EMBEDDING_MODEL` is left blank by default until that gateway rule is resolved or replaced with a local dense encoder.
- The annex, "Indicators for Specified Tasks", is not indexed because its multi-column layout does not extract into reliable indicator numbers.
- Minor PDF layout quirks remain (multi-column sub-items can appear together on one line; section headings are heuristic labels rather than a second official numbering system).
- No user login or production deployment.

## Layout

```text
backend/main.py             FastAPI app (GET /health, GET /personas, POST /query)
backend/retrieve.py         command-line retrieval and --check self-test
backend/evaluate.py         gold-set retrieval & refusal scorer (--provider local|gemini|hkbu)
backend/eval_compare.py     10-question RAG vs. zero-shot baseline comparison
backend/rag/chunking.py     PDF to paragraphs 1–449 with footnote cleanup
backend/rag/config.py       paths, .env loader, and direct Gemini client helper
backend/rag/hkbu.py         HKBU GenAI Public REST v1 client (stdlib urllib) + --models CLI
backend/rag/embeddings.py   HKBU, Gemini, or local hashed-ngram-384 embeddings
backend/rag/store.py        FAISS index, stemming, bigram boost, and support gate
backend/rag/personas.py     4 user roles and offline grounded checklist builder
backend/rag/privacy.py      local regex PII redaction (email, HKID, student ID, HK phone)
backend/rag/answer.py       grounded answers, JSON checklists, citation verification, refusals
backend/requirements.txt
data/2026-policy-address.pdf
eval/study_in_hong_kong.json
eval/rag_vs_baseline.md     latest live RAG vs. zero-shot report (generated)
eval/rag_vs_baseline.json   latest live RAG vs. zero-shot results (generated)
frontend/                   clean white 2-step React + Vite UI
.env.example
```

The FAISS index under `data/index/` is generated on first use and ignored by git. Switching embedding provider or model rebuilds it automatically.

## Setup

Python 3.11+ is required (run here with Python 3.12).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
cp .env.example .env
```

> **Security:** Put API keys **only** in `.env`, never in `.env.example` or `frontend/`. `.gitignore` ignores `.env`, `.env.*` (keeping `!.env.example`), and `.vscode/`. Before pushing, verify `git status` never lists `.env` and `git diff .env.example` shows empty key fields.

### Option 1: HKBU GenAI Public REST v1 API (preferred)

Set your key in `.env`:

```env
HKBU_GENAI_API_KEY=your-key-here
HKBU_BASE_URL=https://genai.hkbu.edu.hk/api/v1
HKBU_LLM_MODEL=gemini-4-hydrogen
HKBU_EMBEDDING_MODEL=
LLM_PROVIDER=auto
EMBEDDING_PROVIDER=auto
```

Discover exact deployment IDs available to your key:

```bash
.venv/bin/python -m backend.rag.hkbu --models
```

Currently available deployments returned by `GET /api/v1/models` include `gemini-4-hydrogen` (Express — fast, lower cost, default for document QA and checklists), `gemini-4-neon` (Expert — deeper multi-step reasoning), `text-embedding-3-large`, and `text-embedding-3-small`. To switch models, set `HKBU_LLM_MODEL=gemini-4-neon` in `.env` and restart the API.

`HKBU_EMBEDDING_MODEL` is intentionally left blank by default. In `auto` mode, leaving it blank runs chat completions live on HKBU `gemini-4-hydrogen` while keeping retrieval on the local FAISS index. (`backend/rag/hkbu.py` caps embedding batches at `<= 12` texts and `<= 16 KB` to stay well under the gateway body limit, though HKBU's Akamai WAF still returned `HTTP 403` on paragraphs `360–371` during a full corpus rebuild.)

### Option 2: Direct Google Gemini API

If `HKBU_GENAI_API_KEY` is blank and `GEMINI_API_KEY` is set in `.env`:

```env
GEMINI_API_KEY=your-key-here
EMBEDDING_PROVIDER=auto
LLM_PROVIDER=auto
EMBEDDING_MODEL=gemini-embedding-2
LLM_MODEL=gemini-4-hydrogen
```

Document text is prefixed `title: 2026 Policy Address | text: ...` and queries `task: question answering | query: ...`, using 768-dimensional vectors. Answers set `thinking_level` to `MEDIUM` and cap `max_output_tokens` at `8192`. `OPENAI_API_KEY` is ignored; `EMBEDDING_PROVIDER=openai` raises an error.

### Option 3: Fully offline mode

Leave both `HKBU_GENAI_API_KEY` and `GEMINI_API_KEY` blank. Retrieval uses `hashed-ngram-384` and answers return verbatim quotations (plus a rule-based grounded checklist when a persona is selected).

## Retrieve paragraphs (CLI)

From the repository root:

```bash
python -m backend.retrieve "What measures establish the Study in Hong Kong brand?"
python -m backend.retrieve "Top Talent Pass Scheme for technology start-ups" --answer
python -m backend.retrieve "What is the capital of France?" --answer
python -m backend.retrieve --check
```

`--check` confirms paragraphs 1–449 are extracted in order, verifies citations for paragraphs 145–146, 148–149, and 152, and confirms an unrelated question is refused. Pass `-k` (1–8, default 4) or `--rebuild` to force a FAISS rebuild.

Unsupported questions return:

```text
I do not have a concrete answer in the retrieved Policy Address passages.
```

## Query API

```bash
.venv/bin/uvicorn backend.main:app --reload
```

Endpoints:

- `GET /health` — returns `status`, `corpus`, `embedding_provider`, `embedding_model`, `llm_available`, `llm_provider`, and `llm_model`.
- `GET /personas` — returns the 4 role definitions (`student`, `gba_grad`, `startup_ttps`, `operator`), their focus paragraphs, and suggested questions.
- `POST /query` — accepts `{"query": "...", "k": 4, "persona": "startup_ttps"}` (`persona` is optional).

Example:

```bash
curl -s http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"Top Talent Pass Scheme for technology start-ups","k":4,"persona":"startup_ttps"}'
```

`POST /query` returns:

- `answer` — grounded answer, quotation, or refusal sentence
- `refused` — `true` when passages do not support an answer
- `answer_mode` — `llm`, `extractive`, or `refusal`
- `embedding_provider`, `embedding_model`, `llm_provider`, `llm_model`
- `citations` — official paragraph citations used (empty on refusal)
- `action_checklist` — structured object (`persona`, `persona_label`, `applies_to_you`, `whats_changing`, `timeline`, `next_steps`, `not_specified`) when a persona is selected and not refused
- `citation_verification` — `{cited_paragraphs, invalid_citations, all_citations_valid, has_citations}`
- `pii_redacted` and `redaction_types` — indicates whether local PII redaction modified the incoming query
- `chunks` — retrieved paragraphs including `paragraph`, `citation`, `chapter`, `section`, `heading`, `text`, `distance`, `cosine`, `keyword_overlap`, and `supports_answer`

Interactive API docs are at `http://127.0.0.1:8000/docs`. CORS allows `http://127.0.0.1:5173`, `http://localhost:5173`, `http://127.0.0.1:4173`, and `http://localhost:4173`.

## Web page

Start the backend and frontend in two terminals:

```bash
# Terminal 1 (repository root, virtualenv active)
.venv/bin/uvicorn backend.main:app --reload
```

```bash
# Terminal 2
cd frontend
npm install
npm run dev
```

Node.js 20.19+ or 22.12+ is required. Open `http://127.0.0.1:5173`.

The UI uses a clean white, two-step interactive flow:

1. **Who are you?** — Pick one of four role cards (*Incoming non-local student*, *GBA campus graduate*, *Tech start-up founder / TTPS*, *School / hostel operator*) or continue with *General Q&A*.
2. **Action Checklist workspace** — Ask a custom question (or click a role-specific suggestion chip; `Ctrl+Enter` / `Cmd+Enter` submits). Results show:
   - Live trust pills: citation verification status and PII-redaction badge (when triggered).
   - **Action Checklist** with *What applies to you*, *What's changing*, *Timeline*, interactive checkable *Next steps*, *What the Policy Address doesn't specify yet*, and a **Copy checklist** button (Markdown).
   - **Direct summary** (or refusal card) and **Cited paragraphs** with a *Read full paragraph* toggle.
   - An in-session **Recent** history strip for instant demo switching, a `Top 4 / 6 / 8` selector, and a collapsible **Other retrieved paragraphs** inspector showing cosine and keyword overlap scores.

The Vite dev and preview servers proxy `/health`, `/personas`, and `/query` to `http://127.0.0.1:8000`. Leave `VITE_API_BASE` unset unless calling the API on a separate origin. `npm run build` outputs the static bundle to `frontend/dist`.

## How a refusal is decided

1. **Retrieval-stage gate (`backend/rag/store.py`):** After FAISS search and IDF/stemming/bigram re-ranking, a paragraph marks `supports_answer=True` only when weighted term overlap is at least `0.6` and every distinctive term (corpus frequency `<= 15`, matched via light suffix/silent-`e` stemming) is present. Asking `What does paragraph 146 say?` fetches that paragraph directly. With dense API embeddings (`gemini` or `hkbu`), a cosine score of at least `0.42` can also pass paragraphs to the LLM so paraphrases without shared words are not dropped; local hashing embeddings do not get that bypass.
2. **Generation-stage refusal (`backend/rag/answer.py`):** Even when a paragraph passes retrieval, the system prompt instructs the model to output the refusal sentence if the retrieved text does not contain a concrete answer (for example, asking for a specific visa code name when the paragraph only announces that a new category will be introduced).

## Evaluate retrieval

`eval/study_in_hong_kong.json` contains 20 hand-checked questions: 14 official-name questions covering paragraphs 145–152, 2 paraphrases, and 4 out-of-corpus questions that should be refused. Every quote is validated against the extracted text of paragraphs 1–449 before scoring.

```bash
python -m backend.evaluate                   # default: offline local embeddings, no API calls
python -m backend.evaluate --provider hkbu   # optional: HKBU embeddings (answer drafting stays offline)
python -m backend.evaluate --provider gemini # optional: direct Gemini embeddings (answer drafting stays offline)
```

Current offline baseline (`--provider local`, `k = 4`):

- **In-corpus hit rate:** `14/16 (0.875)` — `14/14` official, `0/2` paraphrases
- **Mean recall:** `0.875`
- **Citation hit rate:** `13/16 (0.812)` — **`13/14 (0.929)`** official (up from `6/14` before stemming, stopword cleanup, and bigram boosting)
- **Questions with an extra citation outside expected paragraphs:** `2/16 (0.125)` (`world-talent-ranking`, `study-task-force`)
- **Remaining in-corpus refusals:** `ugc-recruitment` (verb mismatch: `"hold"` vs. `"organise"`), plus the two paraphrases (`talent-league-table`, `student-housing-paraphrase`)
- **Out-of-corpus refusal:** `4/4 (1.000)`

## Compare RAG vs. zero-shot baseline

`backend/eval_compare.py` runs 10 questions (6 in-corpus, 4 out-of-corpus) comparing the full RAG pipeline against zero-shot `gemini-4-hydrogen` with no retrieved passages, and saves side-by-side answers with gold evidence quotes to `eval/rag_vs_baseline.md` and `eval/rag_vs_baseline.json`:

```bash
.venv/bin/python -m backend.eval_compare
```

Recorded results on HKBU `gemini-4-hydrogen` (`k = 4`, local FAISS):

| Metric | RAG (`gemini-4-hydrogen`) | Zero-Shot (no retrieval) |
|---|---:|---:|
| In-corpus answered (not refused) | **5/6** | 0/6 |
| In-corpus expected paragraph cited | **5/6** | n/a |
| In-corpus all citations valid | **5/6** | n/a |
| Out-of-corpus refused | **4/4** (~0.1s, no LLM call) | 4/4 (~5–7s each) |

Zero-shot refused all 6 in-corpus questions because the 2026 Policy Address falls after its March 2026 knowledge cutoff. On `training-visa` (P152), RAG retrieved P152 and the model itself refused because the question asks *"What new visa category..."* while the paragraph does not specify a visa code or official name.

These scripts measure retrieval, citation validity, refusal behaviour, and side-by-side baseline grounding. Full automated RAGAS evaluation for the earlier 90% factual-accuracy / 95% citation-precision targets remains future work.
