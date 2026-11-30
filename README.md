# Policy Address RAG prototype

Kenneth Leung's HKBU CST final-year project. This repository is a small retrieval-augmented generation prototype over the Chief Executive's 2026 Policy Address, *A Strategic Vision for a Bright New Era*. The applied focus is the "Study in Hong Kong" brand and the high-calibre talent measures in Chapter III (E), paragraphs 145–152.

This is a November 2026 source drop: a runnable prototype, not a finished system. It retrieves official paragraphs, cites their paragraph numbers, and refuses when those paragraphs do not support an answer.

## What runs

- The corpus is `data/2026-policy-address.pdf`. Paragraphs **1–449** are extracted and stored as one chunk each, with the official paragraph number kept for citations.
- Chunks are embedded and stored in a local FAISS index.
- `python -m backend.retrieve` prints the top paragraphs for a question.
- `python -m backend.evaluate` scores a labelled set of Study in Hong Kong and high-calibre talent questions on the offline embeddings. It does not call an API.
- `uvicorn backend.main:app` exposes `GET /health` and `POST /query`. The response includes the paragraphs, a citation such as `2026 Policy Address, paragraph 146`, and either a grounded answer or a refusal.
- With no API key, embeddings are an offline hashed n-gram fallback and the "answer" is a quotation from the supporting paragraphs. Nothing is summarised or invented.
- With `OPENAI_API_KEY` set, embeddings use `text-embedding-3-small` and the answer is drafted by `gpt-4o-mini`. The prompt tells the model to use only the retrieved paragraphs and, otherwise, to say it does not have a concrete answer.

## What is not done

- No React chat UI. `frontend/package.json` is only a placeholder.
- No RAGAS evaluation. The labelled set scored by `python -m backend.evaluate` measures retrieval hit rate, recall, and refusal for Chapter III (E). It does not measure the earlier target of 90% factual accuracy and 95% citation precision.
- No PII stripping, login, or production deployment.
- No Gemini client.
- The annex, "Indicators for Specified Tasks", is not in the index. Its columns do not extract into reliable indicator numbers, so this drop does not pretend those numbers are citations.
- PDF layout is imperfect. Wrapped lines are joined and page numbers are dropped, but a superscript footnote sometimes sticks to the previous word (for example `Hong Kong4`), and a multi-column list can leave several sub-item markers together on one line. The paragraph number is still the citation.
- Section headings are recovered from the PDF text and are usually right, including Chapter III (E) for paragraphs 145–152. They are labels for retrieval, not a second official numbering system.
- The offline embedding matches shared words. It does not understand paraphrases. A question that shares no content words with the address is refused. `gpt-4o-mini` is only as grounded as the paragraphs it is given.

## Layout

```
backend/main.py            FastAPI prototype
backend/retrieve.py        command-line retrieval
backend/evaluate.py        scores the labelled Study in Hong Kong set
backend/rag/chunking.py    PDF to paragraph 1–449
backend/rag/embeddings.py  OpenAI or local hashing embeddings
backend/rag/store.py       FAISS index and top-k search
backend/rag/answer.py      quotation, gpt-4o-mini, or refusal
backend/requirements.txt
data/2026-policy-address.pdf
eval/study_in_hong_kong.json
frontend/package.json      not a UI yet
.env.example
```

The FAISS index is built on first use under `data/index/` and is not committed. Switching embedding provider rebuilds it.

## Setup

The packages need Python 3.11 or newer. The macOS system `python3` is often 3.9 and will not install this stack. This drop was run with Python 3.12.

```bash
brew install python@3.12
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
cp .env.example .env
```

Leave `OPENAI_API_KEY` empty to use the offline embeddings. Do not commit `.env`.

To call OpenAI instead:

```bash
# .env
OPENAI_API_KEY=your-key-here
EMBEDDING_PROVIDER=auto
EMBEDDING_MODEL=text-embedding-3-small
LLM_MODEL=gpt-4o-mini
```

`EMBEDDING_PROVIDER` may be `auto` (OpenAI when a key is set, otherwise local), `openai`, or `local`. `openai` stops with a clear error if the key is missing.

## Retrieve paragraphs

From the repository root:

```bash
python -m backend.retrieve "What measures establish the Study in Hong Kong brand?"
python -m backend.retrieve "Top Talent Pass Scheme for technology start-ups" --answer
python -m backend.retrieve "What is the capital of France?" --answer
python -m backend.retrieve --check
```

`--check` confirms paragraphs 1–449, checks that the Study in Hong Kong, hostel, and talent questions cite paragraphs 145–147, 148–149, and 152, and confirms that an unrelated question is refused. The labelled set in `eval/study_in_hong_kong.json` is the longer check. Run it with `python -m backend.evaluate`.

A supported question prints the paragraph number, the chapter and section label, and a short preview. `--answer` without a key quotes the paragraphs and says that no language model is configured. An unsupported question answers:

```text
I do not have a concrete answer in the retrieved Policy Address passages.
```

`--rebuild` forces a new FAISS index. `-k` is the number of paragraphs to return (1–8, default 4).

## Query API

```bash
uvicorn backend.main:app --reload
```

```bash
curl http://127.0.0.1:8000/health

curl -s http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"What measures establish the Study in Hong Kong brand?","k":4}'
```

`POST /query` body: `{"query": "...", "k": 4}`.

The JSON has:

- `answer` — a quotation, a `gpt-4o-mini` draft, or the refusal sentence
- `refused` — true when the paragraphs do not support an answer
- `answer_mode` — `extractive`, `llm`, or `refusal`
- `citations` — official paragraph citations used for the answer. Empty when the system refuses
- `chunks` — the retrieved paragraphs, including `paragraph`, `citation`, `chapter`, `section`, `heading`, `text`, and `supports_answer`

Interactive docs are at `http://127.0.0.1:8000/docs`. There is no web chat page.

On the machine used to build this drop, no OpenAI key was available, so the OpenAI call itself was not executed. The local path above was run, including the self-check and `POST /query`.

## How a refusal is decided

FAISS returns nearest paragraphs. The prototype then checks whether the question's content words, especially words that occur in only a few paragraphs, actually appear in those paragraphs. "Capital" occurs throughout the address, so it does not justify an answer to "What is the capital of France?". "Brand" in "Study in Hong Kong" does justify paragraphs 145–147.

If a key is set and the wording check finds nothing, a high OpenAI similarity can still pass the paragraphs to `gpt-4o-mini`. The model is instructed to refuse rather than guess. The local hashing embeddings are not trusted that way.

Asking `What does paragraph 146 say?` returns that paragraph directly.

## Evaluate retrieval

The labelled questions are `eval/study_in_hong_kong.json`. Fourteen use the official names of the Chapter III (E) measures in paragraphs 145–152: the Study in Hong Kong brand, student hostels, Direct Subsidy Scheme schools, international-school sites, and the talent-visa measures in paragraph 152. Two ask the same kind of fact in other words: where Hong Kong sits in the global talent league table, and whether private investors may turn commercial blocks into student housing at their own cost. Four questions are outside the address and should be refused: the capital of France, a non-local tuition fee, a Top Talent Pass Scheme salary threshold, and a 2025 count of Study in Hong Kong scholarships.

Each in-corpus question lists the paragraph numbers that contain the answer and a quote copied from that chunk. Quotes were checked against the extracted text of paragraphs 1–449. The script checks them again before scoring, and it rejects a quote that also appears in a paragraph the question does not list. Paragraphs 1 and 444 are expected for the league-table paraphrase, because both say Hong Kong is fourth in talent competitiveness. They are not listed for the question that uses the name World Talent Ranking. Paragraph 268 states the Belt and Road Scholarship quota and is not a source for a Study in Hong Kong scholarship count.

```bash
python -m backend.evaluate
```

The command forces `EMBEDDING_PROVIDER=local` in its own process and blanks `OPENAI_API_KEY` there. It does not call OpenAI or Gemini, and it does not change `.env`. `-k` defaults to 4, the same default as `POST /query` and `python -m backend.retrieve`. `--rebuild` rebuilds the local FAISS index first. `--gold` selects another JSON file.

For each question the report prints the paragraphs retrieved, the paragraphs the offline answer would quote, and whether that answer is a quotation or a refusal. The summary then reports:

- **Hit rate.** In-corpus questions with at least one expected paragraph in the top k.
- **Mean recall.** The average, across those questions, of the share of expected paragraphs found in the top k. A question with three expected paragraphs counts the same as a question with one.
- **Citation hit rate and mean citation recall.** The same two figures, counting only paragraphs marked `supports_answer`. Those are the paragraphs a quotation will use.
- **Refusal.** Out-of-corpus questions that receive the refusal sentence.

Scored on the local embeddings at k=4, this set was retrieved with hit rate 14/16 and mean recall 0.875. All 14 official-name questions were in the top four. Both paraphrases were missed. An expected paragraph was cited for 6/16 questions. The World Talent Ranking question retrieved paragraph 145 and quoted paragraphs 1 and 357. The task-force question quoted paragraph 146 and also paragraph 123. Seven official-name questions were retrieved and then refused. Citation requires every rare word in the question to occur verbatim: these paragraphs do not contain "many", and they do not contain the forms "extended", "secured", "added", "relaxed", or "beyond". All four out-of-corpus questions were refused. The salary-threshold question retrieved paragraph 152 and did not quote it.

Re-run the script after a retrieval change. The printed score is the current result for this set. It is a retrieval score for these questions. It is not a RAGAS score, and it leaves the 90% factual-accuracy and 95% citation-precision targets unmeasured.
