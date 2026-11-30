# Policy Address RAG prototype

Kenneth Leung's HKBU CST final-year project. This repository is a small retrieval-augmented generation prototype over the Chief Executive's 2026 Policy Address, *A Strategic Vision for a Bright New Era*. The applied focus is the "Study in Hong Kong" brand and the high-calibre talent measures in Chapter III (E), paragraphs 145–152.

This is a November 2026 source drop: a runnable prototype, not a finished system. It retrieves official paragraphs, cites their paragraph numbers, and refuses when those paragraphs do not support an answer.

## What runs

- The corpus is `data/2026-policy-address.pdf`. Paragraphs **1–449** are extracted and stored as one chunk each, with the official paragraph number kept for citations.
- Chunks are embedded and stored in a local FAISS index.
- `python -m backend.retrieve` prints the top paragraphs for a question.
- `uvicorn backend.main:app` exposes `GET /health` and `POST /query`. The response includes the paragraphs, a citation such as `2026 Policy Address, paragraph 146`, and either a grounded answer or a refusal.
- With no API key, embeddings are an offline hashed n-gram fallback and the "answer" is a quotation from the supporting paragraphs. Nothing is summarised or invented. This is the default.
- With `GEMINI_API_KEY` set, embeddings use Google's current `gemini-embedding-2` model and the answer is drafted by `gemini-4-hydrogen`. The prompt tells the model to use only the retrieved paragraphs and, otherwise, to say it does not have a concrete answer. Answers set `thinking_level` to `MEDIUM`. Hydrogen's default is `HIGH`, and thinking tokens are billed as output.

## What is not done

- No React chat UI. `frontend/package.json` is only a placeholder.
- No RAGAS evaluation, no accuracy or citation-precision score, and no labelled test set. The earlier target of 90% factual accuracy and 95% citation precision has not been measured.
- No PII stripping, login, or production deployment.
- The annex, "Indicators for Specified Tasks", is not in the index. Its columns do not extract into reliable indicator numbers, so this drop does not pretend those numbers are citations.
- PDF layout is imperfect. Wrapped lines are joined and page numbers are dropped, but a superscript footnote sometimes sticks to the previous word (for example `Hong Kong4`), and a multi-column list can leave several sub-item markers together on one line. The paragraph number is still the citation.
- Section headings are recovered from the PDF text and are usually right, including Chapter III (E) for paragraphs 145–152. They are labels for retrieval, not a second official numbering system.
- The offline embedding matches shared words. It does not understand paraphrases. A question that shares no content words with the address is refused. `gemini-4-hydrogen` is only as grounded as the paragraphs it is given.

## Layout

```
backend/main.py            FastAPI prototype
backend/retrieve.py        command-line retrieval
backend/rag/chunking.py    PDF to paragraph 1–449
backend/rag/embeddings.py  Gemini or local hashing embeddings
backend/rag/store.py       FAISS index and top-k search
backend/rag/answer.py      quotation, Gemini 4 Hydrogen, or refusal
backend/requirements.txt
data/2026-policy-address.pdf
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

Leave `GEMINI_API_KEY` empty. Unpaid offline mode is the default: hashed n-gram embeddings and a quotation from the supporting paragraphs. Nothing is sent to Gemini. Do not commit `.env`.

To use Gemini, create a key in Google AI Studio and put it in `.env`:

```bash
# .env
GEMINI_API_KEY=your-key-here
EMBEDDING_PROVIDER=auto
EMBEDDING_MODEL=gemini-embedding-2
LLM_MODEL=gemini-4-hydrogen
```

With that key present, embeddings use `gemini-embedding-2` and answers are drafted by `gemini-4-hydrogen`. `OPENAI_API_KEY` is not read. An old OpenAI key does not turn the paid path on.

`EMBEDDING_PROVIDER` may be `auto` (Gemini embeddings when a key is set, otherwise local), `gemini`, or `local`. `gemini` stops with a clear error if the key is missing. `local` keeps the offline hashing embeddings even if a key is present. A key still lets `--answer` and `POST /query` draft with Gemini; leave the key blank for a fully offline run.

`EMBEDDING_MODEL` and `LLM_MODEL` must stay `gemini-embedding-2` and `gemini-4-hydrogen`. Hydrogen is a generative model, so it is not used to embed. The embeddings guide's current model id is `gemini-embedding-2`. Document text is sent as `title: 2026 Policy Address | text: ...` and questions as `task: question answering | query: ...`, because this model does not take the older `task_type` parameter. Vectors are 768-dimensional, one of the sizes that guide recommends (768, 1536, or 3072).

The first Gemini retrieval embeds paragraphs 1–449 and saves `data/index/`. Later runs reuse that index until the provider or model changes. `--rebuild` calls the embeddings API again.

Answers send `thinking_level` `MEDIUM`, the level Google lists for document question answering. `LOW` would also be valid; `HIGH` and `XHIGH` are not used. Hydrogen's default is `HIGH`, and thinking tokens are billed as output. Google lists this model at US$1.50 per million input tokens and US$7.50 per million output tokens. Each answer caps `max_output_tokens` at 8192, well under Hydrogen's 65536-token default. Sampling parameters such as `temperature` are not sent; Hydrogen ignores them.

## Retrieve paragraphs

From the repository root:

```bash
python -m backend.retrieve "What measures establish the Study in Hong Kong brand?"
python -m backend.retrieve "Top Talent Pass Scheme for technology start-ups" --answer
python -m backend.retrieve "What is the capital of France?" --answer
python -m backend.retrieve --check
```

`--check` confirms paragraphs 1–449, checks that the Study in Hong Kong, hostel, and talent questions cite paragraphs 145–147, 148–149, and 152, and confirms that an unrelated question is refused.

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

- `answer` — a quotation, a `gemini-4-hydrogen` draft, or the refusal sentence
- `refused` — true when the paragraphs do not support an answer
- `answer_mode` — `extractive`, `llm`, or `refusal`
- `citations` — official paragraph citations used for the answer. Empty when the system refuses
- `chunks` — the retrieved paragraphs, including `paragraph`, `citation`, `chapter`, `section`, `heading`, `text`, and `supports_answer`

Interactive docs are at `http://127.0.0.1:8000/docs`. There is no web chat page.

The Gemini call itself is not made when `GEMINI_API_KEY` is empty. The offline path, including the self-check and `POST /query`, runs with no key.

## How a refusal is decided

FAISS returns nearest paragraphs. The prototype then checks whether the question's content words, especially words that occur in only a few paragraphs, actually appear in those paragraphs. "Capital" occurs throughout the address, so it does not justify an answer to "What is the capital of France?". "Brand" in "Study in Hong Kong" does justify paragraphs 145–147.

If a key is set and the wording check finds nothing, a Gemini cosine of at least 0.42 can still pass the paragraphs to `gemini-4-hydrogen`. That gate was carried over from the previous paid provider and has not been remeasured on `gemini-embedding-2`. The model is instructed to refuse rather than guess. The local hashing embeddings are not trusted that way.

Asking `What does paragraph 146 say?` returns that paragraph directly.
