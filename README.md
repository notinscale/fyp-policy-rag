# Policy Address RAG prototype

Kenneth Leung's HKBU CST final-year project. This repository is a small retrieval-augmented generation prototype over the Chief Executive's 2026 Policy Address, *A Strategic Vision for a Bright New Era*. The applied focus is the "Study in Hong Kong" brand and the high-calibre talent measures in Chapter III (E), paragraphs 145–152.

This is a November 2026 source drop: a runnable prototype, not a finished system. It retrieves official paragraphs, cites their paragraph numbers, and refuses when those paragraphs do not support an answer.

## What runs

- The corpus is `data/2026-policy-address.pdf`. Paragraphs **1–449** are extracted and stored as one chunk each, with the official paragraph number kept for citations.
- Chunks are embedded and stored in a local FAISS index.
- `python -m backend.retrieve` prints the top paragraphs for a question.
- `uvicorn backend.main:app` exposes `GET /health` and `POST /query`. The response includes the paragraphs, a citation such as `2026 Policy Address, paragraph 146`, and either a grounded answer or a refusal.
- `frontend/` is a one-page UI. It sends the question to `POST /query` and shows the answer with each cited paragraph number and a short excerpt.
- With no API key, embeddings are an offline hashed n-gram fallback and the "answer" is a quotation from the supporting paragraphs. Nothing is summarised or invented.
- With `OPENAI_API_KEY` set, embeddings use `text-embedding-3-small` and the answer is drafted by `gpt-4o-mini`. The prompt tells the model to use only the retrieved paragraphs and, otherwise, to say it does not have a concrete answer.

## What is not done

- The page asks one question at a time. It does not keep a conversation.
- No RAGAS evaluation, no accuracy or citation-precision score, and no labelled test set. The earlier target of 90% factual accuracy and 95% citation precision has not been measured.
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
backend/rag/chunking.py    PDF to paragraph 1–449
backend/rag/embeddings.py  OpenAI or local hashing embeddings
backend/rag/store.py       FAISS index and top-k search
backend/rag/answer.py      quotation, gpt-4o-mini, or refusal
backend/requirements.txt
data/2026-policy-address.pdf
frontend/                  React page for questions and citations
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

- `answer` — a quotation, a `gpt-4o-mini` draft, or the refusal sentence
- `refused` — true when the paragraphs do not support an answer
- `answer_mode` — `extractive`, `llm`, or `refusal`
- `citations` — official paragraph citations used for the answer. Empty when the system refuses
- `chunks` — the retrieved paragraphs, including `paragraph`, `citation`, `chapter`, `section`, `heading`, `text`, and `supports_answer`

Interactive docs are at `http://127.0.0.1:8000/docs`.

Browser calls from `http://127.0.0.1:5173` and `http://localhost:5173` are allowed, and the same for the Vite preview port 4173. The usual dev setup does not need that: the page is proxied and stays on one origin. See Web page.

On the machine used to build this drop, no OpenAI key was available, so the OpenAI call itself was not executed. The local path above was run, including the self-check and `POST /query`.

## Web page

The UI is a single page. It does not log in, store questions, or call OpenAI or Gemini. With no API key it shows the offline quotation `POST /query` already returns.

Start the API, then the page. The first API start builds the local index, so the status line may take a moment to say the API is online.

```bash
# terminal 1, repository root, virtualenv active
uvicorn backend.main:app --reload
```

```bash
# terminal 2
cd frontend
npm install
npm run dev
```

Node.js 20.19+ or 22.12+ is required. Open http://127.0.0.1:5173.

Ask with the button, or with Ctrl+Enter / Cmd+Enter. The examples on the page are `What measures establish the Study in Hong Kong brand?`, `Hostels in the City Scheme`, `Top Talent Pass Scheme for technology start-ups`, and `What is the capital of France?`. A supported question lists each cited paragraph with its number and a short excerpt. The France question shows the refusal and cites nothing.

The dev server forwards `/health` and `/query` to `http://127.0.0.1:8000`. Leave `VITE_API_BASE` unset for that. Set `VITE_API_BASE=http://127.0.0.1:8000` only when the page should call the API by URL. The status line reports whether the API is up, and whether answers are quotations or a configured language model.

`npm run build` writes a static bundle to `frontend/dist`. `npm run preview` serves it at http://127.0.0.1:4173 with the same proxy. The dev server is enough to try the page.

## How a refusal is decided

FAISS returns nearest paragraphs. The prototype then checks whether the question's content words, especially words that occur in only a few paragraphs, actually appear in those paragraphs. "Capital" occurs throughout the address, so it does not justify an answer to "What is the capital of France?". "Brand" in "Study in Hong Kong" does justify paragraphs 145–147.

If a key is set and the wording check finds nothing, a high OpenAI similarity can still pass the paragraphs to `gpt-4o-mini`. The model is instructed to refuse rather than guess. The local hashing embeddings are not trusted that way.

Asking `What does paragraph 146 say?` returns that paragraph directly.
