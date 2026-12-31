"""Thin FastAPI prototype for Policy Address retrieval.

This is not a finished backend. It returns retrieved paragraphs and citations,
and calls gemini-4-hydrogen only when GEMINI_API_KEY is set. If the retrieved
paragraphs do not support an answer, the response refuses instead of guessing.

Run from the repository root:

    uvicorn backend.main:app --reload
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.rag.answer import (
    answer_question,
    llm_available,
    llm_model_name,
    resolve_llm_provider,
)
from backend.rag.embeddings import embedding_model_name, resolve_provider
from backend.rag.personas import list_personas
from backend.rag.privacy import redact_pii
from backend.rag.store import build_index, retrieve


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    build_index()
    yield


app = FastAPI(
    title="2026 Policy Address RAG prototype",
    version="0.1.0",
    description=(
        "Prototype retrieval over the Chief Executive's 2026 Policy Address. "
        "Answers are grounded in retrieved paragraphs or refused."
    ),
    lifespan=_lifespan,
)

# The Vite dev server proxies /health and /query, so the usual page is
# same-origin. These origins cover a page that calls the API by URL.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
    ],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    k: int = Field(4, ge=1, le=8)
    persona: str | None = Field(default=None, max_length=40)


class ActionChecklist(BaseModel):
    persona: str | None
    persona_label: str
    applies_to_you: list[str]
    whats_changing: list[str]
    timeline: list[str]
    next_steps: list[str]
    not_specified: list[str]


class ChunkResponse(BaseModel):
    paragraph: int
    citation: str
    chapter: str
    section: str
    heading: str
    text: str
    distance: float
    cosine: float
    keyword_overlap: float
    supports_answer: bool


class CitationVerification(BaseModel):
    cited_paragraphs: list[int]
    invalid_citations: list[int]
    all_citations_valid: bool
    has_citations: bool


class QueryResponse(BaseModel):
    query: str
    answer: str
    refused: bool
    answer_mode: str
    embedding_provider: str
    embedding_model: str
    llm_provider: str | None = None
    llm_model: str | None
    citations: list[str]
    action_checklist: ActionChecklist | None = None
    citation_verification: CitationVerification | None = None
    pii_redacted: bool = False
    redaction_types: list[str] = Field(default_factory=list)
    chunks: list[ChunkResponse]


@app.get("/health")
def health() -> dict:
    provider = resolve_provider()
    llm_provider = resolve_llm_provider()
    return {
        "status": "ok",
        "corpus": "Chief Executive's 2026 Policy Address, paragraphs 1-449",
        "embedding_provider": provider,
        "embedding_model": embedding_model_name(provider),
        "llm_available": llm_available(),
        "llm_provider": llm_provider,
        "llm_model": llm_model_name(llm_provider) if llm_available() else None,
    }


@app.get("/personas")
def personas() -> dict:
    return {"personas": list_personas()}


@app.post("/query", response_model=QueryResponse)
def query(body: QueryRequest) -> QueryResponse:
    safe_query, redaction_types = redact_pii(body.query)
    try:
        hits = retrieve(safe_query, k=body.k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    result = answer_question(safe_query, hits, persona_id=body.persona)
    provider = resolve_provider()
    citations = []
    if not result["refused"]:
        citations = [hit.chunk.citation for hit in hits if hit.supports_answer]
    return QueryResponse(
        query=safe_query.strip(),
        answer=result["answer"],
        refused=result["refused"],
        answer_mode=result["answer_mode"],
        embedding_provider=provider,
        embedding_model=embedding_model_name(provider),
        llm_provider=result.get("llm_provider"),
        llm_model=result["llm_model"],
        citations=citations,
        action_checklist=result.get("action_checklist"),
        citation_verification=result.get("citation_verification"),
        pii_redacted=bool(redaction_types),
        redaction_types=redaction_types,
        chunks=[
            ChunkResponse(
                paragraph=hit.chunk.paragraph,
                citation=hit.chunk.citation,
                chapter=hit.chunk.chapter,
                section=hit.chunk.section,
                heading=hit.chunk.heading,
                text=hit.chunk.text,
                distance=round(hit.distance, 4),
                cosine=round(hit.cosine, 4),
                keyword_overlap=round(hit.lexical, 4),
                supports_answer=hit.supports_answer,
            )
            for hit in hits
        ],
    )
