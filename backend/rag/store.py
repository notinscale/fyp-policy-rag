"""Build and query a FAISS index of Policy Address paragraphs."""

from __future__ import annotations

import json
import math
import re
import warnings
from dataclasses import dataclass

from langchain_core.documents import Document

from backend.rag.chunking import PolicyChunk, load_policy_chunks
from backend.rag.config import INDEX_DIR
from backend.rag.embeddings import (
    build_embeddings,
    index_signature,
    resolve_provider,
)

warnings.filterwarnings(
    "ignore",
    message=r"`langchain-community` is being sunset.*",
    category=DeprecationWarning,
)

STOPWORDS = {
    "about",
    "address",
    "after",
    "also",
    "been",
    "being",
    "between",
    "beyond",
    "could",
    "does",
    "doing",
    "done",
    "explain",
    "from",
    "government",
    "have",
    "hong",
    "into",
    "kong",
    "many",
    "more",
    "paragraph",
    "paragraphs",
    "policy",
    "should",
    "such",
    "tell",
    "than",
    "that",
    "their",
    "them",
    "there",
    "these",
    "they",
    "this",
    "those",
    "under",
    "were",
    "what",
    "when",
    "where",
    "which",
    "will",
    "with",
    "would",
    "year",
    "years",
    "your",
}

_INDEX = None


@dataclass(frozen=True)
class Hit:
    chunk: PolicyChunk
    distance: float
    cosine: float
    lexical: float
    supports_answer: bool


def content_terms(query: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", query.lower())
    terms: list[str] = []
    for token in tokens:
        if len(token) < 4 or token in STOPWORDS or token.isdigit():
            continue
        if token not in terms:
            terms.append(token)
    return terms


def mentioned_paragraphs(query: str) -> list[int]:
    numbers: list[int] = []
    for start, end in re.findall(
        r"\bparagraphs?\s+(\d{1,3})\s*(?:-|to)\s*(\d{1,3})\b",
        query,
        flags=re.IGNORECASE,
    ):
        lo, hi = int(start), int(end)
        if lo > hi:
            lo, hi = hi, lo
        # A named range is included, but not a request that spans the whole address.
        numbers.extend(range(lo, min(hi, lo + 7) + 1))
    for number in re.findall(r"\bparagraphs?\s+(\d{1,3})\b", query, flags=re.IGNORECASE):
        numbers.append(int(number))
    unique = []
    for number in numbers:
        if 1 <= number <= 449 and number not in unique:
            unique.append(number)
    return unique


def _haystack(chunk: PolicyChunk) -> str:
    return f"{chunk.chapter} {chunk.section} {chunk.heading} {chunk.text}".lower()


def _stem(token: str) -> str:
    """Light suffix normaliser so inflections match (e.g. extended/extend, placed/place)."""
    if len(token) <= 4:
        return token
    if token.endswith("ies") and len(token) > 5:
        return token[:-3] + "y"
    for suffix in ("ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            stem = token[: -len(suffix)]
            if suffix in ("ing", "ed") and len(stem) >= 4 and stem[-1] == stem[-2]:
                stem = stem[:-1]
            if stem.endswith("e") and len(stem) >= 4:
                return stem[:-1]
            return stem
    if token.endswith("e") and len(token) >= 5:
        return token[:-1]
    return token


def _haystack_stems(chunk: PolicyChunk) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", _haystack(chunk))
    stems = set(tokens)
    for token in tokens:
        stems.add(_stem(token))
    return stems


def _matched_terms(terms: list[str], chunk: PolicyChunk) -> list[str]:
    if not terms:
        return []
    stems = _haystack_stems(chunk)
    return [term for term in terms if term in stems or _stem(term) in stems]


def _query_bigrams(query: str) -> list[str]:
    tokens = [
        token
        for token in re.findall(r"[a-z0-9]+", query.lower())
        if len(token) >= 2 and token not in {"the", "of", "for", "and", "to", "in", "a", "an", "on", "is", "are", "was", "were", "will", "what", "how", "where", "when", "does", "did"}
    ]
    return [f"{left} {right}" for left, right in zip(tokens, tokens[1:])]


def _phrase_bonus(bigrams: list[str], chunk: PolicyChunk) -> float:
    if not bigrams:
        return 0.0
    haystack = re.sub(r"\s+", " ", _haystack(chunk))
    hits = sum(1 for bg in bigrams if bg in haystack)
    return 0.25 * (hits / len(bigrams))


def _lexical_recall(terms: list[str], chunk: PolicyChunk) -> float:
    if not terms:
        return 0.0
    return len(_matched_terms(terms, chunk)) / len(terms)


def _idf(document_frequency: int, total: int) -> float:
    return math.log((total + 1) / (document_frequency + 1)) + 1.0


def _support_share(terms: list[str], matched: list[str], frequencies: dict[str, int], total: int) -> float:
    """Share of the question's wording found in one paragraph, rare words first.

    A common word such as "capital" cannot by itself support an answer when
    the question also asks about something the corpus never mentions.
    """
    if not terms:
        return 0.0
    weight = {term: _idf(frequencies.get(term, 0), total) for term in terms}
    total_weight = sum(weight.values()) or 1.0
    return sum(weight[term] for term in matched) / total_weight


def _manifest(provider: str) -> dict:
    return {
        **index_signature(provider),
        "paragraphs": 449,
        "source": "data/2026-policy-address.pdf",
    }


def _manifest_path():
    return INDEX_DIR / "manifest.json"


def build_index(provider: str | None = None, force: bool = False):
    """Create the on-disk FAISS index, reusing it when the manifest matches."""
    global _INDEX
    from langchain_community.vectorstores import FAISS

    provider = provider or resolve_provider()
    manifest = _manifest(provider)
    faiss_file = INDEX_DIR / "index.faiss"
    if (
        not force
        and faiss_file.is_file()
        and _manifest_path().is_file()
        and json.loads(_manifest_path().read_text()) == manifest
    ):
        if _INDEX is not None and _INDEX[0] == provider:
            return _INDEX[1]
        embeddings = build_embeddings(provider)
        store = FAISS.load_local(
            str(INDEX_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
            normalize_L2=True,
        )
        _INDEX = (provider, store)
        return store

    chunks = load_policy_chunks()
    embeddings = build_embeddings(provider)
    documents = [
        Document(
            page_content=chunk.embed_text(),
            metadata={
                "paragraph": chunk.paragraph,
                "citation": chunk.citation,
                "chapter": chunk.chapter,
                "section": chunk.section,
                "heading": chunk.heading,
                "text": chunk.text,
            },
        )
        for chunk in chunks
    ]
    store = FAISS.from_documents(documents, embeddings, normalize_L2=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    store.save_local(str(INDEX_DIR))
    _manifest_path().write_text(json.dumps(manifest, indent=2) + "\n")
    _INDEX = (provider, store)
    return store


def _chunk_from_document(document: Document) -> PolicyChunk:
    meta = document.metadata
    return PolicyChunk(
        paragraph=int(meta["paragraph"]),
        text=str(meta["text"]),
        chapter=str(meta.get("chapter") or ""),
        section=str(meta.get("section") or ""),
        heading=str(meta.get("heading") or ""),
    )


def retrieve(query: str, k: int = 4, rebuild: bool = False) -> list[Hit]:
    """Return the top-k paragraphs for a query.

    FAISS supplies distances. Keyword overlap re-ranks those neighbours so a
    direct phrase such as "Study in Hong Kong" is not lost when the local
    hashing embeddings under-rank it, and so an unrelated question can be refused.
    """
    query = query.strip()
    if not query:
        raise ValueError("Query is empty.")
    k = max(1, min(int(k), 8))
    provider = resolve_provider()
    store = build_index(provider, force=rebuild)
    terms = content_terms(query)
    requested = mentioned_paragraphs(query)
    total = store.index.ntotal
    neighbours = store.similarity_search_with_score(query, k=total)

    hits: list[Hit] = []
    seen: set[int] = set()
    for document, distance in neighbours:
        chunk = _chunk_from_document(document)
        seen.add(chunk.paragraph)
        distance_value = float(distance)
        cosine = max(0.0, min(1.0, 1.0 - distance_value / 2.0))
        lexical = _lexical_recall(terms, chunk)
        hits.append(
            Hit(
                chunk=chunk,
                distance=distance_value,
                cosine=cosine,
                lexical=lexical,
                supports_answer=False,
            )
        )

    # A named paragraph may sit outside the vector ranking. Pull it from the
    # docstore if the search did not already return it.
    if any(number not in seen for number in requested):
        for doc_id in store.index_to_docstore_id.values():
            document = store.docstore.search(doc_id)
            chunk = _chunk_from_document(document)
            if chunk.paragraph in requested and chunk.paragraph not in seen:
                lexical = _lexical_recall(terms, chunk)
                hits.append(
                    Hit(
                        chunk=chunk,
                        distance=99.0,
                        cosine=0.0,
                        lexical=lexical,
                        supports_answer=False,
                    )
                )
                seen.add(chunk.paragraph)

    frequencies = {term: 0 for term in terms}
    for hit in hits:
        for term in _matched_terms(terms, hit.chunk):
            frequencies[term] += 1
    total_chunks = len(hits) or 1

    def _share(hit: Hit) -> float:
        return _support_share(
            terms,
            _matched_terms(terms, hit.chunk),
            frequencies,
            total_chunks,
        )

    bigrams = _query_bigrams(query)
    hits.sort(
        key=lambda hit: (
            _share(hit) + hit.cosine + _phrase_bonus(bigrams, hit.chunk),
            hit.lexical,
            hit.cosine,
        ),
        reverse=True,
    )
    chosen = hits[:k]
    for number in requested:
        if number not in {hit.chunk.paragraph for hit in chosen}:
            match = next(hit for hit in hits if hit.chunk.paragraph == number)
            chosen.append(match)

    supported_numbers = set()
    if terms:
        # Rare words count more than words that appear throughout the address.
        # A word that occurs in only a handful of paragraphs has to be present;
        # matching "study" and "establish" is not enough to answer a question
        # about the "Study in Hong Kong" brand.
        distinctive = [term for term in terms if frequencies.get(term, 0) <= 15]

        def _supports(hit: Hit) -> bool:
            matched = _matched_terms(terms, hit.chunk)
            if _share(hit) < 0.6:
                return False
            return all(term in matched for term in distinctive)

        supported_numbers = {hit.chunk.paragraph for hit in chosen if _supports(hit)}
    elif requested:
        supported_numbers = set(requested)

    # Dense API embeddings (Gemini or HKBU) can match a paraphrase that shares
    # no content word. The local hashing fallback cannot, so cosine alone is
    # not treated as support. 0.42 should be recalibrated per provider via evaluate.py.
    if (
        not supported_numbers
        and provider in {"gemini", "hkbu"}
        and chosen
        and chosen[0].cosine >= 0.42
    ):
        supported_numbers = {
            hit.chunk.paragraph for hit in chosen if hit.cosine >= 0.42
        }

    return [
        Hit(
            chunk=hit.chunk,
            distance=hit.distance,
            cosine=hit.cosine,
            lexical=hit.lexical,
            supports_answer=hit.chunk.paragraph in supported_numbers,
        )
        for hit in chosen
    ]
