"""Question -> cited answer, or an honest refusal.

Pipeline: embed query -> vector search -> similarity gate -> LLM answers from numbered
sources only -> citation check. Two refusal layers: a cheap similarity cutoff for clearly
unrelated questions, and the model's own NOT_IN_DOCS verdict for near-misses.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import psycopg

from app.embeddings.base import Embedder
from app.llm.groq import GroqClient
from app.retrieval.search import Hit, vector_search

ABSTAIN_THRESHOLD = 0.64  # calibrated on 12 out-of-scope questions (scripts/calibrate_abstention.py)
TOP_K = 5
MAX_SOURCE_CHARS = 3500
NOT_IN_DOCS = "NOT_IN_DOCS"

SYSTEM_PROMPT = f"""You answer questions about the FastAPI documentation using ONLY the numbered sources provided.

Rules:
- Base every statement on the sources. Do not use outside knowledge, even if you know the answer.
- Cite sources inline like [1] or [2][3] right after the statement they support.
- Include short code examples from the sources when they help, in fenced code blocks, and cite them.
- If the sources do not contain enough information to answer the question, reply with exactly: {NOT_IN_DOCS}
- Be concise. No preamble."""

_CITE_RE = re.compile(r"\[(\d+)\]")


@dataclass
class Citation:
    n: int
    title: str
    url: str
    source: str


@dataclass
class Answer:
    question: str
    answer: str
    abstained: bool
    reason: str  # answered | low_similarity | model_not_in_docs
    citations: list[Citation] = field(default_factory=list)
    retrieved: list[Citation] = field(default_factory=list)
    top_score: float = 0.0
    model: str = ""
    timings_ms: dict[str, int] = field(default_factory=dict)
    uncited: bool = False  # answered but cited nothing valid: treat as a quality failure


def _title(hit: Hit) -> str:
    return " > ".join(hit.heading_path)


def _context(hits: list[Hit]) -> str:
    blocks = []
    for n, h in enumerate(hits, start=1):
        blocks.append(f"[{n}] {_title(h)} ({h.url})\n{h.content[:MAX_SOURCE_CHARS]}")
    return "\n\n---\n\n".join(blocks)


def answer_question(
    conn: psycopg.Connection,
    embedder: Embedder,
    llm: GroqClient,
    question: str,
    k: int = TOP_K,
    threshold: float = ABSTAIN_THRESHOLD,
) -> Answer:
    t = time.perf_counter()
    qvec = embedder.embed_query(question)
    t_embed = time.perf_counter()
    hits = vector_search(conn, qvec, k)
    t_search = time.perf_counter()

    retrieved = [Citation(i, _title(h), h.url, h.source) for i, h in enumerate(hits, start=1)]
    top = hits[0].score if hits else 0.0
    timings = {
        "embed": int((t_embed - t) * 1000),
        "search": int((t_search - t_embed) * 1000),
    }

    if not hits or top < threshold:
        return Answer(question, "I couldn't find anything about that in the FastAPI docs.", True,
                      "low_similarity", retrieved=retrieved, top_score=top, timings_ms=timings)

    t0 = time.perf_counter()
    text = llm.chat(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Sources:\n\n{_context(hits)}\n\nQuestion: {question}"},
        ]
    )
    timings["llm"] = int((time.perf_counter() - t0) * 1000)
    timings["total"] = int((time.perf_counter() - t) * 1000)

    if text.strip().startswith(NOT_IN_DOCS):
        return Answer(question, "The FastAPI docs don't seem to cover this directly. "
                      "The closest pages are listed below.", True, "model_not_in_docs",
                      retrieved=retrieved, top_score=top, model=llm.last_model_used, timings_ms=timings)

    valid = {c.n: c for c in retrieved}
    order: list[int] = []
    for m in _CITE_RE.finditer(text):
        n = int(m.group(1))
        if n in valid and n not in order:
            order.append(n)
    # Remove markers that point at sources we never provided.
    text = _CITE_RE.sub(lambda m: m.group(0) if int(m.group(1)) in valid else "", text)
    return Answer(question, text, False, "answered", citations=[valid[n] for n in order],
                  retrieved=retrieved, top_score=top, model=llm.last_model_used,
                  timings_ms=timings, uncited=not order)
