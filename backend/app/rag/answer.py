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
- Every paragraph and every bullet of explanation MUST end with a citation in plain square brackets, like [1] or [2][3]. Use only the source numbers you were given. Never use any other bracket style.
- Put a citation right after each code block too, on its own line, like: [1]
- Include short code examples from the sources when they help, in fenced code blocks.
- If the sources do not contain enough information to answer the question, reply with exactly: {NOT_IN_DOCS}
- Be concise. No preamble.

Example of the expected style:
You enable it by adding the middleware to the app [1].
- Origins are listed in `allow_origins` [2]."""

CITE_REMINDER = (
    "Your previous answer had no citations. Rewrite it using the same sources, ending every "
    "paragraph, bullet and code block with plain bracket citations like [1] or [2][3]."
)

_CITE_RE = re.compile(r"\[(\d+)\]")
_MULTI_CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)+)\]")
_FULLWIDTH_CITE_RE = re.compile(r"[【\[]\s*(\d+)\s*[】\]]")
_FENCE_SPLIT_RE = re.compile(r"(```.*?```)", re.S)


def normalize_citations(text: str) -> str:
    """Map [1, 2] and fullwidth variants onto the standard [1][2] form (outside code blocks)."""
    parts = _FENCE_SPLIT_RE.split(text)
    for i in range(0, len(parts), 2):  # even indexes are prose; odd indexes are code fences
        part = _MULTI_CITE_RE.sub(
            lambda m: "".join(f"[{n.strip()}]" for n in m.group(1).split(",")), parts[i]
        )
        parts[i] = _FULLWIDTH_CITE_RE.sub(lambda m: f"[{m.group(1)}]", part)
    return "".join(parts)


def extract_citations(text: str, valid: set[int]) -> tuple[str, list[int]]:
    """Return (text without invalid markers, valid citation numbers in order of appearance)."""
    order: list[int] = []
    parts = _FENCE_SPLIT_RE.split(text)
    for i in range(0, len(parts), 2):  # prose only: `[0]` inside code is not a citation
        def keep(m: re.Match) -> str:
            n = int(m.group(1))
            if n in valid:
                if n not in order:
                    order.append(n)
                return m.group(0)
            return ""
        parts[i] = _CITE_RE.sub(keep, parts[i])
    return "".join(parts), order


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
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Sources:\n\n{_context(hits)}\n\nQuestion: {question}\n\n"
            "Remember: end every paragraph, bullet and code block with a citation like [1].",
        },
    ]
    valid_numbers = {c.n for c in retrieved}
    text = normalize_citations(llm.chat(messages))
    cleaned, order = extract_citations(text, valid_numbers)
    retried = False
    if not order and not text.strip().startswith(NOT_IN_DOCS):
        # The model skipped citations: one corrective retry before giving up.
        retried = True
        messages += [{"role": "assistant", "content": text}, {"role": "user", "content": CITE_REMINDER}]
        text = normalize_citations(llm.chat(messages))
        cleaned, order = extract_citations(text, valid_numbers)
    timings["llm"] = int((time.perf_counter() - t0) * 1000)
    timings["total"] = int((time.perf_counter() - t) * 1000)
    timings["retried"] = int(retried)

    if text.strip().startswith(NOT_IN_DOCS):
        return Answer(question, "The FastAPI docs don't seem to cover this directly. "
                      "The closest pages are listed below.", True, "model_not_in_docs",
                      retrieved=retrieved, top_score=top, model=llm.last_model_used, timings_ms=timings)

    valid = {c.n: c for c in retrieved}
    text = cleaned  # markers pointing at sources we never provided are already removed
    return Answer(question, text, False, "answered", citations=[valid[n] for n in order],
                  retrieved=retrieved, top_score=top, model=llm.last_model_used,
                  timings_ms=timings, uncited=not order)
