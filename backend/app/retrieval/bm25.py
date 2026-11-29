"""In-process BM25 keyword search.

Why not Postgres full-text search: ts_rank has no IDF weighting, so a rare identifier like
`WebSocketDisconnect` counts no more than a common word like "exception". The corpus is tiny
(~1k chunks, a few MB), so an in-memory BM25 index is cheap and ranks far better.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import psycopg

from app.retrieval.search import Hit

K1 = 1.5
B = 0.75

_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_PART_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it its of on or so that the "
    "this to was what when where which who why will with you your my me should would could "
    "also then than into out use using used".split()
)


def _stem(tok: str) -> str:
    # Minimal plural handling so "parameters" matches "parameter".
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    """Lowercased tokens. Identifiers are kept whole AND split (snake_case, camelCase)."""
    tokens: list[str] = []
    for word in _WORD_RE.findall(text):
        parts = _PART_RE.findall(word.replace("_", " "))
        if len(parts) > 1:
            tokens.append(word.lower())
        tokens.extend(p.lower() for p in parts)
    return [_stem(t) for t in tokens if len(t) > 1 and t not in STOPWORDS]


class BM25Index:
    def __init__(self, docs: list[Hit]):
        self.docs = docs
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, doc in enumerate(docs):
            counts = Counter(tokenize(doc.content))
            self.doc_len.append(sum(counts.values()))
            for term, tf in counts.items():
                self.postings[term].append((i, tf))
        self.avg_len = sum(self.doc_len) / max(1, len(docs))
        n = len(docs)
        self.idf = {
            t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()
        }

    @classmethod
    def from_db(cls, conn: psycopg.Connection) -> "BM25Index":
        rows = conn.execute(
            "select id, source, url, heading_path, content from chunks order by id"
        ).fetchall()
        return cls([Hit(r[0], r[1], r[2], list(r[3]), r[4], 0.0) for r in rows])

    def search(self, query: str, k: int = 10) -> list[Hit]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc_idx, tf in self.postings[term]:
                norm = K1 * (1 - B + B * self.doc_len[doc_idx] / self.avg_len)
                scores[doc_idx] += idf * tf * (K1 + 1) / (tf + norm)
        top = sorted(scores, key=scores.get, reverse=True)[:k]
        return [Hit(**{**self.docs[i].__dict__, "score": scores[i]}) for i in top]
