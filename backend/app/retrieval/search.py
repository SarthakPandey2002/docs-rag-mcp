"""Vector, keyword and hybrid (reciprocal rank fusion) search over the chunks table."""

from __future__ import annotations

from dataclasses import dataclass

import psycopg

RRF_K = 60  # standard constant from the original reciprocal rank fusion paper

_COLS = "id, source, url, heading_path, content"

VECTOR_SQL = f"""
select {_COLS}, 1 - (embedding <=> %(v)s::vector) as score
from chunks
order by embedding <=> %(v)s::vector
limit %(k)s
"""

# websearch_to_tsquery ANDs every word, which is too strict for natural-language questions.
# Swap the ANDs for ORs and let ts_rank_cd sort out the best matches.
KEYWORD_SQL = f"""
with q as (
    select replace(websearch_to_tsquery('english', %(q)s)::text, ' & ', ' | ')::tsquery as query
)
select {_COLS}, ts_rank_cd(tsv, q.query) as score
from chunks, q
where tsv @@ q.query
order by score desc
limit %(k)s
"""


@dataclass
class Hit:
    id: str
    source: str
    url: str
    heading_path: list[str]
    content: str
    score: float


def _to_hits(rows) -> list[Hit]:
    return [Hit(r[0], r[1], r[2], list(r[3]), r[4], float(r[5])) for r in rows]


def to_vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in vec) + "]"


def vector_search(conn: psycopg.Connection, query_vec: list[float], k: int = 10) -> list[Hit]:
    return _to_hits(conn.execute(VECTOR_SQL, {"v": to_vector_literal(query_vec), "k": k}).fetchall())


def keyword_search(conn: psycopg.Connection, query: str, k: int = 10) -> list[Hit]:
    return _to_hits(conn.execute(KEYWORD_SQL, {"q": query, "k": k}).fetchall())


def rrf_fuse(rankings: list[list[Hit]], k: int = 10) -> list[Hit]:
    """Reciprocal rank fusion: score = sum over lists of 1 / (RRF_K + rank)."""
    scores: dict[str, float] = {}
    by_id: dict[str, Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.id] = scores.get(hit.id, 0.0) + 1.0 / (RRF_K + rank)
            by_id.setdefault(hit.id, hit)
    fused = sorted(scores, key=scores.get, reverse=True)[:k]
    return [Hit(**{**by_id[i].__dict__, "score": scores[i]}) for i in fused]


def hybrid_search(
    conn: psycopg.Connection, query: str, query_vec: list[float], k: int = 10, pool: int = 30
) -> list[Hit]:
    return rrf_fuse([vector_search(conn, query_vec, pool), keyword_search(conn, query, pool)], k)
