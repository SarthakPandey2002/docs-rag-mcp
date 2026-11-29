"""MCP server exposing the docs index to AI tools (Claude Code, Cursor, ...).

Two retrieval tools, no LLM inside: the calling model reads the passages and answers itself,
so MCP use costs zero Groq tokens and one embedding request per search.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import Any

import psycopg
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from psycopg_pool import ConnectionPool

from app.cache import TTLCache
from app.embeddings.base import Embedder, EmbeddingError
from app.ratelimit import RateLimiter
from app.retrieval.search import vector_search

SNIPPET_CHARS = 1500
MAX_RESULTS = 8
MAX_PAGE_CHARS = 24000
PAGE_PATH_RE = re.compile(r"^[A-Za-z0-9_\-./]{1,200}$")

INSTRUCTIONS = (
    "Search the official FastAPI documentation. Use search_fastapi_docs for a question or topic, "
    "then get_docs_page to read a whole page in order. Cite the returned URLs when you answer."
)

mcp = MCPServer("fastapi-docs", instructions=INSTRUCTIONS)


@dataclass
class Deps:
    pool: ConnectionPool | None = None
    embedder: Embedder | None = None
    # One shared budget for all MCP searches: protects the free embedding quota (~1,000/day).
    limiter: RateLimiter = RateLimiter(per_ip_per_minute=20, global_per_day=250)
    cache: TTLCache = TTLCache(max_items=300, ttl_seconds=6 * 3600)


deps = Deps()


def _search_sync(query: str, limit: int) -> list[dict[str, Any]]:
    assert deps.pool and deps.embedder
    vec = deps.embedder.embed_query(query)
    with deps.pool.connection() as conn:
        hits = vector_search(conn, vec, limit)
    return [
        {
            "title": " > ".join(h.heading_path),
            "url": h.url,
            "page": h.source,
            "score": round(h.score, 3),
            "content": h.content[:SNIPPET_CHARS],
        }
        for h in hits
    ]


@mcp.tool()
async def search_fastapi_docs(query: str, limit: int = 5) -> list[dict[str, Any]]:
    """Semantic search over the FastAPI documentation (including its code examples).

    Returns the best-matching passages, each with a title, a citable URL, the docs page
    path and the passage text. Phrase the query as a question or topic, e.g.
    "How do I run code on startup and shutdown?".
    """
    query = query.strip()
    if not 3 <= len(query) <= 300:
        raise ValueError("query must be between 3 and 300 characters")
    limit = max(1, min(int(limit), MAX_RESULTS))
    key = f"{limit}|{' '.join(query.lower().split())}"
    cached = deps.cache.get(key)
    if cached is not None:
        return cached
    if not (deps.pool and deps.embedder):
        raise RuntimeError("search is not configured on this server")
    if deps.limiter.check("mcp"):
        raise RuntimeError("search rate limit reached, try again in a minute")
    try:
        results = await asyncio.to_thread(_search_sync, query, limit)
    except EmbeddingError:
        raise RuntimeError("embedding service is busy, try again shortly") from None
    deps.cache.put(key, results)
    return results


def _page_sync(path: str) -> dict[str, Any] | None:
    assert deps.pool
    with deps.pool.connection() as conn:
        rows = conn.execute(
            "select content, url from chunks where source = %s order by position", (path,)
        ).fetchall()
    if not rows:
        return None
    text = "\n\n".join(r[0] for r in rows)
    return {
        "page": path,
        "url": rows[0][1].split("#")[0],
        "content": text[:MAX_PAGE_CHARS],
        "truncated": len(text) > MAX_PAGE_CHARS,
    }


def _normalize_page_path(raw: str) -> str:
    path = raw.strip()
    path = re.sub(r"^https?://fastapi\.tiangolo\.com/?", "", path).split("#")[0].strip("/")
    if not path:
        path = "index"
    return path if path.endswith(".md") else f"{path}.md"


@mcp.tool()
async def get_docs_page(path: str) -> dict[str, Any]:
    """Read a whole FastAPI docs page in order.

    `path` is a page returned by search_fastapi_docs (for example "tutorial/cors.md"), or a
    docs URL such as https://fastapi.tiangolo.com/tutorial/cors/.
    """
    if not deps.pool:
        raise RuntimeError("search is not configured on this server")
    normalized = _normalize_page_path(path)
    if not PAGE_PATH_RE.match(normalized) or ".." in normalized:
        raise ValueError("invalid page path")
    page = await asyncio.to_thread(_page_sync, normalized)
    if page is None:
        raise ValueError(f"no such docs page: {normalized}. Use search_fastapi_docs to find pages")
    return page


def build_mcp_app():
    """ASGI app serving MCP over streamable HTTP at /mcp.

    Stateless + JSON responses: no sticky sessions, survives Render restarts. DNS-rebinding
    protection is for servers on someone's localhost; this one is public, read-only and holds
    no credentials or cookies, so it is switched off.
    """
    return mcp.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
