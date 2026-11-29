from contextlib import asynccontextmanager

import psycopg
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field

from app import mcp_server
from app.cache import TTLCache
from app.config import settings
from app.embeddings.base import EmbeddingError
from app.embeddings.gemini import GeminiEmbedder
from app.llm.groq import GroqClient, LLMError
from app.rag.answer import answer_question
from app.websearch.tavily import TavilyClient
from app.ratelimit import RateLimiter

EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIMS = 768

# Built at import time: the session manager only exists after the HTTP app is created.
mcp_asgi = mcp_server.build_mcp_app()


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.limiter = RateLimiter()
    app.state.cache = TTLCache()
    app.state.pool = None
    app.state.embedder = None
    app.state.llm = None
    app.state.web = TavilyClient(settings.tavily_api_key) if settings.tavily_api_key else None
    if settings.database_url:
        pool = ConnectionPool(
            settings.database_url,
            min_size=0,
            max_size=4,
            open=False,
            check=ConnectionPool.check_connection,
            kwargs={"connect_timeout": 15},
        )
        pool.open()
        app.state.pool = pool
    if settings.embedding_api_key:
        app.state.embedder = GeminiEmbedder(EMBEDDING_MODEL, settings.embedding_api_key, dims=EMBEDDING_DIMS)
    if settings.groq_api_key:
        app.state.llm = GroqClient(
            settings.groq_api_key,
            settings.groq_model,
            settings.groq_fallback_model,
            settings.groq_fallback_model_2,
        )
    mcp_server.deps.pool = app.state.pool
    mcp_server.deps.embedder = app.state.embedder
    async with mcp_server.mcp.session_manager.run():
        yield
    if app.state.pool:
        app.state.pool.close()


app = FastAPI(title="docs-rag-mcp", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


def _classify(exc: Exception) -> str:
    """Short reason for a DB failure, without echoing any connection details."""
    text = str(exc).lower()
    if "resolve host" in text or "getaddrinfo" in text or "name or service" in text:
        return "dns_or_malformed_host"
    if "password authentication" in text:
        return "bad_password"
    if "tenant or user not found" in text:
        return "bad_pooler_username_or_project"
    if "timeout" in text or "timed out" in text:
        return "timeout"
    if "network is unreachable" in text or "cannot assign" in text:
        return "network_unreachable"
    if "ssl" in text:
        return "ssl"
    return "other"


@app.get("/health/db")
def health_db() -> dict:
    if not settings.database_url:
        raise HTTPException(status_code=503, detail="DATABASE_URL is not set")
    try:
        with psycopg.connect(settings.database_url, connect_timeout=10) as conn:
            ext = conn.execute("select extversion from pg_extension where extname = 'vector'").fetchone()
            n = conn.execute("select count(*) from chunks").fetchone()[0]
    except Exception as exc:
        raise HTTPException(
            status_code=503, detail={"error": type(exc).__name__, "reason": _classify(exc)}
        )
    return {"status": "ok", "pgvector": ext[0] if ext else None, "chunks": n}


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def _client_ip(request: Request) -> str:
    # Behind Render's proxy the first X-Forwarded-For entry is the caller. A client can spoof
    # it, which is why the global daily cap exists as a backstop.
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")


@app.post("/ask")
def ask(body: AskRequest, request: Request) -> dict:
    state = request.app.state
    if not (state.pool and state.embedder and state.llm):
        raise HTTPException(status_code=503, detail="service not configured")
    cache_key = " ".join(body.question.lower().split())
    cached = state.cache.get(cache_key)
    if cached is not None:
        return {**cached, "cached": True}
    limited = state.limiter.check(_client_ip(request))
    if limited:
        msg = (
            "Daily demo limit reached, try again tomorrow."
            if limited == "global"
            else "Too many requests, please wait a minute."
        )
        raise HTTPException(status_code=429, detail=msg)
    try:
        with state.pool.connection() as conn:
            a = answer_question(conn, state.embedder, state.llm, body.question.strip(), web=state.web)
    except (LLMError, EmbeddingError):
        raise HTTPException(
            status_code=503, detail="The language model or embedding service is busy. Try again shortly."
        )

    def cite(c) -> dict:
        return {"n": c.n, "title": c.title, "url": c.url}

    seen: set[str] = set()
    sources = []
    for c in a.citations:
        if c.url not in seen:
            seen.add(c.url)
            sources.append(cite(c))
    result = {
        "answer": a.answer,
        "abstained": a.abstained,
        "reason": a.reason,
        "source_type": a.source_type,
        "sources": sources,
        # Only suggest pages when the model judged a near-miss; for unrelated questions they are noise.
        # Shown for near-misses, and for answers that came back without a valid citation.
        "closest": [cite(c) for c in a.retrieved[:3]] if (a.reason == "model_not_in_docs" or a.uncited) else [],
        "uncited": a.uncited,
        "model": a.model,
        "timings_ms": a.timings_ms,
        "cached": False,
    }
    if not a.uncited:  # never cache an answer that failed the citation check
        state.cache.put(cache_key, result)
    return result


# MCP (streamable HTTP at /mcp). Mounted last so every route above takes priority.
app.mount("/", mcp_asgi)
