import psycopg
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings

app = FastAPI(title="docs-rag-mcp")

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


def _url_shape(url: str) -> dict:
    return {
        "length": len(url),
        "scheme_ok": url.startswith(("postgresql://", "postgres://")),
        "at_signs": url.count("@"),
        "has_quote_or_space": any(c in url for c in "\"' \t\r\n"),
        "port": url.rsplit(":", 1)[-1].split("/")[0] if ":" in url else None,
    }


@app.get("/health/db")
def health_db() -> dict:
    if not settings.database_url:
        raise HTTPException(status_code=503, detail="DATABASE_URL is not set")
    try:
        with psycopg.connect(settings.database_url, connect_timeout=10) as conn:
            ext = conn.execute(
                "select extversion from pg_extension where extname = 'vector'"
            ).fetchone()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "error": type(exc).__name__,
                "reason": _classify(exc),
                "url_shape": _url_shape(settings.database_url),
            },
        )
    return {"status": "ok", "pgvector": ext[0] if ext else None}

