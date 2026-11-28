import psycopg
from fastapi import FastAPI, HTTPException

from app.config import settings

app = FastAPI(title="docs-rag-mcp")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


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
        # Type only: exception text can contain connection details.
        raise HTTPException(status_code=503, detail=f"db error: {type(exc).__name__}")
    return {"status": "ok", "pgvector": ext[0] if ext else None}
