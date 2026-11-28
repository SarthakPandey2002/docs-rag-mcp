"""Check the database connection and enable pgvector.

Run from backend/:  .venv\Scripts\python scripts\check_db.py
"""
import sys
from pathlib import Path

import psycopg
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore")
    database_url: str = ""


def main() -> int:
    url = Settings().database_url
    if not url:
        print(f"DATABASE_URL is empty. Fill it in {ENV_FILE}")
        return 1
    try:
        with psycopg.connect(url, connect_timeout=15) as conn:
            conn.execute("create extension if not exists vector")
            version = conn.execute("select version()").fetchone()[0]
            ext = conn.execute(
                "select extversion from pg_extension where extname = 'vector'"
            ).fetchone()
            print("connected:", version.split(",")[0])
            print("pgvector:", ext[0] if ext else "NOT installed")
    except Exception as exc:
        # Never print the exception text: it can contain parts of the URL (password).
        print(f"connection failed: {type(exc).__name__}")
        text = str(exc).lower()
        if "resolve host" in text or "getaddrinfo" in text:
            print("hint: host not found. Check the password has no @ # / ? : % characters, "
                  "or fix your DNS (1.1.1.1 / 8.8.8.8).")
        elif "password authentication" in text:
            print("hint: wrong password or username.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
