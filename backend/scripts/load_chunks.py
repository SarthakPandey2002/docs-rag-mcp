"""Create the schema and load chunks + cached embeddings into Postgres.

Idempotent: reruns update changed chunks and delete chunks that no longer exist.
Run from backend/:  .venv\\Scripts\\python scripts\\load_chunks.py [--model gemini-embedding-2]
"""
import argparse
import json
import sys
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import settings  # noqa: E402
from app.retrieval.search import to_vector_literal  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SCHEMA = Path(__file__).resolve().parents[1] / "app" / "db" / "schema.sql"

UPSERT = """
insert into chunks (id, source, url, heading_path, content, content_hash, has_code, position, embedding, embedding_model)
values (%(id)s, %(source)s, %(url)s, %(heading_path)s, %(content)s, %(content_hash)s, %(has_code)s, %(position)s,
        %(embedding)s::vector, %(embedding_model)s)
on conflict (id) do update set
    source = excluded.source, url = excluded.url, heading_path = excluded.heading_path,
    content = excluded.content, content_hash = excluded.content_hash, has_code = excluded.has_code,
    position = excluded.position,
    embedding = excluded.embedding, embedding_model = excluded.embedding_model
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-embedding-2")
    ap.add_argument("--dims", type=int, default=768)
    args = ap.parse_args()
    model_name = f"gemini/{args.model}@{args.dims}"

    chunks = [json.loads(l) for l in (REPO / "data" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    cache_file = REPO / "data" / "embeddings" / (model_name.replace("/", "_").replace("@", "_") + ".jsonl")
    vectors = {}
    for line in cache_file.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        vectors[row["h"]] = row["v"]
    missing = [c["id"] for c in chunks if c["content_hash"] not in vectors]
    if missing:
        print(f"{len(missing)} chunks have no cached embedding for {model_name}; run the bake-off first")
        return 1

    seen: dict[str, int] = {}
    positions = []
    for c in chunks:  # chunks.jsonl is written in page order, so a running count per page is the position
        positions.append(seen.get(c["source"], 0))
        seen[c["source"]] = positions[-1] + 1
    rows = [
        {"position": positions[i], "id": c["id"], "source": c["source"], "url": c["url"], "heading_path": c["heading_path"],
         "content": c["text"], "content_hash": c["content_hash"], "has_code": c["has_code"],
         "embedding": to_vector_literal(vectors[c["content_hash"]]), "embedding_model": model_name}
        for i, c in enumerate(chunks)
    ]
    with psycopg.connect(settings.database_url, connect_timeout=15) as conn:
        conn.execute(SCHEMA.read_text(encoding="utf-8"))
        with conn.cursor() as cur:
            cur.executemany(UPSERT, rows)
        deleted = conn.execute("delete from chunks where id <> all(%s)", ([c["id"] for c in chunks],)).rowcount
        total = conn.execute("select count(*), count(distinct embedding_model) from chunks").fetchone()
        size = conn.execute("select pg_size_pretty(pg_total_relation_size('chunks'))").fetchone()[0]
    print(f"loaded {len(rows)} chunks; deleted stale: {deleted}; table rows: {total[0]}; "
          f"embedding models in table: {total[1]}; table size: {size}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

