"""Embedding bake-off: which provider/model retrieves the right docs page best?

Metric (document level): a question is a hit@k if any of the top-k retrieved chunks
comes from one of its expected source pages. MRR uses the rank of the first such chunk.

Run from backend/:  .venv\\Scripts\\python scripts\\bakeoff_embeddings.py [--models a,b]
Embeddings are cached in data/embeddings/, so reruns cost no API quota.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import settings  # noqa: E402
from app.embeddings.gemini import GeminiEmbedder  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CHUNKS = REPO / "data" / "chunks.jsonl"
QUESTIONS = REPO / "eval" / "questions.jsonl"
CACHE_DIR = REPO / "data" / "embeddings"
RESULTS = REPO / "eval" / "results" / "embedding_bakeoff.json"
KS = (1, 3, 5, 10)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def embed_chunks_cached(embedder, chunks: list[dict]) -> tuple[np.ndarray, float, int]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / (embedder.name.replace("/", "_").replace("@", "_") + ".jsonl")
    cache: dict[str, list[float]] = {}
    if cache_file.exists():
        for row in load_jsonl(cache_file):
            cache[row["h"]] = row["v"]
    todo = [c for c in chunks if c["content_hash"] not in cache]
    t0 = time.time()
    if todo:
        print(f"  embedding {len(todo)} chunks ({len(chunks) - len(todo)} cached)...", flush=True)
        step = embedder.batch_size
        for i in range(0, len(todo), step):
            batch = todo[i : i + step]
            vectors = embedder.embed_documents([c["text"] for c in batch])
            # Persist after every batch so a quota error never loses finished work.
            with cache_file.open("a", encoding="utf-8") as f:
                for c, v in zip(batch, vectors):
                    cache[c["content_hash"]] = v
                    f.write(json.dumps({"h": c["content_hash"], "v": v}) + "\n")
            print(f"    saved {len(cache)}/{len(chunks)}", flush=True)
    elapsed = time.time() - t0
    return np.array([cache[c["content_hash"]] for c in chunks], dtype=np.float32), elapsed, len(todo)


def evaluate(embedder, chunks: list[dict], questions: list[dict]) -> dict:
    matrix, embed_secs, n_new = embed_chunks_cached(embedder, chunks)
    sources = [c["source"] for c in chunks]
    hits = {k: 0 for k in KS}
    rr_total = 0.0
    misses: list[dict] = []
    q_secs = 0.0
    for q in questions:
        t0 = time.time()
        qv = np.array(embedder.embed_query(q["question"]), dtype=np.float32)
        q_secs += time.time() - t0
        order = np.argsort(-(matrix @ qv))[: max(KS)]
        expected = set(q["expected_sources"])
        rank = next((i + 1 for i, idx in enumerate(order) if sources[idx] in expected), None)
        for k in KS:
            hits[k] += bool(rank and rank <= k)
        rr_total += 1.0 / rank if rank and rank <= max(KS) else 0.0
        if not rank or rank > 5:
            misses.append({"id": q["id"], "question": q["question"], "rank": rank,
                           "top3": [sources[i] for i in order[:3]]})
    n = len(questions)
    return {
        "model": embedder.name,
        **{f"hit@{k}": round(hits[k] / n, 3) for k in KS},
        "mrr@10": round(rr_total / n, 3),
        "embed_corpus_secs": round(embed_secs, 1) if n_new else None,
        "avg_query_ms": round(q_secs / n * 1000),
        "misses_beyond_top5": misses,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gemini-embedding-001,gemini-embedding-2")
    ap.add_argument("--dims", type=int, default=768)
    args = ap.parse_args()

    chunks, questions = load_jsonl(CHUNKS), load_jsonl(QUESTIONS)
    print(f"{len(chunks)} chunks, {len(questions)} questions")
    results = []
    for model in args.models.split(","):
        print(f"\n{model}")
        embedder = GeminiEmbedder(model, settings.embedding_api_key, dims=args.dims)
        try:
            results.append(evaluate(embedder, chunks, questions))
        except Exception as exc:  # quota etc.: keep finished work, move to the next model
            print(f"  SKIPPED {model}: {type(exc).__name__}: {exc}")

    if not results:
        print("no model finished; rerun later (cached vectors are kept)")
        return 1
    print("\n" + "=" * 78)
    print(f"{'model':38} " + " ".join(f"hit@{k:<3}" for k in KS) + "  mrr@10  q_ms")
    for r in results:
        print(f"{r['model']:38} " + " ".join(f"{r[f'hit@{k}']:<6.2f}" for k in KS)
              + f"  {r['mrr@10']:<6.3f}  {r['avg_query_ms']}")
    for r in results:
        if r["misses_beyond_top5"]:
            print(f"\nmisses (not in top 5) for {r['model']}:")
            for m in r["misses_beyond_top5"]:
                print(f"  {m['id']} rank={m['rank']} | {m['question']} | got {m['top3']}")

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps({"n_questions": len(questions), "results": results}, indent=2),
                       encoding="utf-8")
    print(f"\nsaved {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

