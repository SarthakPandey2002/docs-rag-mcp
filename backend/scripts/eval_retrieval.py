"""Evaluate retrieval modes (vector, keyword, hybrid) against the question sets.

A question is a hit@k if any of the top-k chunks comes from an expected source page.
Query embeddings are cached in data/embeddings/, so reruns cost no API quota.

Run from backend/:  .venv\\Scripts\\python scripts\\eval_retrieval.py [--misses]
"""
import argparse
import json
import sys
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import settings  # noqa: E402
from app.embeddings.gemini import GeminiEmbedder  # noqa: E402
from app.retrieval.bm25 import BM25Index  # noqa: E402
from app.retrieval.search import keyword_search, rrf_fuse, vector_search  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SETS = {"easy": REPO / "eval" / "questions.jsonl", "hard": REPO / "eval" / "questions_hard.jsonl"}
RESULTS = REPO / "eval" / "results" / "retrieval_modes.json"
KS = (1, 3, 5, 10)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def query_vectors(embedder, questions: list[str]) -> dict[str, list[float]]:
    path = REPO / "data" / "embeddings" / ("queries_" + embedder.name.replace("/", "_").replace("@", "_") + ".json")
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for q in questions:
        if q not in cache:
            cache[q] = embedder.embed_query(q)
            path.write_text(json.dumps(cache), encoding="utf-8")  # persist as we go
    return cache


def score(rank_lists: dict[str, list[str]], questions: list[dict]) -> dict:
    n = len(questions)
    out = {}
    for mode, per_q in rank_lists.items():
        hits = {k: 0 for k in KS}
        rr = 0.0
        for q, sources in zip(questions, per_q):
            expected = set(q["expected_sources"])
            rank = next((i + 1 for i, s in enumerate(sources) if s in expected), None)
            for k in KS:
                hits[k] += bool(rank and rank <= k)
            rr += 1 / rank if rank else 0.0
        out[mode] = {**{f"hit@{k}": round(hits[k] / n, 3) for k in KS}, "mrr@10": round(rr / n, 3)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-embedding-2")
    ap.add_argument("--misses", action="store_true", help="list questions not found in top 3")
    args = ap.parse_args()

    embedder = GeminiEmbedder(args.model, settings.embedding_api_key, dims=768)
    report: dict = {"embedding_model": embedder.name}
    with psycopg.connect(settings.database_url, connect_timeout=15) as conn:
        stored = {r[0] for r in conn.execute("select distinct embedding_model from chunks")}
        if stored != {embedder.name}:
            print(f"index was built with {stored}, but querying with {embedder.name}")
            return 1
        bm25 = BM25Index.from_db(conn)
        for set_name, path in SETS.items():
            questions = load_jsonl(path)
            vecs = query_vectors(embedder, [q["question"] for q in questions])
            modes = ("vector", "fts", "bm25", "hybrid_fts", "hybrid_bm25")
            ranks: dict[str, list[list[str]]] = {m: [] for m in modes}
            for q in questions:
                text, vec = q["question"], vecs[q["question"]]
                v = vector_search(conn, vec, 30)
                f = keyword_search(conn, text, 30)
                b = bm25.search(text, 30)
                ranks["vector"].append([h.source for h in v[:10]])
                ranks["fts"].append([h.source for h in f[:10]])
                ranks["bm25"].append([h.source for h in b[:10]])
                ranks["hybrid_fts"].append([h.source for h in rrf_fuse([v, f], 10)])
                ranks["hybrid_bm25"].append([h.source for h in rrf_fuse([v, b], 10)])
            result = score(ranks, questions)
            report[set_name] = {"n": len(questions), **result}
            print(f"\n{set_name} set ({len(questions)} questions)")
            print(f"  {'mode':12} " + " ".join(f"hit@{k:<3}" for k in KS) + "  mrr@10")
            for mode, m in result.items():
                print(f"  {mode:12} " + " ".join(f"{m[f'hit@{k}']:<7.2f}" for k in KS) + f" {m['mrr@10']:.3f}")
            if args.misses:
                for i, q in enumerate(questions):
                    for mode in modes:
                        top3 = ranks[mode][i][:3]
                        if not set(top3) & set(q["expected_sources"]):
                            print(f"  MISS [{mode}] {q['id']} {q['question'][:60]!r} -> {top3}")
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nsaved {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

