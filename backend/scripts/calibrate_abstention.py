"""Compare top-1 similarity of in-scope vs out-of-scope questions to pick an abstention cutoff.

Run from backend/:  .venv\\Scripts\\python scripts\\calibrate_abstention.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import settings  # noqa: E402
from app.embeddings.gemini import GeminiEmbedder  # noqa: E402
from app.retrieval.search import vector_search  # noqa: E402
from scripts.eval_retrieval import load_jsonl, query_vectors  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def top_scores(conn, vecs: dict[str, list[float]], questions: list[dict]) -> list[float]:
    return [vector_search(conn, vecs[q["question"]], 1)[0].score for q in questions]


def describe(name: str, scores: list[float]) -> None:
    a = np.array(scores)
    print(f"{name:22} n={len(a):2}  min {a.min():.3f}  p10 {np.percentile(a, 10):.3f}  "
          f"median {np.median(a):.3f}  max {a.max():.3f}")


def main() -> int:
    embedder = GeminiEmbedder("gemini-embedding-2", settings.embedding_api_key, dims=768)
    easy = load_jsonl(REPO / "eval" / "questions.jsonl")
    hard = load_jsonl(REPO / "eval" / "questions_hard.jsonl")
    out = load_jsonl(REPO / "eval" / "questions_out_of_scope.jsonl")
    vecs = query_vectors(embedder, [q["question"] for q in easy + hard + out])
    with psycopg.connect(settings.database_url, connect_timeout=15) as conn:
        in_scope = top_scores(conn, vecs, easy + hard)
        describe("in-scope (easy+hard)", in_scope)
        describe("in-scope (hard only)", top_scores(conn, vecs, hard))
        for kind in ("unrelated", "other-framework", "near-scope"):
            group = [q for q in out if q["kind"] == kind]
            describe(kind, top_scores(conn, vecs, group))
        print("\nper-question out-of-scope scores:")
        for q in out:
            print(f"  {q['kind']:15} {top_scores(conn, vecs, [q])[0]:.3f}  {q['question']}")
        print("\naccuracy of a cutoff (in-scope answered / out-of-scope refused):")
        out_scores = top_scores(conn, vecs, out)
        for cutoff in (0.55, 0.60, 0.62, 0.65, 0.68, 0.70, 0.72, 0.75):
            ans = sum(s >= cutoff for s in in_scope) / len(in_scope)
            ref = sum(s < cutoff for s in out_scores) / len(out_scores)
            print(f"  cutoff {cutoff:.2f}: in-scope answered {ans:.0%} | out-of-scope refused {ref:.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
