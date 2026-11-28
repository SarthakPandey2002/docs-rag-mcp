"""Chunk the FastAPI docs, print statistics, and write data/chunks.jsonl.

Run from backend/:  .venv\Scripts\python scripts\chunk_docs.py [--show N]
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.ingest.chunking import load_corpus  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CORPUS = REPO / "data" / "fastapi-src"
OUT = REPO / "data" / "chunks.jsonl"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=2, help="print N sample chunks")
    args = ap.parse_args()

    chunks, report = load_corpus(CORPUS)
    sizes = sorted(c.n_chars for c in chunks)
    ids = [c.id for c in chunks]

    print(f"files: {report.files}  chunks: {len(chunks)}  unique ids: {len(set(ids))}")
    print(f"code includes resolved: {report.includes_resolved}  missing: {len(report.includes_missing)}"
          f"  (with ln[] range, inlined whole: {report.includes_with_line_range})")
    if report.includes_missing:
        print("  missing examples:", report.includes_missing[:5])
    pct = lambda p: sizes[min(len(sizes) - 1, int(len(sizes) * p))]  # noqa: E731
    print(f"chars  min {sizes[0]}  p50 {int(statistics.median(sizes))}  p90 {pct(0.9)}  "
          f"p99 {pct(0.99)}  max {sizes[-1]}  (approx tokens p50 {int(statistics.median(sizes)) // 4})")
    print(f"chunks containing code: {sum(c.has_code for c in chunks)}  "
          f"under 300 chars: {sum(s < 300 for s in sizes)}  over 2600 chars: {sum(s > 2600 for s in sizes)}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    print(f"wrote {OUT}")

    step = max(1, len(chunks) // max(1, args.show))
    for c in chunks[::step][: args.show]:
        print("\n" + "=" * 70)
        print(f"{c.source}  ->  {c.url}  ({c.n_chars} chars)")
        print("-" * 70)
        print(c.text[:900] + ("..." if len(c.text) > 900 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
