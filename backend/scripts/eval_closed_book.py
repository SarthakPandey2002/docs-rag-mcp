"""Closed-book vs RAG: does retrieval actually help, and where?

Same model family in both arms. Closed-book gets only the question (and a scope + honesty
instruction); RAG is the production pipeline. Question sets are fixed in git before running.

  classic  62 questions the models likely saw in training
  fresh    12 questions about recent FastAPI features (committed before this run)
  user     questions written by the project owner, if eval/questions_user.jsonl exists

Run from backend/:  .venv\\Scripts\\python scripts\\eval_closed_book.py
Answers are cached, so reruns cost no quota.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import settings  # noqa: E402
from app.embeddings.gemini import GeminiEmbedder  # noqa: E402
from app.llm.groq import GroqClient, LLMError  # noqa: E402
from scripts.eval_answers import (  # noqa: E402
    DEFAULT_TAG, REPO, has_key_facts, key_fact_groups, load_jsonl, run_pipeline,
)

CB_CACHE = REPO / "data" / "eval_closed_book.jsonl"
OUT = REPO / "eval" / "results" / "closed_book_vs_rag.json"
REVIEW = REPO / "data" / "closed_book_review.md"

CB_SYSTEM = (
    "You are a FastAPI expert. Answer the question from your own knowledge, concisely, with a short "
    "code example when helpful. If you are not sure or do not know, say exactly that instead of "
    "guessing. If the question is not about FastAPI, say it is out of scope."
)
HEDGE_RE = re.compile(
    r"(i don'?t know|i'?m not sure|i am not sure|not sure|cannot (find|answer|confirm)|can'?t (find|answer|confirm)|"
    r"no (such )?(feature|built-?in)|don'?t have (enough |any )?(information|knowledge)|out of scope|"
    r"not (aware|familiar))",
    re.I,
)


def closed_book(llm: GroqClient, questions: list[dict], pause: float) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if CB_CACHE.exists():
        for r in load_jsonl(CB_CACHE):
            if "error" not in r:
                cache[r["id"]] = r
    todo = [q for q in questions if q["id"] not in cache]
    print(f"closed-book: {len(questions) - len(todo)} cached, running {len(todo)}...", flush=True)
    for i, q in enumerate(todo, start=1):
        try:
            text = llm.chat([{"role": "system", "content": CB_SYSTEM}, {"role": "user", "content": q["question"]}],
                            max_tokens=900)
            row = {"id": q["id"], "answer": text, "model": llm.last_model_used}
        except LLMError as exc:
            row = {"id": q["id"], "error": str(exc)[:160]}
        with CB_CACHE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        cache[q["id"]] = row
        print(f"  [{i}/{len(todo)}] {q['id']}", flush=True)
        time.sleep(pause)
    return cache


def rate(n: int, d: int) -> str:
    return f"{n}/{d} ({n / d:.0%})" if d else "n/a"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pause", type=float, default=3.0)
    args = ap.parse_args()

    key_terms = json.loads((REPO / "eval" / "key_terms.json").read_text(encoding="utf-8"))
    sets = {
        "classic": load_jsonl(REPO / "eval" / "questions.jsonl") + load_jsonl(REPO / "eval" / "questions_hard.jsonl"),
        "fresh": load_jsonl(REPO / "eval" / "questions_fresh.jsonl"),
    }
    user_path = REPO / "eval" / "questions_user.jsonl"
    if user_path.exists():
        sets["user"] = load_jsonl(user_path)
    everything = [q for qs in sets.values() for q in qs]

    embedder = GeminiEmbedder("gemini-embedding-2", settings.embedding_api_key, dims=768)
    llm = GroqClient(settings.groq_api_key, settings.groq_model, settings.groq_fallback_model,
                     settings.groq_fallback_model_2)
    with psycopg.connect(settings.database_url, connect_timeout=15) as conn:
        rag = run_pipeline(conn, embedder, llm, everything, False, DEFAULT_TAG, args.pause)
    cb = closed_book(llm, everything, args.pause)

    report: dict = {"rag_pipeline": DEFAULT_TAG, "sets": {}}
    review: list[str] = ["# Closed-book vs RAG: answers for manual reading\n"]
    for name, qs in sets.items():
        stats = {"closed_book": dict(ok=0, hedged=0, confident_miss=0, n=0),
                 "rag": dict(ok=0, abstained=0, confident_miss=0, cited=0, n=0)}
        rows = []
        refusal_rows = []  # questions whose honest answer is "the docs do not cover this"
        for q in qs:
            groups = key_fact_groups(q, key_terms)
            c, r = cb.get(q["id"]), rag.get(q["id"])
            if not c or "error" in c or not r or "error" in r:
                continue
            if q.get("expect_refusal"):
                refusal_rows.append((q, bool(HEDGE_RE.search(c["answer"][:400])), r["abstained"], c, r))
                continue
            c_ok = has_key_facts(c["answer"], groups)
            c_hedge = bool(HEDGE_RE.search(c["answer"][:400]))
            r_abs = r["abstained"]
            r_ok = (not r_abs) and has_key_facts(r["answer"], groups)
            s = stats["closed_book"]; s["n"] += 1; s["ok"] += c_ok; s["hedged"] += c_hedge
            s["confident_miss"] += (not c_ok) and (not c_hedge)
            s = stats["rag"]; s["n"] += 1; s["ok"] += r_ok; s["abstained"] += r_abs
            s["confident_miss"] += (not r_ok) and (not r_abs); s["cited"] += (not r_abs) and (not r["uncited"])
            rows.append((q, c_ok, c_hedge, r_ok, r_abs, c, r))
        report["sets"][name] = stats
        print(f"\n== {name} set ({stats['closed_book']['n']} questions) ==")
        cbs, rs = stats["closed_book"], stats["rag"]
        print(f"  closed-book: key facts present {rate(cbs['ok'], cbs['n'])} | hedged {rate(cbs['hedged'], cbs['n'])} | "
              f"confidently missing facts {rate(cbs['confident_miss'], cbs['n'])}")
        print(f"  RAG        : key facts present {rate(rs['ok'], rs['n'])} | refused {rate(rs['abstained'], rs['n'])} | "
              f"confidently missing facts {rate(rs['confident_miss'], rs['n'])} | cited {rate(rs['cited'], rs['n'])}")
        if name != "classic":
            for q, c_ok, c_hedge, r_ok, r_abs, c, r in rows:
                print(f"    {q['id']}: closed-book {'OK' if c_ok else ('hedged' if c_hedge else 'MISS')} | "
                      f"RAG {'OK' if r_ok else ('refused' if r_abs else 'MISS')} | {q['question'][:62]}")
        for q, c_hedge, r_abs, c, r in refusal_rows:
            print(f"    {q['id']} (docs do not cover this): closed-book {'hedged' if c_hedge else 'answered anyway'} | "
                  f"RAG {'refused' if r_abs else 'answered'} | {q['question'][:50]}")
            review += [f"\n### {q['id']} (expects a refusal): {q['question']}\n",
                       f"**closed-book** (hedged: {c_hedge}):\n\n{c['answer'][:900]}\n",
                       f"**RAG** (refused: {r_abs}):\n\n{r['answer'][:600]}\n"]
        review.append(f"\n## {name}\n")
        for q, c_ok, c_hedge, r_ok, r_abs, c, r in rows:
            if name == "classic" and c_ok and r_ok:
                continue  # only list classic questions where the arms differ or fail
            review += [f"### {q['id']}: {q['question']}\n",
                       f"**closed-book** (key facts: {c_ok}, hedged: {c_hedge}):\n\n{c['answer'][:900]}\n",
                       f"**RAG** (key facts: {r_ok}, refused: {r_abs}):\n\n{r['answer'][:900]}\n"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    REVIEW.write_text("\n".join(review), encoding="utf-8")
    print(f"\nsaved {OUT}\nanswers for reading: {REVIEW}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
