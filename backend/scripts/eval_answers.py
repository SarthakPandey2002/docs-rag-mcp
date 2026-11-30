"""End-to-end answer evaluation: retrieval -> answer -> checks.

Deterministic metrics on every question:
  answered / refused correctly, citation validity, cited-page hit, key-fact coverage,
  invented identifiers (code names in the answer that appear nowhere in the sources), latency.
Optional LLM judge (--judge N) on a random sample of answered questions.

Results are cached in data/eval_answers.jsonl, so reruns and resumes cost no API quota.
Run from backend/:  .venv\\Scripts\\python scripts\\eval_answers.py [--judge 15] [--fresh]
"""
import argparse
import json
import unicodedata
import random
import re
import statistics
import time
import sys
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import settings  # noqa: E402
from app.embeddings.gemini import GeminiEmbedder  # noqa: E402
from app.llm.groq import GroqClient, LLMError  # noqa: E402
from app.rag.answer import answer_question  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / "data" / "eval_answers.jsonl"
OUT_DIR = REPO / "eval" / "results"
DEFAULT_TAG = "v2-citation-fix"  # name of the pipeline version being evaluated (prompts + retrieval)

FENCE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.S)
INLINE_RE = re.compile(r"`([^`\n]+)`")
IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def key_fact_groups(q: dict, key_terms: dict) -> list[list[str]]:
    if q.get("key_terms"):  # fresh / user sets carry their own key terms
        return [g[0].split("|") for g in q["key_terms"]]
    if q["id"] in key_terms:
        return [g[0].split("|") for g in key_terms[q["id"]]]
    if q.get("check_terms"):  # hard set: any one of the check terms counts
        return [list(q["check_terms"])]
    return []


_TYPOGRAPHY = {
    "’": "'", "‘": "'", "“": '"', "”": '"',
    "‐": "-", "‑": "-", "–": "-", "—": "-", " ": " ", " ": " ",
}


def _norm(s: str) -> str:
    """Lowercase and flatten typographic characters (curly quotes, non-breaking hyphens/spaces)."""
    s = unicodedata.normalize("NFKC", s)
    for bad, good in _TYPOGRAPHY.items():
        s = s.replace(bad, good)
    return s.lower()


def has_key_facts(answer: str, groups: list[list[str]]) -> bool:
    low = _norm(answer)
    return all(any(_norm(alt) in low for alt in group) for group in groups)


def notable_identifiers(answer: str) -> set[str]:
    """Code names the answer relies on: snake_case, camelCase or PascalCase tokens in code."""
    spans = FENCE_RE.findall(answer) + INLINE_RE.findall(FENCE_RE.sub("", answer))
    found: set[str] = set()
    for span in spans:
        for tok in IDENT_RE.findall(span):
            if len(tok) >= 5 and ("_" in tok.strip("_") or re.search(r"[a-z][A-Z]", tok)):
                found.add(tok)
    return found


IMPORT_RE = re.compile(r"^\s*from\s+[\w.]+\s+import\s+(.+)$", re.M)
ATTR_RE = re.compile(r"\b(?:app|router|api_router)\.(\w+)")


def api_names(answer: str) -> set[str]:
    """Names the answer takes from the library: imported names and app./router. attributes."""
    code = "\n".join(FENCE_RE.findall(answer))
    names: set[str] = set()
    for m in IMPORT_RE.finditer(code):
        for part in m.group(1).replace("(", "").replace(")", "").split(","):
            token = part.split("#")[0].strip().split(" as ")[0].strip()  # drop trailing comments
            if token and token != "*":
                names.add(token)
    names.update(ATTR_RE.findall(code))
    return {n for n in names if len(n) >= 3}


def unsupported_api_names(answer: str, context: str) -> list[str]:
    ctx = set(IDENT_RE.findall(context))
    return sorted(n for n in api_names(answer) if n not in ctx)


def unsupported_identifiers(answer: str, context: str) -> list[str]:
    ctx = set(IDENT_RE.findall(context))
    return sorted(t for t in notable_identifiers(answer) if t not in ctx)


def run_pipeline(conn, embedder, llm, questions: list[dict], fresh: bool, tag: str, pause: float) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if CACHE.exists() and not fresh:
        for row in load_jsonl(CACHE):
            if row.get("tag") == tag and "error" not in row:  # errored rows are retried
                cache[row["id"]] = row
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    todo = [q for q in questions if q["id"] not in cache]
    print(f"{len(questions) - len(todo)} cached, running {len(todo)} questions...", flush=True)
    for i, q in enumerate(todo, start=1):
        try:
            a = answer_question(conn, embedder, llm, q["question"])
        except Exception as exc:  # keep going; failures are counted, not hidden
            row = {"tag": tag, "id": q["id"], "error": f"{type(exc).__name__}: {exc}"[:200]}
        else:
            row = {
                "tag": tag, "id": q["id"], "reason": a.reason, "abstained": a.abstained,
                "answer": a.answer, "uncited": a.uncited, "top_score": a.top_score, "model": a.model,
                "citations": [{"n": c.n, "url": c.url, "source": c.source} for c in a.citations],
                "context": a.context, "timings_ms": a.timings_ms,
            }
        with CACHE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        cache[q["id"]] = row
        print(f"  [{i}/{len(todo)}] {q['id']} {row.get('reason', row.get('error'))}", flush=True)
        time.sleep(pause)  # stay under the free-tier tokens-per-minute limits
    return cache


JUDGE_PROMPT = """You are auditing a documentation assistant. Below are SOURCES and an ANSWER written from them.
List every factual claim or code detail in the ANSWER that is NOT supported by the SOURCES.
Ignore wording and formatting; only flag content that the sources do not back up.
Reply with JSON only, no other text: {"supported": true or false, "unsupported": ["short description", ...]}
"supported" is true only when the unsupported list is empty. Keep each description under 20 words and list at most 5.

SOURCES:
%s

ANSWER:
%s"""


def judge(llm: GroqClient, context: str, answer: str) -> dict | None:
    try:
        text = llm.chat([{"role": "user", "content": JUDGE_PROMPT % (context[:9000], answer)}], max_tokens=900)
    except LLMError:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) and "supported" in data else None


def pct(n: int, d: int) -> str:
    return f"{n}/{d} ({n / d:.0%})" if d else "n/a"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", type=int, default=0, help="LLM-judge N random answered questions")
    ap.add_argument("--fresh", action="store_true", help="ignore the cache and rerun everything")
    ap.add_argument("--tag", default=DEFAULT_TAG, help="pipeline version label; results are cached per tag")
    ap.add_argument("--pause", type=float, default=5.0, help="seconds between questions (rate limits)")
    args = ap.parse_args()

    key_terms = json.loads((REPO / "eval" / "key_terms.json").read_text(encoding="utf-8"))
    in_scope = load_jsonl(REPO / "eval" / "questions.jsonl") + load_jsonl(REPO / "eval" / "questions_hard.jsonl")
    out_scope = load_jsonl(REPO / "eval" / "questions_out_of_scope.jsonl")

    embedder = GeminiEmbedder("gemini-embedding-2", settings.embedding_api_key, dims=768)
    llm = GroqClient(settings.groq_api_key, settings.groq_model, settings.groq_fallback_model,
                     settings.groq_fallback_model_2)
    with psycopg.connect(settings.database_url, connect_timeout=15) as conn:
        results = run_pipeline(conn, embedder, llm, in_scope + out_scope, args.fresh, args.tag, args.pause)

    errors = [i for i, r in results.items() if "error" in r]
    ins = [(q, results[q["id"]]) for q in in_scope if "error" not in results[q["id"]]]
    outs = [(q, results[q["id"]]) for q in out_scope if "error" not in results[q["id"]]]
    answered = [(q, r) for q, r in ins if not r["abstained"]]

    cite_ok = [(q, r) for q, r in answered if not r["uncited"]]
    page_hit = [(q, r) for q, r in cite_ok if {c["source"] for c in r["citations"]} & set(q["expected_sources"])]
    facts_ok = [(q, r) for q, r in answered if has_key_facts(r["answer"], key_fact_groups(q, key_terms))]
    invented = [(q, r, unsupported_identifiers(r["answer"], r["context"])) for q, r in answered]
    invented_bad = [(q, r, u) for q, r, u in invented if u]
    api_bad = [(q, r, unsupported_api_names(r["answer"], r["context"])) for q, r in answered]
    api_bad = [(q, r, u) for q, r, u in api_bad if u]
    refused = [(q, r) for q, r in outs if r["abstained"]]
    totals = [r["timings_ms"].get("total", 0) for _, r in answered if r["timings_ms"].get("total")]

    summary = {
        "pipeline": args.tag,
        "in_scope_questions": len(ins), "out_of_scope_questions": len(outs), "errors": len(errors),
        "answered_in_scope": len(answered),
        "false_refusals": [q["id"] for q, r in ins if r["abstained"]],
        "cited_ok": len(cite_ok), "cited_page_hit": len(page_hit), "key_facts_ok": len(facts_ok),
        "answers_with_unseen_example_names": len(invented_bad),
        "answers_with_unseen_api_names": len(api_bad),
        "out_of_scope_refused": len(refused),
        "out_of_scope_not_refused": [q["id"] for q, r in outs if not r["abstained"]],
        "latency_ms_median": int(statistics.median(totals)) if totals else None,
        "latency_ms_p95": int(sorted(totals)[int(len(totals) * 0.95) - 1]) if len(totals) > 1 else None,
        "models_used": {m: sum(1 for _, r in answered if r["model"] == m) for m in {r["model"] for _, r in answered}},
    }

    print("\n" + "=" * 70)
    print(f"in-scope questions answered     {pct(len(answered), len(ins))}   false refusals: {summary['false_refusals']}")
    print(f"answers with a valid citation   {pct(len(cite_ok), len(answered))}")
    print(f"cited page is an expected page  {pct(len(page_hit), len(cite_ok))}")
    print(f"answers with all key facts      {pct(len(facts_ok), len(answered))}")
    print(f"answers w/ unseen API names     {pct(len(api_bad), len(answered))}  (imports / app.* names absent from sources)")
    print(f"answers w/ unseen example names {pct(len(invented_bad), len(answered))}  (variable names the model made up: mostly harmless)")
    for q, r, u in api_bad[:8]:
        print(f"  unseen API name? {q['id']}: {u[:6]}")
    print(f"out-of-scope refused            {pct(len(refused), len(outs))}   not refused: {summary['out_of_scope_not_refused']}")
    print(f"latency median / p95            {summary['latency_ms_median']} / {summary['latency_ms_p95']} ms   errors: {len(errors)}")
    for q, r in answered:
        if not has_key_facts(r["answer"], key_fact_groups(q, key_terms)):
            print(f"  missing key fact: {q['id']} {q['question'][:60]!r}")

    if args.judge:
        rng = random.Random(7)
        sample = rng.sample(answered, min(args.judge, len(answered)))
        verdicts = []
        print(f"\nLLM judge on {len(sample)} answers...", flush=True)
        for q, r in sample:
            v = judge(llm, r["context"], r["answer"])
            verdicts.append((q["id"], v))
            print(f"  {q['id']}: {'judge failed' if v is None else ('supported' if v['supported'] else v['unsupported'][:2])}", flush=True)
        scored = [(i, v) for i, v in verdicts if v]
        summary["judge"] = {
            "sampled": len(sample), "scored": len(scored),
            "fully_supported": sum(1 for _, v in scored if v["supported"]),
            "flagged": {i: v["unsupported"] for i, v in scored if not v["supported"]},
            "note": "judge model is from the same family as the answerer; treat as a rough signal",
        }
        print(f"fully supported by sources      {pct(summary['judge']['fully_supported'], len(scored))}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"answer_eval_{args.tag}.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nsaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
