# docs-rag-mcp

Ask questions about the **FastAPI documentation** and get answers that cite the exact doc sections they came from. The same search is also exposed as an **MCP server**, so tools like Claude Code can query the docs directly.

- **Live demo:** https://frontend-ten-jet-35.vercel.app/ (free tier: the first request after idle can take about a minute while the backend wakes up)
- **MCP endpoint:** `https://docs-rag-mcp-vrvf.onrender.com/mcp`
- Everything runs on free tiers: Vercel, Render, Supabase (Postgres + pgvector), Gemini, Groq.

## What it does

1. **Answers with citations.** Retrieves the most relevant passages, has an LLM answer using only those, and links every answer to the real doc sections.
2. **Says "not in the docs" instead of guessing.** Two layers: a similarity cutoff for unrelated questions, and the model's own verdict for near-misses.
3. **Web fallback** for FastAPI questions the docs do not cover (for example rate limiting), clearly labeled as web-sourced. It is enabled on the live demo; locally it needs a Tavily key and is off without one.
4. **MCP server** with two tools, `search_fastapi_docs` and `get_docs_page`, usable from any MCP client.
5. **An eval harness**, so every change is measured instead of assumed.

## Architecture

```
FastAPI docs (markdown + code examples)
   |  chunk by heading, inline code examples
   v
1,051 chunks --> Gemini embeddings (768 dims) --> Supabase Postgres + pgvector
                                                        |
Browser (Next.js on Vercel) --> POST /ask --> FastAPI on Render
                                                |  embed query -> vector search (top 5)
                                                |  similarity gate -> Groq LLM (3-model failover)
                                                |  citation check -> answer + sources
                                                |  (near-miss only) Tavily web search fallback
MCP client (Claude Code, ...) --> /mcp --> search_fastapi_docs / get_docs_page (no LLM inside)
```

Key design choices:

- **Chunks keep their code.** The docs reference examples with directives like `{* ../../docs_src/x.py *}`. Ingestion inlines the real source files, otherwise retrieved passages would say "see this example" with no code.
- **Every chunk starts with its heading trail** (`Page > Section > Subsection`) and links to the exact anchor, so citations point at the section, not just the page.
- **Embedding model is recorded per row**, so vectors from different models are never mixed in one index.
- **The MCP tools contain no LLM.** The calling model reads the passages and answers itself, so MCP use costs zero generation tokens.

## Results

All numbers come from the scripts in `backend/scripts/` and the files in `eval/results/`. The test sets are small (see Limitations), so read them as evidence, not proof.

### Retrieval: which search method finds the right docs page?

A question counts as a hit@k if any of the top-k chunks comes from an expected page. 32 "easy" questions (natural phrasing) and 30 "hard" ones (exact identifiers, paraphrases, vague wording).

| method | easy hit@1 | easy hit@3 | hard hit@1 | hard hit@3 |
|---|---|---|---|---|
| **vector only** | 0.78 | **1.00** | **0.97** | **1.00** |
| Postgres full-text | 0.41 | 0.72 | 0.43 | 0.60 |
| BM25 (in-process) | 0.59 | 0.91 | 0.67 | 0.77 |
| hybrid: vector + full-text | 0.81 | 0.91 | 0.80 | 0.90 |
| hybrid: vector + BM25 | 0.72 | 0.94 | 0.83 | 0.97 |

### Answer quality (62 in-scope + 12 out-of-scope questions)

| metric | result |
|---|---|
| in-scope questions answered | 61/62 (98%) |
| answers with a valid citation | 61/61 (100%) |
| cited page is an expected page | 60/61 (98%) |
| answers containing all key facts | 61/61 (100%) |
| answers using API names absent from the sources | 0/61 |
| out-of-scope questions correctly refused | 12/12 (100%) |
| LLM judge: fully supported by sources (20 sampled) | 14/20 (70%) |
| latency (median / p95, free tier, eval run) | 2.0 s / 13.7 s |

The LLM judge is the least flattering number and probably the most honest one: in 6 of 20 sampled answers it found at least one detail the sources do not back up (for example an extra import or an example command). Some flags are nitpicks, some are real.

### Does retrieval beat the base model? (closed-book vs RAG)

The same model answers with and without retrieval. The fresh question set was committed to git (`7282353`) before any model saw it.

| question set | closed-book (no sources) | RAG (this system) |
|---|---|---|
| 62 classic questions (long-standing features) | 60/62 key facts (97%) | 61/62 (98%) |
| 12 fresh questions (recent FastAPI features, mostly 2026) | hand-graded: 2 current, 8 working-but-outdated workarounds, 2 wrong, **0 said "I don't know"** | 12/12 used the documented API, all cited |
| 10 questions written by the project owner (newcomer wording, e.g. "how to use try catch in fastapi") | key-term check 8/9; on reading, the upload-limit answer was a hand-rolled workaround | 8/9, all cited; used the built-in upload limit; refused rate limiting (not in the docs) |

What it shows: on well-known FastAPI questions the base model is already as accurate, so retrieval mostly adds citations. The gain appears on recent features. There, closed-book never admitted uncertainty, and in 10 of 12 it missed the documented way: for example it denied that FastAPI has a body-size limit (it does: `max_body_size`) and built a hand-rolled semaphore instead of `Depends(max_concurrency=...)`. Most of its answers still *worked*, just not the current way.

The owner's own questions were mostly about well-known topics, so both arms did about equally well, as with the classic set. Two cases are worth noting. For rate limiting, which the docs never mention, the closed-book model was **more helpful** (it suggested the `slowapi` library) while docs-only RAG could only refuse; the optional web fallback exists for exactly this, and in a separate live test it answered from cited web sources. For "how to implement authorization", retrieval never found the docs' OAuth2 scopes page, even with the typo fixed: users say "authorization" or "roles", the docs say "scopes". Query rewriting is the usual fix and is a natural next step. Hand notes: `eval/results/user_manual_grades.json`.

Caveats: only 12 fresh questions, so this is directional. The grades are the assistant's judgement calls, saved in `eval/results/fresh_manual_grades.json` for spot-checking. "Fresh" assumes the model's training predates these features (unverified). An automated key-term check had given closed-book 7/12, but it was too generous (it matched a variable named `MAX_BODY_SIZE`), so the hand-graded numbers are the ones to use.

## What I learned (including what did not work)

- **Automated keyword checks flatter the base model.** My key-term check credited a closed-book answer that denied a real feature, because it contained a constant with a matching name. I only caught it by reading the answers, so I now read the answers for any headline comparison.
- **Hybrid search did not beat vector search here.** I expected keyword + vector fusion to win. On this corpus, the embedding model alone was already near the ceiling (100% hit@3), and equal-weight fusion let the weaker keyword list pull results down. I report that as measured instead of tuning until hybrid "wins".
- **Postgres full-text ranking is weak for identifiers.** `ts_rank` has no IDF weighting, so for `WebSocketDisconnect exception` the common word outweighed the rare identifier. A small in-process BM25 with a tokenizer that splits `snake_case` and `camelCase` cut the gap (hard hit@3 0.60 to 0.77).
- **Half of the first answers had no usable citation.** The model skipped `[n]` markers or used fullwidth brackets. A stricter prompt, normalization of bracket variants, ignoring brackets inside code blocks, and one corrective retry brought uncited answers to 0 of 12 in a repeat test and 0 of 61 in the full eval.
- **Free-tier rate limits shaped the design.** Groq allows about 8,000 tokens per minute per model, so a single model gave roughly 4 questions a minute and latency spiked to 13+ seconds. Failing over instantly across three models (separate budgets) and caching repeated questions brought it to 2 to 5 seconds. Gemini's free embedding quota (about 1,000 per model per day) is why embeddings are cached to disk after every batch.
- **Calibrating "not in the docs".** Clearly unrelated questions score below 0.615 top similarity and in-scope ones above 0.665, so a 0.64 cutoff separates them. Other frameworks (Flask, Django) and FastAPI topics the docs skip score like real questions, so those rely on the model's own refusal.
- **Two prompt experiments that I reverted.** Relaxing the refusal rule ("answer with what the sources contain") fixed one false refusal, broke another, and raised answers using API names absent from the sources from 0/61 to 4/61. Adding "do not add anything beyond the sources" did not change the judge result (14/20 both) and showed 2/61 unseen API names. Differences were within noise, so I kept the simpler, cleaner prompt.
- **My eval matchers had bugs too.** Typographic characters (curly quotes, non-breaking hyphens) made correct answers look wrong, and one keyword was too narrow (`get_current_user` vs "current user"). I fixed the matchers after seeing the results, so the key-fact score is a tuned check, not a blind one.

## Limitations

- **Small, self-authored test set.** 62 in-scope and 12 out-of-scope questions, written by me with AI assistance, matched at page level, not by human-graded correctness. Key-fact checks are a proxy for correctness. Treat 100% figures as "no failures found on this set".
- **LLM judge is from the same model family as the answerer**, and only 20 answers were judged.
- **One corpus** (FastAPI docs, English). Nothing here shows it generalizes to other documentation.
- **Free-tier capacity:** roughly 8 to 12 fresh questions per minute across all users, a 400/day cap on `/ask`, and a 250/day cap on MCP searches. Cold starts take about a minute.
- **The MCP endpoint has no authentication.** It is read-only and rate-limited, but anyone with the URL can use it.
- **The web fallback is not part of the evaluations above.** It has unit tests and was checked by hand against live Tavily search (a rate-limiting question got a cited, clearly labeled web answer; an unrelated question was still refused), but it has no scored eval.
- **Vocabulary gaps:** questions phrased in the user's terms (for example "authorization" instead of "scopes") can miss the right page.
- **One known false refusal** (a JWT/password-hashing question), caused by the model being stricter than needed even though retrieval was perfect.

## Run it locally

Requirements: Python 3.12, Node 22, a Postgres with pgvector (Supabase free works), and API keys for Gemini and Groq.

```bash
git clone https://github.com/SarthakPandey2002/docs-rag-mcp && cd docs-rag-mcp
cp .env.example .env            # fill in DATABASE_URL, EMBEDDING_API_KEY, GROQ_API_KEY

# 1. fetch the corpus (not stored in this repo)
git clone --depth 1 --filter=blob:none --sparse https://github.com/fastapi/fastapi.git data/fastapi-src
git -C data/fastapi-src sparse-checkout set docs/en docs_src

# 2. backend
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python scripts/chunk_docs.py                 # chunk the docs -> data/chunks.jsonl
python scripts/bakeoff_embeddings.py --models gemini-embedding-2   # embeds (resumable, ~1k requests)
python scripts/load_chunks.py                # create schema + load vectors into Postgres
uvicorn app.main:app --reload

# 3. frontend (new terminal)
cd frontend && npm ci && npm run dev         # set NEXT_PUBLIC_API_URL if the API is not on :8000

# tests and evals
pytest -q                                    # unit tests, no network needed
python scripts/eval_retrieval.py             # vector / full-text / BM25 / hybrid comparison
python scripts/eval_answers.py --judge 20    # end-to-end answer quality
```

Gemini's free tier allows roughly 1,000 embeddings per model per day, so the first embedding run may need to continue the next day. Progress is saved after every batch, so just rerun the same command.

## Use the MCP server from Claude Code

```bash
claude mcp add --transport http fastapi-docs https://docs-rag-mcp-vrvf.onrender.com/mcp
```

Then ask Claude Code something like "using the fastapi-docs tool, how do I run code on startup and shutdown?". Tools:

- `search_fastapi_docs(query, limit=5)`: semantic search; returns passages with titles and citable URLs.
- `get_docs_page(path)`: read a whole page in order, by path (`tutorial/cors.md`) or URL.

## Repo layout

```
backend/app/ingest/      chunking: inline code, split by heading, anchors
backend/app/embeddings/  embedder interface + Gemini client (batching, quota handling)
backend/app/retrieval/   vector search, BM25, reciprocal rank fusion
backend/app/rag/         answer pipeline: similarity gate, citations, web fallback
backend/app/llm/         Groq client with multi-model failover
backend/app/mcp_server.py  MCP tools, mounted at /mcp
backend/scripts/         chunking, embedding, loading, calibration, evals
backend/tests/           unit tests (run in CI)
eval/                    questions, key facts, saved results
frontend/                Next.js chat UI
```

## Credits and license

Code: MIT, see `LICENSE`. The indexed FastAPI documentation is MIT licensed by its authors; see `NOTICE.md`. This project is not affiliated with the FastAPI project.

Built with assistance from Claude Code; design decisions, experiments and the numbers above were checked against the scripts in this repo.
