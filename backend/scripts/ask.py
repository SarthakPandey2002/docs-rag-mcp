"""Ask the docs a question from the command line.

Run from backend/:  .venv\\Scripts\\python scripts\\ask.py "How do I enable CORS?"
"""
import sys
from pathlib import Path

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import settings  # noqa: E402
from app.embeddings.gemini import GeminiEmbedder  # noqa: E402
from app.llm.groq import GroqClient  # noqa: E402
from app.rag.answer import answer_question  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        print('usage: ask.py "your question"')
        return 1
    embedder = GeminiEmbedder("gemini-embedding-2", settings.embedding_api_key, dims=768)
    llm = GroqClient(settings.groq_api_key, settings.groq_model, settings.groq_fallback_model,
                      settings.groq_fallback_model_2)
    with psycopg.connect(settings.database_url, connect_timeout=15) as conn:
        a = answer_question(conn, embedder, llm, " ".join(sys.argv[1:]))
    print(f"[{a.reason}] top similarity {a.top_score:.3f} | model {a.model or '-'} | {a.timings_ms}\n")
    print(a.answer)
    shown = a.citations or (a.retrieved[:3] if a.abstained else [])
    if shown:
        print("\nSources:" if a.citations else "\nClosest pages:")
        for c in shown:
            print(f"  [{c.n}] {c.title}\n      {c.url}")
    if a.uncited:
        print("\nWARNING: answer cited no valid source")
    return 0


if __name__ == "__main__":
    sys.exit(main())

