"use client";

import { useEffect, useState } from "react";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type State =
  | { kind: "loading"; seconds: number }
  | { kind: "ok"; pgvector: string | null; ms: number }
  | { kind: "error"; message: string };

export default function Home() {
  const [state, setState] = useState<State>({ kind: "loading", seconds: 0 });

  useEffect(() => {
    const started = Date.now();
    const timer = setInterval(() => {
      setState((s) =>
        s.kind === "loading"
          ? { kind: "loading", seconds: Math.floor((Date.now() - started) / 1000) }
          : s,
      );
    }, 1000);

    fetch(`${API_URL}/health/db`)
      .then(async (res) => {
        const body = await res.json();
        if (!res.ok) throw new Error(JSON.stringify(body.detail ?? body));
        setState({ kind: "ok", pgvector: body.pgvector, ms: Date.now() - started });
      })
      .catch((err: Error) => setState({ kind: "error", message: err.message }))
      .finally(() => clearInterval(timer));

    return () => clearInterval(timer);
  }, []);

  return (
    <main className="mx-auto flex min-h-screen max-w-xl flex-col justify-center gap-6 px-6">
      <h1 className="text-3xl font-semibold tracking-tight">docs-rag-mcp</h1>
      <p className="text-zinc-600 dark:text-zinc-400">
        Ask questions about the FastAPI docs, with citations. Connection check:
      </p>

      <div className="rounded-lg border border-zinc-200 p-4 dark:border-zinc-800">
        {state.kind === "loading" && (
          <p>
            Waking up the backend... {state.seconds}s
            {state.seconds > 5 && (
              <span className="block text-sm text-zinc-500">
                The free tier sleeps when idle; the first request can take about a minute.
              </span>
            )}
          </p>
        )}
        {state.kind === "ok" && (
          <p>
            Backend and database connected (pgvector {state.pgvector}) in {state.ms} ms.
          </p>
        )}
        {state.kind === "error" && (
          <p className="text-red-600">Could not reach the backend: {state.message}</p>
        )}
      </div>
    </main>
  );
}
