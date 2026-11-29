"use client";

import { FormEvent, useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

const EXAMPLES = [
  "How do I enable CORS?",
  "Run code on startup and shutdown",
  "Return a 404 error from my endpoint",
];

type Source = { n: number; title: string; url: string };
type AskResult = {
  answer: string;
  abstained: boolean;
  reason: "answered" | "low_similarity" | "model_not_in_docs" | "web_fallback";
  source_type?: "docs" | "web";
  sources: Source[];
  closest: Source[];
  uncited?: boolean;
  cached?: boolean;
  model: string;
  timings_ms: Record<string, number>;
};
type State =
  | { kind: "idle" }
  | { kind: "loading"; question: string }
  | { kind: "done"; question: string; result: AskResult }
  | { kind: "error"; message: string };

function SourceList({ title, items }: { title: string; items: Source[] }) {
  if (!items.length) return null;
  return (
    <div className="mt-5">
      <h2 className="mb-2 text-sm font-medium text-zinc-500">{title}</h2>
      <ul className="space-y-1.5">
        {items.map((s) => (
          <li key={s.url} className="text-sm">
            <a
              href={s.url}
              target="_blank"
              rel="noopener noreferrer"
              className="text-blue-600 underline-offset-2 hover:underline dark:text-blue-400"
            >
              {s.title}
            </a>
          </li>
        ))}
      </ul>
    </div>
  );
}

export default function Home() {
  const [question, setQuestion] = useState("");
  const [state, setState] = useState<State>({ kind: "idle" });
  const [seconds, setSeconds] = useState(0);
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => () => { if (timer.current) clearInterval(timer.current); }, []);

  async function ask(q: string) {
    const text = q.trim();
    if (text.length < 3) return;
    setQuestion(text);
    setState({ kind: "loading", question: text });
    setSeconds(0);
    const started = Date.now();
    if (timer.current) clearInterval(timer.current);
    timer.current = setInterval(() => setSeconds(Math.floor((Date.now() - started) / 1000)), 1000);
    try {
      const res = await fetch(`${API_URL}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: text }),
      });
      const body = await res.json();
      if (!res.ok) {
        const detail = typeof body.detail === "string" ? body.detail : "Something went wrong.";
        setState({ kind: "error", message: detail });
      } else {
        setState({ kind: "done", question: text, result: body as AskResult });
      }
    } catch {
      setState({
        kind: "error",
        message:
          "Could not reach the backend. If you use an ad blocker or Brave Shields, try turning it off for this site.",
      });
    } finally {
      if (timer.current) clearInterval(timer.current);
    }
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    void ask(question);
  }

  const loading = state.kind === "loading";

  return (
    <main className="mx-auto min-h-screen max-w-3xl px-5 py-12">
      <h1 className="text-3xl font-semibold tracking-tight">Ask the FastAPI docs</h1>
      <p className="mt-2 text-zinc-600 dark:text-zinc-400">
        Answers come only from the official FastAPI documentation, with links to the sections they
        used.
      </p>

      <form onSubmit={onSubmit} className="mt-6 flex gap-2">
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          maxLength={500}
          placeholder="e.g. How do I add authentication to an endpoint?"
          className="min-w-0 flex-1 rounded-lg border border-zinc-300 bg-transparent px-3 py-2.5 outline-none focus:border-zinc-500 dark:border-zinc-700"
        />
        <button
          type="submit"
          disabled={loading || question.trim().length < 3}
          className="rounded-lg bg-zinc-900 px-4 py-2.5 text-sm font-medium text-white disabled:opacity-40 dark:bg-zinc-100 dark:text-zinc-900"
        >
          {loading ? "Asking..." : "Ask"}
        </button>
      </form>

      <div className="mt-3 flex flex-wrap gap-2">
        {EXAMPLES.map((ex) => (
          <button
            key={ex}
            type="button"
            disabled={loading}
            onClick={() => void ask(ex)}
            className="rounded-full border border-zinc-300 px-3 py-1 text-sm text-zinc-600 hover:bg-zinc-100 disabled:opacity-40 dark:border-zinc-700 dark:text-zinc-400 dark:hover:bg-zinc-900"
          >
            {ex}
          </button>
        ))}
      </div>

      <section className="mt-8" aria-live="polite">
        {state.kind === "loading" && (
          <p className="text-zinc-500">
            Searching the docs... {seconds}s
            {seconds > 6 && (
              <span className="mt-1 block text-sm">
                The free backend sleeps when idle, so the first question can take about a minute.
              </span>
            )}
          </p>
        )}

        {state.kind === "error" && (
          <p className="rounded-lg border border-red-300 p-4 text-red-700 dark:border-red-900 dark:text-red-400">
            {state.message}
          </p>
        )}

        {state.kind === "done" && (
          <div className="rounded-lg border border-zinc-200 p-5 dark:border-zinc-800">
            {state.result.source_type === "web" && (
              <p className="mb-4 rounded-md bg-amber-50 px-3 py-2 text-sm text-amber-900 dark:bg-amber-950 dark:text-amber-200">
                Not covered in the official FastAPI docs. This answer is based on web search results,
                so double-check it.
              </p>
            )}
            {state.result.abstained ? (
              <p className="text-zinc-700 dark:text-zinc-300">{state.result.answer}</p>
            ) : (
              <div className="space-y-3 leading-7">
                <ReactMarkdown
                  components={{
                    p: ({ children }) => <p>{children}</p>,
                    ul: ({ children }) => <ul className="list-disc space-y-1 pl-6">{children}</ul>,
                    ol: ({ children }) => <ol className="list-decimal space-y-1 pl-6">{children}</ol>,
                    pre: ({ children }) => (
                      <pre className="overflow-x-auto rounded-lg bg-zinc-100 p-3 text-sm leading-6 dark:bg-zinc-900">
                        {children}
                      </pre>
                    ),
                    code: ({ children, className }) =>
                      className ? (
                        <code className={className}>{children}</code>
                      ) : (
                        <code className="rounded bg-zinc-100 px-1 py-0.5 text-[0.9em] dark:bg-zinc-900">
                          {children}
                        </code>
                      ),
                  }}
                >
                  {state.result.answer}
                </ReactMarkdown>
              </div>
            )}
            {state.result.uncited && (
              <p className="mt-4 text-sm text-amber-700 dark:text-amber-400">
                This answer could not be tied to specific sections, so double-check it against the
                related pages below.
              </p>
            )}
            <SourceList
              title={state.result.source_type === "web" ? "Web sources" : "Sources"}
              items={state.result.sources}
            />
            <SourceList
              title={state.result.uncited ? "Related pages" : "Closest pages"}
              items={state.result.closest}
            />
            <p className="mt-5 text-xs text-zinc-500">
              {state.result.cached
                ? "Saved answer (asked recently)"
                : `${state.result.model ? `${state.result.model} · ` : ""}${
                    state.result.timings_ms.total ?? state.result.timings_ms.search
                  } ms`}
            </p>
          </div>
        )}
      </section>

      <footer className="mt-12 text-sm text-zinc-500">
        <a
          href="https://github.com/SarthakPandey2002/docs-rag-mcp"
          target="_blank"
          rel="noopener noreferrer"
          className="underline-offset-2 hover:underline"
        >
          Source on GitHub
        </a>
      </footer>
    </main>
  );
}
