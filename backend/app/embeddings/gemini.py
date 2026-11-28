"""Gemini embeddings over REST (free tier). Handles rate limits, batching, normalization.

gemini-embedding-001 uses task types (RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY);
gemini-embedding-2 does not accept a task type (per the Gemini API docs).
"""

from __future__ import annotations

import math
import re
import time

import httpx

from app.embeddings.base import EmbeddingError

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
MAX_ATTEMPTS = 8
MAX_WAIT_SECONDS = 300  # longer than this means a daily quota, not a per-minute limit
TRUNCATE_CHARS = 4500  # fallback when a single text exceeds the model's input limit


def _normalize(vec: list[float]) -> list[float]:
    # Truncated (<3072) Gemini embeddings are not unit length; cosine needs it.
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def _retry_delay(resp: httpx.Response, attempt: int) -> float:
    m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', resp.text)
    if m:
        return float(m.group(1)) + 1.0
    return min(60.0, 2.0**attempt)


class GeminiEmbedder:
    def __init__(self, model: str, api_key: str, dims: int = 768, batch_size: int = 50):
        if not api_key:
            raise EmbeddingError("EMBEDDING_API_KEY is empty")
        self.model = model
        self.dims = dims
        self.batch_size = batch_size
        self.name = f"gemini/{model}@{dims}"
        self._use_task_types = model == "gemini-embedding-001"
        self._client = httpx.Client(
            base_url=BASE_URL,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            timeout=60.0,
        )
        self.requests_made = 0

    def _item(self, text: str, task: str) -> dict:
        item: dict = {
            "model": f"models/{self.model}",
            "content": {"parts": [{"text": text}]},
            "outputDimensionality": self.dims,
        }
        if self._use_task_types:
            item["taskType"] = task
        return item

    def _batch(self, texts: list[str], task: str) -> list[list[float]]:
        body = {"requests": [self._item(t, task) for t in texts]}
        for attempt in range(MAX_ATTEMPTS):
            self.requests_made += 1
            try:
                resp = self._client.post(f"/models/{self.model}:batchEmbedContents", json=body)
            except httpx.TransportError as exc:  # dropped connection, timeout, DNS blip
                delay = min(30.0, 3.0 * (attempt + 1))
                print(f"    network error {type(exc).__name__}, retrying in {delay:.0f}s "
                      f"(attempt {attempt + 1}/{MAX_ATTEMPTS})", flush=True)
                time.sleep(delay)
                continue
            if resp.status_code == 200:
                return [_normalize(e["values"]) for e in resp.json()["embeddings"]]
            if resp.status_code == 429 or resp.status_code >= 500:
                delay = _retry_delay(resp, attempt)
                if delay > MAX_WAIT_SECONDS:
                    raise EmbeddingError(
                        f"quota exhausted: server asked to wait {delay / 3600:.1f}h (daily limit); retry later"
                    )
                print(f"    HTTP {resp.status_code}, waiting {delay:.0f}s (attempt {attempt + 1}/{MAX_ATTEMPTS})",
                      flush=True)
                time.sleep(delay)
                continue
            raise EmbeddingError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        raise EmbeddingError("gave up after repeated rate limit / server errors")

    def _embed_batch_safe(self, texts: list[str], task: str) -> list[list[float]]:
        try:
            return self._batch(texts, task)
        except EmbeddingError as exc:
            if "HTTP 400" not in str(exc) or len(texts) == 1 and len(texts[0]) <= TRUNCATE_CHARS:
                raise
        # A 400 usually means one text is too long: embed one by one, truncating if needed.
        out: list[list[float]] = []
        for t in texts:
            try:
                out.extend(self._batch([t], task))
            except EmbeddingError as exc:
                if "HTTP 400" not in str(exc):
                    raise
                out.extend(self._batch([t[:TRUNCATE_CHARS]], task))
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(self._embed_batch_safe(texts[i : i + self.batch_size], "RETRIEVAL_DOCUMENT"))
            print(f"    embedded {len(out)}/{len(texts)}", flush=True)
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch_safe([text], "RETRIEVAL_QUERY")[0]



