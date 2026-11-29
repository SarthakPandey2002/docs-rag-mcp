"""Minimal Groq chat client (OpenAI-compatible REST) with retry and model fallback."""

from __future__ import annotations

import re
import time

import httpx

API_URL = "https://api.groq.com/openai/v1/chat/completions"
MAX_ATTEMPTS = 4
MAX_WAIT_SECONDS = 20  # a longer wait means a daily/tokens-per-day limit: fail over instead


class LLMError(RuntimeError):
    """Chat call failed. Messages never include API keys."""


class GroqClient:
    def __init__(self, api_key: str, model: str, fallback_model: str | None = None):
        if not api_key:
            raise LLMError("GROQ_API_KEY is empty")
        self.model = model
        self.fallback_model = fallback_model
        self._client = httpx.Client(
            headers={"Authorization": f"Bearer {api_key}", "User-Agent": "docs-rag-mcp/0.1"},
            timeout=60.0,
        )
        self.last_model_used = model

    def _call(self, model: str, messages: list[dict], max_tokens: int, temperature: float) -> str:
        body = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = "low"
            body["include_reasoning"] = False
        for attempt in range(MAX_ATTEMPTS):
            try:
                resp = self._client.post(API_URL, json=body)
            except httpx.TransportError:
                time.sleep(2.0 * (attempt + 1))
                continue
            if resp.status_code == 200:
                return (resp.json()["choices"][0]["message"].get("content") or "").strip()
            if resp.status_code == 429 or resp.status_code >= 500:
                wait = float(resp.headers.get("retry-after") or 0) or 2.0 * (attempt + 1)
                m = re.search(r"try again in (\d+(?:\.\d+)?)s", resp.text)
                if m:
                    wait = max(wait, float(m.group(1)))
                if wait > MAX_WAIT_SECONDS:
                    raise LLMError(f"{model} rate limited; server asked to wait {wait:.0f}s")
                time.sleep(wait + 0.5)
                continue
            raise LLMError(f"{model} HTTP {resp.status_code}: {resp.text[:200]}")
        raise LLMError(f"{model} failed after {MAX_ATTEMPTS} attempts")

    def chat(self, messages: list[dict], max_tokens: int = 1200, temperature: float = 0.1) -> str:
        try:
            self.last_model_used = self.model
            return self._call(self.model, messages, max_tokens, temperature)
        except LLMError:
            if not self.fallback_model:
                raise
            self.last_model_used = self.fallback_model
            return self._call(self.fallback_model, messages, max_tokens, temperature)
