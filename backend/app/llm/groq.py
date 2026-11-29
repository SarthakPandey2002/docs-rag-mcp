"""Minimal Groq chat client (OpenAI-compatible REST) with retry and multi-model failover.

Free-tier limits are per model (about 8,000 tokens/minute each), so when one model is
rate limited we fail over to the next instead of waiting: capacity adds up across models.
"""

from __future__ import annotations

import re
import time

import httpx

API_URL = "https://api.groq.com/openai/v1/chat/completions"
MAX_ATTEMPTS = 4
FAST_FAIL_SECONDS = 3.0  # on a non-final model, a longer wait means: try the next model
MAX_WAIT_SECONDS = 20.0  # on the final model, wait up to this long before giving up


class LLMError(RuntimeError):
    """Chat call failed. Messages never include API keys."""


class GroqClient:
    def __init__(self, api_key: str, model: str, *fallback_models: str | None):
        if not api_key:
            raise LLMError("GROQ_API_KEY is empty")
        self.models = [m for m in (model, *fallback_models) if m]
        self._client = httpx.Client(
            headers={"Authorization": f"Bearer {api_key}", "User-Agent": "docs-rag-mcp/0.1"},
            timeout=60.0,
        )
        self.last_model_used = self.models[0]

    def _call(self, model: str, messages: list[dict], max_tokens: int, temperature: float,
              max_wait: float) -> str:
        body: dict = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = "low"
            body["include_reasoning"] = False
        elif model.startswith("qwen/"):
            body["reasoning_format"] = "hidden"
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
                m = re.search(r"try again in (?:(\d+)m)?(\d+(?:\.\d+)?)s", resp.text)
                if m:
                    wait = max(wait, float(m.group(1) or 0) * 60 + float(m.group(2)))
                if wait > max_wait:
                    raise LLMError(f"{model} rate limited; server asked to wait {wait:.0f}s")
                time.sleep(wait + 0.5)
                continue
            raise LLMError(f"{model} HTTP {resp.status_code}: {resp.text[:200]}")
        raise LLMError(f"{model} failed after {MAX_ATTEMPTS} attempts")

    def chat(self, messages: list[dict], max_tokens: int = 1200, temperature: float = 0.1) -> str:
        last_error: LLMError | None = None
        for i, model in enumerate(self.models):
            is_last = i == len(self.models) - 1
            try:
                text = self._call(model, messages, max_tokens, temperature,
                                  MAX_WAIT_SECONDS if is_last else FAST_FAIL_SECONDS)
                self.last_model_used = model
                return text
            except LLMError as exc:
                last_error = exc
        raise last_error or LLMError("no models configured")
