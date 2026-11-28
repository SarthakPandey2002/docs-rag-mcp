"""Embedding provider interface. Every vector stored in the DB records `name`,
so a provider swap is detectable and old vectors are never mixed with new ones."""

from __future__ import annotations

from typing import Protocol


class Embedder(Protocol):
    name: str  # e.g. "gemini/gemini-embedding-2@768": provider/model@dimensions
    dims: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class EmbeddingError(RuntimeError):
    """Provider call failed. Messages never include API keys."""
