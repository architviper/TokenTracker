from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class CacheStats:
    prompt_hits: int = 0
    prompt_misses: int = 0
    semantic_hits: int = 0
    semantic_misses: int = 0

    @property
    def prompt_hit_rate(self) -> float:
        total = self.prompt_hits + self.prompt_misses
        return self.prompt_hits / total if total > 0 else 0.0

    @property
    def semantic_hit_rate(self) -> float:
        total = self.semantic_hits + self.semantic_misses
        return self.semantic_hits / total if total > 0 else 0.0

    @property
    def combined_hit_rate(self) -> float:
        total_hits = self.prompt_hits + self.semantic_hits
        total_attempts = (
            self.prompt_hits + self.prompt_misses + self.semantic_hits + self.semantic_misses
        )
        return total_hits / total_attempts if total_attempts > 0 else 0.0


class PromptCache:
    """Exact-match prompt cache using SHA-256 of the serialised prompt."""

    def __init__(self, max_size: int = 1000, ttl_seconds: int = 3600):
        self._store: dict[str, tuple[Any, float]] = {}
        self._max_size = max_size
        self._ttl = ttl_seconds

    @staticmethod
    def _hash(prompt: str) -> str:
        return hashlib.sha256(prompt.encode()).hexdigest()

    def get(self, prompt: str) -> tuple[bool, Any]:
        key = self._hash(prompt)
        if key in self._store:
            value, ts = self._store[key]
            if time.time() - ts < self._ttl:
                return True, value
            del self._store[key]
        return False, None

    def put(self, prompt: str, response: Any) -> None:
        if len(self._store) >= self._max_size:
            oldest_key = min(self._store, key=lambda k: self._store[k][1])
            del self._store[oldest_key]
        self._store[self._hash(prompt)] = (response, time.time())

    @property
    def size(self) -> int:
        return len(self._store)


class SemanticCache:
    """Cosine-similarity cache for high-traffic repeated-intent queries.

    Uses lightweight numpy dot-product — no external vector DB needed.
    Swap in a real embedding model for production use.
    """

    def __init__(self, similarity_threshold: float = 0.92, max_size: int = 500):
        self._threshold = similarity_threshold
        self._max_size = max_size
        self._embeddings: list[np.ndarray] = []
        self._responses: list[Any] = []
        self._prompts: list[str] = []

    @staticmethod
    def _cheap_embedding(text: str, dim: int = 128) -> np.ndarray:
        """Deterministic bag-of-characters embedding (placeholder).

        Replace with `openai.embeddings.create` or sentence-transformers in prod.
        """
        vec = np.zeros(dim, dtype=np.float32)
        for i, ch in enumerate(text.encode("utf-8")):
            vec[i % dim] += ch
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def get(self, prompt: str) -> tuple[bool, Any]:
        if not self._embeddings:
            return False, None

        query_emb = self._cheap_embedding(prompt)
        similarities = [float(np.dot(query_emb, emb)) for emb in self._embeddings]
        best_idx = int(np.argmax(similarities))

        if similarities[best_idx] >= self._threshold:
            return True, self._responses[best_idx]
        return False, None

    def put(self, prompt: str, response: Any) -> None:
        if len(self._embeddings) >= self._max_size:
            self._embeddings.pop(0)
            self._responses.pop(0)
            self._prompts.pop(0)

        self._embeddings.append(self._cheap_embedding(prompt))
        self._responses.append(response)
        self._prompts.append(prompt)

    @property
    def size(self) -> int:
        return len(self._embeddings)


class CacheTracker:
    """Unified cache layer combining exact-match prompt cache and semantic cache."""

    def __init__(
        self,
        enable_prompt_cache: bool = True,
        enable_semantic_cache: bool = True,
        semantic_threshold: float = 0.92,
    ):
        self.prompt_cache = PromptCache() if enable_prompt_cache else None
        self.semantic_cache = (
            SemanticCache(similarity_threshold=semantic_threshold)
            if enable_semantic_cache
            else None
        )
        self.stats = CacheStats()

    def lookup(self, prompt: str) -> tuple[bool, Any]:
        """Try prompt cache first, then semantic cache."""
        if self.prompt_cache:
            hit, response = self.prompt_cache.get(prompt)
            if hit:
                self.stats.prompt_hits += 1
                return True, response
            self.stats.prompt_misses += 1

        if self.semantic_cache:
            hit, response = self.semantic_cache.get(prompt)
            if hit:
                self.stats.semantic_hits += 1
                return True, response
            self.stats.semantic_misses += 1

        return False, None

    def store(self, prompt: str, response: Any) -> None:
        if self.prompt_cache:
            self.prompt_cache.put(prompt, response)
        if self.semantic_cache:
            self.semantic_cache.put(prompt, response)

    def reset_stats(self) -> None:
        self.stats = CacheStats()
