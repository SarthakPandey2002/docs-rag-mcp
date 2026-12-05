"""Tiny in-memory rate limits. Enough for one free-tier instance; protects the free API quotas
(Gemini ~1,000 embeds/day, Groq daily tokens) from a single noisy client or a crawler."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class RateLimiter:
    def __init__(self, per_ip_per_minute: int = 10, global_per_day: int = 400):
        self.per_ip = per_ip_per_minute
        self.global_cap = global_per_day
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._day_start = time.time()
        self._day_count = 0
        self._lock = threading.Lock()

    def check(self, ip: str) -> str | None:
        """Return None if allowed, else a short reason ('ip' or 'global')."""
        now = time.time()
        with self._lock:
            if now - self._day_start > 86400:
                self._day_start, self._day_count = now, 0
            if self._day_count >= self.global_cap:
                return "global"
            window = self._hits[ip]
            while window and now - window[0] > 60:
                window.popleft()
            if len(window) >= self.per_ip:
                return "ip"
            window.append(now)
            self._day_count += 1
            if len(self._hits) > 5000:  # bound memory
                self._hits = defaultdict(deque, {k: v for k, v in self._hits.items() if v and now - v[-1]<=60})
            return None
