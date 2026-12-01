"""Proactive per-model RPM/TPM rate limiter and HTTP 429 retry utilities for Groq API."""

from __future__ import annotations

import math
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Optional

from src.logger import get_logger

logger = get_logger(__name__)

_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
_RETRY_MSG_RE = re.compile(
    r"try again in\s+((?:\d+(?:\.\d+)?(?:h|m|s|ms))+)", re.IGNORECASE
)
_DAILY_LIMIT_RE = re.compile(
    r"\b(?:tokens per day|requests per day|TPD|RPD)\b", re.IGNORECASE
)


@dataclass
class _WindowEntry:
    timestamp: float
    tokens: int


def estimate_request_tokens(
    messages: List[Dict[str, str]], max_tokens: int
) -> int:
    """Conservatively estimate tokens Groq reserves at admission (input + max_tokens)."""
    total_chars = sum(len(m.get("content", "")) for m in messages)
    est_input = math.ceil(total_chars / 3.5) + 40
    return est_input + max(0, max_tokens)


def parse_duration_seconds(raw: str) -> Optional[float]:
    """Parse numeric seconds or Go-style durations (e.g. '6.12s', '562.5ms', '1m2s')."""
    text = raw.strip().lower()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass

    matches = _DURATION_PART_RE.findall(text)
    if not matches:
        return None

    total = 0.0
    for value_str, unit in matches:
        value = float(value_str)
        if unit == "ms":
            total += value / 1000.0
        elif unit == "s":
            total += value
        elif unit == "m":
            total += value * 60.0
        elif unit == "h":
            total += value * 3600.0
    return max(0.0, total)


def parse_retry_after_seconds(exc: Exception) -> Optional[float]:
    """Extract wait duration (seconds) from Groq 429 response headers or error message."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        for header_name in (
            "retry-after",
            "x-ratelimit-reset-tokens",
            "x-ratelimit-reset-requests",
        ):
            raw = headers.get(header_name)
            if raw:
                parsed = parse_duration_seconds(str(raw))
                if parsed is not None:
                    return parsed

    match = _RETRY_MSG_RE.search(str(exc))
    if match:
        return parse_duration_seconds(match.group(1))
    return None


def is_daily_rate_limit(
    exc: Exception, retry_after: Optional[float], max_wait_seconds: float = 120.0
) -> bool:
    """Return True if a 429 error reflects a daily (TPD/RPD) cap rather than a per-minute cap."""
    if _DAILY_LIMIT_RE.search(str(exc)):
        return True
    if retry_after is not None and retry_after > max_wait_seconds:
        return True
    return False


class SlidingWindowRateLimiter:
    """Thread-safe per-model sliding-window RPM/TPM pacer for Groq free-tier limits."""

    def __init__(
        self,
        rpm_limit: int = 30,
        tpm_limit: int = 8000,
        headroom: float = 0.85,
        window_seconds: float = 60.0,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.rpm_limit = max(1, rpm_limit)
        self.tpm_limit = max(1, tpm_limit)
        self.headroom = min(1.0, max(0.1, headroom))
        self.window_seconds = window_seconds
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._lock = threading.Lock()
        self._history: Dict[str, Deque[_WindowEntry]] = {}
        self._cooldown_until: Dict[str, float] = {}

    @property
    def effective_rpm(self) -> int:
        return max(1, int(self.rpm_limit * self.headroom))

    @property
    def effective_tpm(self) -> int:
        return max(1, int(self.tpm_limit * self.headroom))

    def _evict_expired(self, entries: Deque[_WindowEntry], now: float) -> None:
        cutoff = now - self.window_seconds
        while entries and entries[0].timestamp <= cutoff:
            entries.popleft()

    def _compute_wait_seconds(
        self, model: str, estimated_tokens: int, now: float
    ) -> float:
        wait_cooldown = max(0.0, self._cooldown_until.get(model, 0.0) - now)
        entries = self._history.setdefault(model, deque())
        self._evict_expired(entries, now)

        wait_rpm = 0.0
        if len(entries) >= self.effective_rpm:
            wait_rpm = max(0.0, (entries[0].timestamp + self.window_seconds) - now)

        tpm_budget = max(estimated_tokens, self.effective_tpm)
        used_tokens = sum(e.tokens for e in entries)
        wait_tpm = 0.0
        if used_tokens + estimated_tokens > tpm_budget:
            deficit = (used_tokens + estimated_tokens) - tpm_budget
            freed = 0
            for entry in entries:
                freed += entry.tokens
                if freed >= deficit:
                    wait_tpm = max(
                        0.0, (entry.timestamp + self.window_seconds) - now
                    )
                    break

        wait = max(wait_cooldown, wait_rpm, wait_tpm)
        return wait + 0.25 if wait > 0.0 else 0.0

    def acquire(self, model: str, estimated_tokens: int) -> _WindowEntry:
        """Block until a request with `estimated_tokens` fits within the RPM/TPM window."""
        tokens = max(1, estimated_tokens)
        while True:
            with self._lock:
                now = self._clock()
                wait = self._compute_wait_seconds(model, tokens, now)
                if wait <= 0.0:
                    entry = _WindowEntry(timestamp=now, tokens=tokens)
                    self._history.setdefault(model, deque()).append(entry)
                    return entry

            logger.info(
                "Rate limiter pacing request to stay within Groq RPM/TPM budget",
                extra={
                    "payload": {
                        "model": model,
                        "wait_seconds": round(wait, 2),
                        "estimated_tokens": tokens,
                        "effective_rpm": self.effective_rpm,
                        "effective_tpm": self.effective_tpm,
                    }
                },
            )
            self._sleep(wait)

    def record_actual_usage(
        self, entry: _WindowEntry, actual_tokens: Optional[int]
    ) -> None:
        """Reconcile a reserved token entry with actual usage reported by Groq."""
        if actual_tokens is None or actual_tokens <= 0:
            return
        with self._lock:
            entry.tokens = actual_tokens

    def notify_rate_limited(
        self, model: str, entry: _WindowEntry, retry_after: float
    ) -> None:
        """Drop a rejected reservation and enforce a cooldown floor after a 429 response."""
        with self._lock:
            entries = self._history.get(model)
            if entries:
                try:
                    entries.remove(entry)
                except ValueError:
                    pass
            target = self._clock() + max(0.0, retry_after)
            self._cooldown_until[model] = max(
                self._cooldown_until.get(model, 0.0), target
            )
