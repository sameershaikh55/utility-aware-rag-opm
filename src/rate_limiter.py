"""Proactive per-model RPM/TPM rate limiter and HTTP 429 retry utilities for Groq API."""

from __future__ import annotations

import math
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Mapping, Optional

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


def _header_get(headers: Mapping[str, str], name: str) -> Optional[str]:
    """Case-insensitive lookup in a response headers mapping."""
    target = name.lower()
    for key, value in headers.items():
        if key.lower() == target:
            return str(value)
    return None


class SlidingWindowRateLimiter:
    """Thread-safe per-model sliding-window RPM/TPM pacer with live header adaptation.

    Adapts per-model TPM limits from Groq's `x-ratelimit-limit-tokens` header and
    tracks daily-exhausted (RPD/TPD) models so callers immediately route to a
    fallback model instead of issuing doomed 429 requests.
    """

    def __init__(
        self,
        rpm_limit: int = 10,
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
        self._model_tpm_limits: Dict[str, int] = {}
        self._daily_exhausted_until: Dict[str, float] = {}
        self._limit_requests: Dict[str, int] = {}
        self._remaining_requests: Dict[str, int] = {}

    @property
    def effective_rpm(self) -> int:
        return max(1, int(self.rpm_limit * self.headroom))

    @property
    def effective_tpm(self) -> int:
        return max(1, int(self.tpm_limit * self.headroom))

    def effective_tpm_for(self, model: str) -> int:
        """Return effective TPM budget for a specific model (incorporating live headers)."""
        raw_tpm = self._model_tpm_limits.get(model, self.tpm_limit)
        return max(1, int(raw_tpm * self.headroom))

    def is_daily_exhausted(self, model: str) -> bool:
        """Return True if `model` has hit its daily RPD/TPD cap and is still in cooldown."""
        with self._lock:
            until = self._daily_exhausted_until.get(model)
            if until is None:
                return False
            if self._clock() >= until:
                del self._daily_exhausted_until[model]
                return False
            return True

    def mark_daily_exhausted(
        self,
        model: str,
        entry: Optional[_WindowEntry] = None,
        retry_after: Optional[float] = None,
    ) -> None:
        """Drop a rejected reservation and mark `model` exhausted for the daily window."""
        with self._lock:
            if entry is not None:
                entries = self._history.get(model)
                if entries:
                    try:
                        entries.remove(entry)
                    except ValueError:
                        pass
            until = (
                self._clock() + retry_after
                if retry_after is not None and retry_after > 0.0
                else float("inf")
            )
            self._daily_exhausted_until[model] = max(
                self._daily_exhausted_until.get(model, 0.0), until
            )

    def update_from_headers(
        self, model: str, headers: Optional[Mapping[str, str]]
    ) -> None:
        """Sync live TPM/RPD ceilings and remaining daily quota from Groq response headers."""
        if not headers:
            return

        limit_tokens_raw = _header_get(headers, "x-ratelimit-limit-tokens")
        limit_reqs_raw = _header_get(headers, "x-ratelimit-limit-requests")
        rem_reqs_raw = _header_get(headers, "x-ratelimit-remaining-requests")
        reset_reqs_raw = _header_get(headers, "x-ratelimit-reset-requests")

        with self._lock:
            if limit_tokens_raw:
                try:
                    live_tpm = int(float(limit_tokens_raw))
                    if live_tpm > 0:
                        prev_tpm = self._model_tpm_limits.get(model, self.tpm_limit)
                        self._model_tpm_limits[model] = live_tpm
                        if live_tpm != prev_tpm:
                            logger.info(
                                "Synced live Groq TPM ceiling from response headers",
                                extra={
                                    "payload": {
                                        "model": model,
                                        "previous_tpm": prev_tpm,
                                        "live_tpm": live_tpm,
                                        "effective_tpm": max(
                                            1, int(live_tpm * self.headroom)
                                        ),
                                    }
                                },
                            )
                except ValueError:
                    pass

            if limit_reqs_raw:
                try:
                    live_rpd = int(float(limit_reqs_raw))
                    if live_rpd > 0:
                        self._limit_requests[model] = live_rpd
                except ValueError:
                    pass

            if rem_reqs_raw is not None:
                try:
                    rem_reqs = int(float(rem_reqs_raw))
                    self._remaining_requests[model] = rem_reqs
                    limit_rpd = self._limit_requests.get(model)
                    if rem_reqs <= 0:
                        reset_secs = (
                            parse_duration_seconds(reset_reqs_raw)
                            if reset_reqs_raw
                            else None
                        )
                        until = (
                            self._clock() + reset_secs
                            if reset_secs is not None and reset_secs > 0.0
                            else float("inf")
                        )
                        self._daily_exhausted_until[model] = max(
                            self._daily_exhausted_until.get(model, 0.0), until
                        )
                        logger.warning(
                            "Groq daily request quota (RPD) exhausted per response headers",
                            extra={
                                "payload": {
                                    "model": model,
                                    "remaining_requests": rem_reqs,
                                    "limit_requests": limit_rpd,
                                    "reset_requests": reset_reqs_raw,
                                }
                            },
                        )
                    elif rem_reqs <= 20:
                        logger.warning(
                            "Groq daily request quota (RPD) running low",
                            extra={
                                "payload": {
                                    "model": model,
                                    "remaining_requests": rem_reqs,
                                    "limit_requests": limit_rpd,
                                }
                            },
                        )
                except ValueError:
                    pass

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

        tpm_budget = max(estimated_tokens, self.effective_tpm_for(model))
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
                eff_tpm = self.effective_tpm_for(model)

            logger.info(
                "Rate limiter pacing request to stay within Groq RPM/TPM budget",
                extra={
                    "payload": {
                        "model": model,
                        "wait_seconds": round(wait, 2),
                        "estimated_tokens": tokens,
                        "effective_rpm": self.effective_rpm,
                        "effective_tpm": eff_tpm,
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
