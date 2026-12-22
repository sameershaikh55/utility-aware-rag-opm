"""Unit tests for proactive RPM/TPM rate limiting and Groq 429 retry handling."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, List

import pytest

from src.config import AppConfig
from src.opm_engine import OPMEngine
from src.rate_limiter import (
    SlidingWindowRateLimiter,
    estimate_request_tokens,
    is_daily_rate_limit,
    parse_duration_seconds,
    parse_retry_after_seconds,
)


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.sleeps: List[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class _Fake429Error(Exception):
    def __init__(self, message: str, headers: dict[str, str] | None = None) -> None:
        super().__init__(message)
        self.status_code = 429
        self.response = SimpleNamespace(headers=headers or {})


def _make_completion(answer: str = "42", total_tokens: int = 1200) -> Any:
    payload = json.dumps(
        {
            "canonical_answer": answer,
            "raw_reasoning": "Grounded.",
            "context_entailed": True,
            "confidence_claim": 0.95,
        }
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=payload))],
        usage=SimpleNamespace(total_tokens=total_tokens),
    )


def test_parse_duration_and_retry_after() -> None:
    """Verify duration parsing across numeric, ms, s, and composite Go durations."""
    assert parse_duration_seconds("6.125s") == pytest.approx(6.125)
    assert parse_duration_seconds("562.5ms") == pytest.approx(0.5625)
    assert parse_duration_seconds("1m2.5s") == pytest.approx(62.5)
    assert parse_duration_seconds("10") == pytest.approx(10.0)

    exc_msg = _Fake429Error(
        "Rate limit reached on tokens per minute (TPM): Limit 8000, Used 7391, "
        "Requested 1426. Please try again in 6.127499999s."
    )
    assert parse_retry_after_seconds(exc_msg) == pytest.approx(6.1275, rel=1e-4)

    exc_hdr = _Fake429Error("429", headers={"retry-after": "4.5"})
    assert parse_retry_after_seconds(exc_hdr) == pytest.approx(4.5)


def test_daily_rate_limit_detection() -> None:
    """Verify TPD/RPD errors and long wait durations are classified as daily limits."""
    exc_tpd = _Fake429Error("Rate limit reached on tokens per day (TPD): Limit 200000")
    assert is_daily_rate_limit(exc_tpd, retry_after=10.0) is True

    exc_tpm = _Fake429Error("Rate limit reached on tokens per minute (TPM): Limit 8000")
    assert is_daily_rate_limit(exc_tpm, retry_after=7.5) is False
    assert is_daily_rate_limit(exc_tpm, retry_after=300.0) is True


def test_sliding_window_paces_tpm_and_rpm() -> None:
    """Verify SlidingWindowRateLimiter sleeps before exceeding effective TPM or RPM."""
    clock = _FakeClock()
    # Effective budget: 2 RPM (floor(3*0.85)=2), 3400 TPM (floor(4000*0.85)=3400)
    limiter = SlidingWindowRateLimiter(
        rpm_limit=3,
        tpm_limit=4000,
        headroom=0.85,
        window_seconds=60.0,
        clock_fn=clock.time,
        sleep_fn=clock.sleep,
    )

    e1 = limiter.acquire("openai/gpt-oss-20b", 1800)
    assert clock.sleeps == []

    # Reconciling actual tokens down to 1400 allows a second 1800-token request (1400+1800=3200 <= 3400)
    limiter.record_actual_usage(e1, 1400)
    limiter.acquire("openai/gpt-oss-20b", 1800)
    assert clock.sleeps == []

    # Third request hits effective RPM=2 and must wait until window expires
    limiter.acquire("openai/gpt-oss-20b", 500)
    assert len(clock.sleeps) == 1
    assert clock.sleeps[0] == pytest.approx(60.25)

    # A different model has its own independent bucket
    limiter.acquire("openai/gpt-oss-120b", 1800)
    assert len(clock.sleeps) == 1


def test_opm_engine_retries_same_model_on_429_without_switching() -> None:
    """Transient 429 on primary model should wait and retry primary, not switch to fallback."""
    clock = _FakeClock()
    limiter = SlidingWindowRateLimiter(
        rpm_limit=30,
        tpm_limit=8000,
        headroom=0.85,
        clock_fn=clock.time,
        sleep_fn=clock.sleep,
    )
    called_models: List[str] = []

    def fake_create(**kwargs: Any) -> Any:
        called_models.append(kwargs["model"])
        if len(called_models) == 1:
            raise _Fake429Error("Rate limit reached on TPM: Please try again in 3.0s.")
        return _make_completion(answer="Primary succeeded", total_tokens=1100)

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )
    cfg = AppConfig(
        groq_model="openai/gpt-oss-20b",
        fallback_model="openai/gpt-oss-120b",
        groq_max_retries=3,
    )
    engine = OPMEngine(config=cfg, groq_client=fake_client, rate_limiter=limiter)

    result = engine._call_groq_single_sample(
        messages=[{"role": "user", "content": "test query"}], sample_idx=0
    )
    assert result is not None
    assert result.canonical_answer == "Primary succeeded"
    assert called_models == ["openai/gpt-oss-20b", "openai/gpt-oss-20b"]
    assert len(clock.sleeps) == 1
    assert clock.sleeps[0] >= 3.5


def test_opm_engine_falls_back_on_non_429_and_daily_429() -> None:
    """400 JSON errors and daily TPD 429s should fall back to the secondary model."""
    clock = _FakeClock()
    limiter = SlidingWindowRateLimiter(
        rpm_limit=30,
        tpm_limit=8000,
        headroom=0.85,
        clock_fn=clock.time,
        sleep_fn=clock.sleep,
    )
    called_models: List[str] = []

    def fake_create(**kwargs: Any) -> Any:
        called_models.append(kwargs["model"])
        if kwargs["model"] == "openai/gpt-oss-20b":
            raise _Fake429Error(
                "Rate limit reached on tokens per day (TPD): Limit 200000"
            )
        return _make_completion(answer="Fallback succeeded", total_tokens=1100)

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )
    cfg = AppConfig(
        groq_model="openai/gpt-oss-20b",
        fallback_model="openai/gpt-oss-120b",
        groq_max_retries=3,
    )
    engine = OPMEngine(config=cfg, groq_client=fake_client, rate_limiter=limiter)

    result = engine._call_groq_single_sample(
        messages=[{"role": "user", "content": "test query"}], sample_idx=0
    )
    assert result is not None
    assert result.canonical_answer == "Fallback succeeded"
    assert called_models == ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
    assert clock.sleeps == []


def test_estimate_request_tokens_includes_max_tokens() -> None:
    """Token estimate should cover both prompt text and max_tokens reservation."""
    msgs = [{"role": "user", "content": "a" * 3500}]
    est = estimate_request_tokens(msgs, max_tokens=800)
    assert est == 1000 + 40 + 800


def test_header_sync_adapts_tpm_and_detects_rpd_exhaustion() -> None:
    """Live x-ratelimit-* headers should update per-model TPM and mark RPD exhaustion."""
    clock = _FakeClock()
    limiter = SlidingWindowRateLimiter(
        rpm_limit=10,
        tpm_limit=8000,
        headroom=0.85,
        clock_fn=clock.time,
        sleep_fn=clock.sleep,
    )
    assert limiter.effective_tpm_for("openai/gpt-oss-20b") == 6800
    assert limiter.is_daily_exhausted("openai/gpt-oss-20b") is False

    # Developer Tier headers raise TPM ceiling dynamically for that model
    limiter.update_from_headers(
        "openai/gpt-oss-20b",
        {
            "x-ratelimit-limit-tokens": "250000",
            "x-ratelimit-limit-requests": "1000",
            "x-ratelimit-remaining-requests": "999",
        },
    )
    assert limiter.effective_tpm_for("openai/gpt-oss-20b") == 212500
    # Unseen model keeps default 8,000 TPM
    assert limiter.effective_tpm_for("openai/gpt-oss-120b") == 6800

    # Remaining requests reaching 0 marks the model daily-exhausted until reset
    limiter.update_from_headers(
        "openai/gpt-oss-20b",
        {
            "x-ratelimit-limit-requests": "100",
            "x-ratelimit-remaining-requests": "0",
            "x-ratelimit-reset-requests": "14m24s",
        },
    )
    assert limiter.is_daily_exhausted("openai/gpt-oss-20b") is True
    # Advancing clock past 14m24s (864s) clears exhaustion
    clock.now += 865.0
    assert limiter.is_daily_exhausted("openai/gpt-oss-20b") is False


def test_opm_engine_skips_daily_exhausted_primary_on_subsequent_calls() -> None:
    """Once primary hits RPD/TPD, subsequent samples should route straight to fallback."""
    clock = _FakeClock()
    limiter = SlidingWindowRateLimiter(
        rpm_limit=10,
        tpm_limit=8000,
        headroom=0.85,
        clock_fn=clock.time,
        sleep_fn=clock.sleep,
    )
    called_models: List[str] = []

    def fake_raw_create(**kwargs: Any) -> Any:
        called_models.append(kwargs["model"])
        if kwargs["model"] == "openai/gpt-oss-20b":
            raise _Fake429Error(
                "Rate limit reached on requests per day (RPD): Limit 100. Please try again in 14m24s."
            )
        completion = _make_completion(answer="Fallback succeeded", total_tokens=1100)
        return SimpleNamespace(
            headers={
                "x-ratelimit-limit-tokens": "8000",
                "x-ratelimit-limit-requests": "100",
                "x-ratelimit-remaining-requests": "98",
            },
            parse=lambda: completion,
        )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                with_raw_response=SimpleNamespace(create=fake_raw_create)
            )
        )
    )
    cfg = AppConfig(
        groq_model="openai/gpt-oss-20b",
        fallback_model="openai/gpt-oss-120b",
        groq_max_retries=3,
    )
    engine = OPMEngine(config=cfg, groq_client=fake_client, rate_limiter=limiter)

    # First call hits primary -> 429 RPD -> falls back to secondary
    res1 = engine._call_groq_single_sample(
        messages=[{"role": "user", "content": "query 1"}], sample_idx=0
    )
    # Second call skips daily-exhausted primary immediately and calls secondary directly
    res2 = engine._call_groq_single_sample(
        messages=[{"role": "user", "content": "query 2"}], sample_idx=1
    )

    assert res1 is not None and res1.canonical_answer == "Fallback succeeded"
    assert res2 is not None and res2.canonical_answer == "Fallback succeeded"
    assert called_models == [
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-120b",
    ]
    assert limiter.is_daily_exhausted("openai/gpt-oss-20b") is True
