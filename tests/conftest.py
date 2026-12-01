"""Pytest-wide safeguards ensuring unit tests never make live Groq API calls."""

from __future__ import annotations

from typing import Any

import pytest


@pytest.fixture(autouse=True)
def _block_live_groq_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent any test from accidentally instantiating a live Groq API client."""

    def _forbid_live_client(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(
            "Live Groq API calls are disabled during pytest. "
            "Pass groq_client=None (offline mode) or a mock client."
        )

    monkeypatch.setattr("src.config.get_groq_client", _forbid_live_client)
    monkeypatch.setattr("src.opm_engine.get_groq_client", _forbid_live_client)
