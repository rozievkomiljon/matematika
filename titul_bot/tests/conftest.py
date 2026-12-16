"""Shared pytest fixtures isolating test runs from local developer ``.env`` settings."""

from __future__ import annotations

import pytest

from app.config import settings


@pytest.fixture(autouse=True)
def _isolate_admin_ids_for_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests deterministic even when local ``.env`` sets ``ADMIN_IDS``."""
    monkeypatch.setattr(settings, "ADMIN_IDS", "")
