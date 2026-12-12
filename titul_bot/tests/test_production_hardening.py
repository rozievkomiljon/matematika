"""Phase 4 production-readiness hardening tests.

Covers Vision OCR fallback (401/timeout/malformed JSON/multi-image), safe
image decode/warp helpers for blurry/dark photos, Windows-safe image IO,
cleanup retention and dialect-aware DB engine options (SQLite vs Neon).
"""

from __future__ import annotations

import asyncio
import os
import time

import cv2
import httpx
import numpy as np
import pytest

from app.services.ocr_service import (
    OpenAICompatibleVisionOCR,
    _parse_json_safe,
    _safe_float,
)


class _FakeResp:
    def __init__(self, status_code: int, payload: dict, text: str = ""):
        self.status_code = status_code
        self._payload = payload
        self._text = text
        self.request = httpx.Request("POST", "https://primary.test/v1/chat/completions")

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}",
                request=self.request,
                response=httpx.Response(
                    self.status_code, content=self._text.encode(), request=self.request
                ),
            )

    def json(self):
        return self._payload


def _provider(**overrides) -> OpenAICompatibleVisionOCR:
    kwargs = dict(
        api_base_url="https://primary.test/v1",
        api_key="pk",
        model="primary-model",
        fallback_base_url="https://fallback.test/v1",
        fallback_api_key="fk",
        fallback_model="fallback-model",
    )
    kwargs.update(overrides)
    return OpenAICompatibleVisionOCR(**kwargs)


def _ok_payload(content: str) -> dict:
    return {"choices": [{"message": {"content": content}}]}


def test_vision_fallback_on_401(monkeypatch):
    calls: list[str] = []

    async def _fake_post(self, url, headers=None, json=None):
        calls.append(url)
        if "primary.test" in url:
            return _FakeResp(401, {"error": "bad key"}, text="invalid api key")
        return _FakeResp(
            200,
            _ok_payload('{"student_name": "Fallback Oquvchi", "name_confidence": 0.91}'),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)
    res = asyncio.run(
        _provider().extract_name_and_open_answers(b"fake_png", None, [])
    )
    assert res["student_name"] == "Fallback Oquvchi"
    assert res["name_confidence"] == 0.91
    assert any("primary.test" in u for u in calls)
    assert any("fallback.test" in u for u in calls)


def test_vision_fallback_on_timeout(monkeypatch):
    async def _fake_post(self, url, headers=None, json=None):
        if "primary.test" in url:
            raise httpx.ConnectTimeout(
                "timed out", request=httpx.Request("POST", url)
            )
        return _FakeResp(
            200, _ok_payload('{"student_name": "Timeout Ali", "name_confidence": 0.8}')
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)
    res = asyncio.run(
        _provider().extract_name_and_open_answers(b"fake_png", None, [])
    )
    assert res["student_name"] == "Timeout Ali"


def test_vision_multi_image_fallback_on_500(monkeypatch):
    calls: list[str] = []

    async def _fake_post(self, url, headers=None, json=None):
        calls.append(url)
        if "primary.test" in url:
            return _FakeResp(500, {"error": "boom"}, text="server error")
        return _FakeResp(
            200,
            _ok_payload(
                '{"answers": {"1": {"selected": "B", "confidence": 0.95}}}'
            ),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)
    res = asyncio.run(
        _provider()._vision_json_multi(
            ["abc"], "prompt", {"answers": {}}, max_tokens=128
        )
    )
    assert res["answers"]["1"]["selected"] == "B"
    assert any("fallback.test" in u for u in calls)


def test_malformed_json_and_non_object_payloads_fall_back(monkeypatch):
    assert _parse_json_safe("not json {{{", {"fallback": True}) == {"fallback": True}
    assert _parse_json_safe("[1, 2, 3]", {"fallback": True}) == {"fallback": True}
    assert _parse_json_safe('"just a string"', {"fallback": True}) == {"fallback": True}
    assert _safe_float("high") == 0.0
    assert _safe_float(None) == 0.0
    assert _safe_float("0.75") == 0.75

    async def _fake_post(self, url, headers=None, json=None):
        # Primary returns garbage; _parse_json_safe yields the empty fallback
        # dict instead of raising, so extraction completes with blank values.
        return _FakeResp(200, _ok_payload("Sorry, I cannot read this {{{"))

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)
    provider = _provider(
        fallback_base_url="", fallback_api_key="", fallback_model=""
    )
    res = asyncio.run(provider.extract_name_and_open_answers(b"fake_png", None, []))
    assert res["student_name"] == ""
    assert res["open_answers"] == {}


def test_scan_image_helpers_tolerate_corrupt_and_dark_photos():
    from app.bot.handlers.scan import (
        _decode_image_bytes_sync,
        _load_annotation_base,
        _warp_with_fallback_sync,
    )

    assert _decode_image_bytes_sync(b"not a jpeg at all") is None
    assert _decode_image_bytes_sync(b"") is None
    assert _decode_image_bytes_sync(None) is None

    dark = np.zeros((300, 400, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", dark)
    assert ok
    decoded = _decode_image_bytes_sync(buf.tobytes())
    assert decoded is not None and decoded.size > 0

    # Dark/blurry photo with no ArUco: CLAHE fallback must not raise.
    warped, aruco_ok = _warp_with_fallback_sync(decoded)
    assert aruco_ok is False
    assert warped is not None and warped.size > 0

    # Rotated synthetic noise also goes through the fallback path safely.
    rotated = cv2.rotate(decoded, cv2.ROTATE_90_CLOCKWISE)
    warped2, aruco_ok2 = _warp_with_fallback_sync(rotated)
    assert aruco_ok2 is False
    assert warped2.size > 0


def test_read_image_and_annotation_base_are_windows_safe(tmp_path):
    from app.services.omr_engine import read_image
    from app.bot.handlers.scan import _load_annotation_base

    img = np.full((40, 50, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    # Non-ASCII filename: cv2.imread would fail on Windows, read_image must not.
    path = tmp_path / "annotated_o'quvchi_ő.jpg"
    path.write_bytes(buf.tobytes())

    loaded = read_image(str(path))
    assert loaded is not None
    assert loaded.shape[:2] == (40, 50)
    base = _load_annotation_base(str(path))
    assert base.shape[:2] == (40, 50)
    # Missing/corrupt files fall back to a blank canvas instead of raising.
    blank = _load_annotation_base(str(tmp_path / "missing.jpg"))
    assert blank.shape == (1754, 1240, 3)


def test_cleanup_old_files_honours_retention_and_missing_dirs(tmp_path):
    from app.services.cleanup_service import cleanup_old_files

    root = tmp_path / "uploads" / "annotated"
    root.mkdir(parents=True)
    old = root / "old.jpg"
    fresh = root / "fresh.jpg"
    nested = root / "nested"
    nested.mkdir()
    nested_old = nested / "nested_old.jpg"
    for p in (old, fresh, nested_old):
        p.write_bytes(b"x")
    old_ts = time.time() - (31 * 86400)
    os.utime(old, (old_ts, old_ts))
    os.utime(nested_old, (old_ts, old_ts))

    removed = cleanup_old_files(
        [str(tmp_path / "uploads"), str(tmp_path / "does_not_exist")],
        max_age_days=30,
    )
    assert removed == 2
    assert not old.exists()
    assert not nested_old.exists()
    assert fresh.exists()


def test_engine_kwargs_are_dialect_aware():
    from app.db.session import _engine_kwargs

    sqlite_kwargs = _engine_kwargs("sqlite+aiosqlite:///./x.db")
    assert sqlite_kwargs["connect_args"] == {"timeout": 30}
    assert "pool_size" not in sqlite_kwargs
    assert sqlite_kwargs["pool_pre_ping"] is True

    pg_kwargs = _engine_kwargs(
        "postgresql+asyncpg://user:pass@db.example.com:5432/titul?ssl=require"
    )
    assert pg_kwargs["pool_size"] >= 1
    assert pg_kwargs["max_overflow"] >= 0
    assert pg_kwargs["pool_recycle"] > 0
    assert "connect_args" not in pg_kwargs


def test_annotate_and_save_releases_file_and_can_be_reopened(tmp_path):
    from app.services.omr_engine import annotate_and_save, read_image

    img = np.full((1754, 1240, 3), 255, dtype=np.uint8)
    saved, renamed = annotate_and_save(
        img,
        {},
        {"score": 1.0, "total": 1.0, "percentage": 100.0, "answers": {}, "anomalies": []},
        "Test Oquvchi",
        str(tmp_path),
    )
    assert renamed == "1_1 - Test_Oquvchi.jpg"
    assert os.path.exists(saved)
    # File must not be locked: immediate re-read and overwrite both work.
    again = read_image(saved)
    assert again is not None
    img2 = np.zeros((1754, 1240, 3), dtype=np.uint8)
    saved2, _ = annotate_and_save(
        img2,
        {},
        {"score": 1.0, "total": 1.0, "percentage": 100.0, "answers": {}, "anomalies": []},
        "Test Oquvchi",
        str(tmp_path),
    )
    assert saved2 == saved
