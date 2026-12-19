"""Targeted audit & hardening tests covering rate limits, initData expiry,
OCR table-background preprocessing, Rasch edge cases, Excel formula/delta
sanitization, Mini App 401 UX, and legacy schema migrations."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import time
import urllib.parse
from types import SimpleNamespace
from unittest.mock import AsyncMock

import cv2
import numpy as np
import openpyxl
import pytest
import pytest_asyncio
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.api import main as api_main
from app.api.main import _rate_limiter, _validate_init_data
from app.api.main import app as fastapi_app
from app.bot.handlers import scan as scan_handlers
from app.config import settings
from app.db import session as db_session_mod
from app.db.repository import (
    create_exam,
    create_submission,
    create_teacher,
    grant_allowed_user,
)
from app.db.session import Base, ensure_schema_columns
from app.services.export_service import _sanitize_excel_value, export_exam_excel
from app.services.ocr_service import normalize_ocr_student_name
from app.services.omr_engine import crop_external_header_variant
from app.services.rasch_service import compute_rasch_1pl


def _build_init_data(
    user_id: int,
    bot_token: str,
    *,
    auth_date: int | None = None,
    include_auth_date: bool = True,
) -> str:
    fields = {
        "query_id": "AAEAAAE",
        "user": json.dumps({"id": user_id, "first_name": "Ustoz", "username": f"u{user_id}"}),
    }
    if include_auth_date:
        fields["auth_date"] = str(int(time.time()) if auth_date is None else auth_date)
    dcs = "\n".join(f"{k}={fields[k]}" for k in sorted(fields))
    secret = hmac.new(b"WebAppData", bot_token.encode(), hashlib.sha256).digest()
    fields["hash"] = hmac.new(secret, dcs.encode(), hashlib.sha256).hexdigest()
    return urllib.parse.urlencode(fields)


@pytest_asyncio.fixture
async def audit_db(tmp_path, monkeypatch):
    db_path = tmp_path / "audit_test.db"
    test_engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    test_factory = async_sessionmaker(test_engine, expire_on_commit=False)

    monkeypatch.setattr(db_session_mod, "engine", test_engine)
    monkeypatch.setattr(db_session_mod, "async_session_factory", test_factory)
    monkeypatch.setattr(api_main, "async_session_factory", test_factory)
    monkeypatch.setattr(scan_handlers, "async_session_factory", test_factory)

    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    _rate_limiter.reset()
    try:
        yield test_factory
    finally:
        _rate_limiter.reset()
        await test_engine.dispose()


# ---------------------------------------------------------------------------
# 1. initData 24h expiry, future auth_date, missing auth_date & Mini App UX
# ---------------------------------------------------------------------------


def test_validate_init_data_expiry_future_and_missing_auth_date():
    token = "123456:HARDENING_TOKEN"
    now = int(time.time())

    # Valid fresh initData
    fresh = _build_init_data(101, token, auth_date=now - 60)
    parsed = _validate_init_data(fresh, token, max_age_seconds=86400)
    assert parsed["user_obj"]["id"] == 101

    # Expired (>24h) must specifically report "expired" (not "invalid")
    expired = _build_init_data(101, token, auth_date=now - 86405)
    with pytest.raises(ValueError, match="expired"):
        _validate_init_data(expired, token, max_age_seconds=86400)

    # Future timestamp (>5m skew) must specifically report "future"
    future = _build_init_data(101, token, auth_date=now + 600)
    with pytest.raises(ValueError, match="future"):
        _validate_init_data(future, token, max_age_seconds=86400)

    # Missing auth_date must be rejected
    no_date = _build_init_data(101, token, include_auth_date=False)
    with pytest.raises(ValueError, match="auth_date missing"):
        _validate_init_data(no_date, token, max_age_seconds=86400)

    # Non-numeric auth_date must be rejected as invalid
    fields = {
        "auth_date": "not-a-number",
        "user": json.dumps({"id": 101}),
    }
    dcs = "\n".join(f"{k}={fields[k]}" for k in sorted(fields))
    secret = hmac.new(b"WebAppData", token.encode(), hashlib.sha256).digest()
    fields["hash"] = hmac.new(secret, dcs.encode(), hashlib.sha256).hexdigest()
    with pytest.raises(ValueError, match="auth_date invalid"):
        _validate_init_data(urllib.parse.urlencode(fields), token)


def test_miniapp_html_handles_401_session_expiry_gracefully():
    client = TestClient(fastapi_app)
    resp = client.get("/scanner")
    assert resp.status_code == 200
    html = resp.text
    assert "Sessiya muddati tugadi. Ilovani yopib, botdan qayta oching" in html
    assert "btnReinitApp" in html
    assert "btnCloseApp" in html
    assert "getInitData" in html
    assert "stopCameraStream" in html


# ---------------------------------------------------------------------------
# 2. Rate limiting (429), malformed Content-Length (400), & pixel guard (413)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_api_rate_limit_per_teacher_and_isolation(audit_db, monkeypatch):
    async with audit_db() as session:
        t1 = await create_teacher(session, telegram_id=910001, full_name="RL One")
        await create_teacher(session, telegram_id=910002, full_name="RL Two")
        await grant_allowed_user(session, telegram_user_id=910001, role="teacher")
        await grant_allowed_user(session, telegram_user_id=910002, role="teacher")
        e1 = await create_exam(
            session,
            teacher_id=t1.id,
            title="RL Exam",
            sections_json=[{"type": "mcq_4", "start": 1, "end": 5}],
            answer_key_json={"closed": {"1": "A"}, "open": {}},
        )
        sub1 = await create_submission(
            session,
            exam_id=e1.id,
            student_name="Ali",
            raw_ocr_name="Ali",
            score=1.0,
            total=1.0,
            answers_json={"closed": {"1": "A"}, "open": {}, "wrong": []},
        )
        await session.commit()

    monkeypatch.setattr(settings, "DEV_MODE", False)
    monkeypatch.setattr(settings, "TELEGRAM_BOT_TOKEN", "999111:RL_TEST_TOKEN")
    monkeypatch.setattr(settings, "ADMIN_IDS", "5582178765")
    monkeypatch.setattr(settings, "RATE_LIMIT_SCAN_PER_MIN", 2)
    monkeypatch.setattr(settings, "RATE_LIMIT_MUTATION_PER_MIN", 2)

    t1_hdr = {"X-Telegram-Init-Data": _build_init_data(910001, settings.TELEGRAM_BOT_TOKEN)}
    t2_hdr = {"X-Telegram-Init-Data": _build_init_data(910002, settings.TELEGRAM_BOT_TOKEN)}
    client = TestClient(fastapi_app)

    # /api/scan: first 2 requests pass rate limiter (400 bad image), 3rd gets 429
    for _ in range(2):
        r = client.post(
            "/api/scan",
            data={"exam_id": str(e1.id)},
            files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")},
            headers=t1_hdr,
        )
        assert r.status_code == 400
    r_limited = client.post(
        "/api/scan",
        data={"exam_id": str(e1.id)},
        files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")},
        headers=t1_hdr,
    )
    assert r_limited.status_code == 429
    assert int(r_limited.headers["retry-after"]) >= 1

    # Separate teacher is NOT blocked by Teacher 1's rate limit
    r_t2 = client.post(
        "/api/scan",
        data={"exam_id": str(e1.id)},
        files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")},
        headers=t2_hdr,
    )
    assert r_t2.status_code == 403

    # /api/submissions/* PATCH rate limit
    for _ in range(2):
        r = client.patch(
            f"/api/submissions/{sub1.id}",
            json={"student_name": "Ali A."},
            headers=t1_hdr,
        )
        assert r.status_code == 200
    r_patch_429 = client.patch(
        f"/api/submissions/{sub1.id}",
        json={"student_name": "Ali B."},
        headers=t1_hdr,
    )
    assert r_patch_429.status_code == 429


def test_api_malformed_content_length_and_image_pixel_guard(monkeypatch):
    client = TestClient(fastapi_app)
    r_bad = client.post(
        "/api/scan",
        content=b"abc",
        headers={"Content-Length": "not-an-int", "Content-Type": "application/octet-stream"},
    )
    assert r_bad.status_code == 400

    # Pixel-count guard rejects huge decoded images cleanly (413)
    monkeypatch.setattr(settings, "MAX_IMAGE_PIXELS", 5000)
    big = np.full((120, 120, 3), 255, dtype=np.uint8)  # 14,400 px > 5,000
    ok, buf = cv2.imencode(".png", big)
    assert ok
    with pytest.raises(api_main.HTTPException) as exc_info:
        api_main._decode_image_safe(buf.tobytes())
    assert exc_info.value.status_code == 413


@pytest.mark.asyncio
async def test_pdf_max_pages_guard_rejects_oversized_pdf(audit_db, monkeypatch):
    async with audit_db() as session:
        t1 = await create_teacher(session, telegram_id=920001, full_name="PDF Ustoz")
        ex = await create_exam(
            session,
            teacher_id=t1.id,
            title="PDF Limit",
            sections_json=[{"type": "mcq_4", "start": 1, "end": 5}],
            answer_key_json={"closed": {"1": "A"}, "open": {}},
        )
        await session.commit()

    monkeypatch.setattr(settings, "PDF_MAX_PAGES", 2)

    class _FakeDoc:
        closed = False

        def __len__(self):
            return 5

        def close(self):
            self.closed = True

    fake_doc = _FakeDoc()
    monkeypatch.setattr("pypdfium2.PdfDocument", lambda _b: fake_doc)
    monkeypatch.setattr(scan_handlers, "_download_telegram_file", AsyncMock(return_value=b"%PDF-1.4"))
    monkeypatch.setattr(scan_handlers, "_resolve_active_exam_id", AsyncMock(return_value=ex.id))

    msg = SimpleNamespace(
        from_user=SimpleNamespace(id=920001, full_name="PDF Ustoz"),
        document=SimpleNamespace(file_id="f1", mime_type="application/pdf", file_name="big.pdf"),
        answer=AsyncMock(),
    )
    await scan_handlers._process_pdf_document(msg, bot=SimpleNamespace(), state=None)
    assert fake_doc.closed is True
    msg.answer.assert_awaited_once()
    assert "limitdan" in msg.answer.call_args.args[0].lower()


# ---------------------------------------------------------------------------
# 3. OCR table-background header preprocessing & student name normalization
# ---------------------------------------------------------------------------


def test_crop_external_header_trims_dark_table_and_normalizes_names():
    # White paper sitting on dark brown table margins
    img = np.full((1000, 800, 3), (35, 45, 65), dtype=np.uint8)
    img[80:950, 90:710] = (240, 240, 240)
    cv2.putText(img, "ISM VA FAMILIYA: Karimov Ali", (130, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 40), 2)

    hdr_bytes = crop_external_header_variant(img, top_ratio=0.45)
    assert hdr_bytes is not None
    arr = np.frombuffer(hdr_bytes, np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert decoded is not None
    # Dark desk border should be trimmed so decoded width is narrower than original 800 px
    assert decoded.shape[1] < 800
    assert decoded.shape[0] < 450
    assert decoded.shape[1] >= int(800 * 0.55)

    assert normalize_ocr_student_name("") == "Noma'lum"
    assert normalize_ocr_student_name("   ") == "Noma'lum"
    assert normalize_ocr_student_name("null") == "Noma'lum"
    assert normalize_ocr_student_name("N/A") == "Noma'lum"
    assert normalize_ocr_student_name("—") == "Noma'lum"
    assert normalize_ocr_student_name("  Karimov   Ali ") == "Karimov Ali"


# ---------------------------------------------------------------------------
# 4. Rasch edge cases & Excel formula injection / delta matching
# ---------------------------------------------------------------------------


def test_rasch_edge_cases_all_correct_all_wrong_single_and_partial_wrong():
    ak = {"closed": {str(i): "A" for i in range(1, 6)}, "open": {}}

    # All-correct & all-wrong pair (N=2 small cohort)
    subs = [
        SimpleNamespace(
            id=1,
            student_name="All Correct",
            variant="1",
            score=5.0,
            total=5.0,
            percentage=100.0,
            answers_json={"closed": {str(i): "A" for i in range(1, 6)}, "open": {}, "wrong": []},
        ),
        SimpleNamespace(
            id=2,
            student_name="All Wrong",
            variant="1",
            score=0.0,
            total=5.0,
            percentage=0.0,
            answers_json={"closed": {str(i): "B" for i in range(1, 6)}, "open": {}, "wrong": ["1", "2", "3", "4", "5"]},
        ),
    ]
    res = compute_rasch_1pl(subs, ak)
    assert res["per_submission"][1]["t_score"] > res["per_submission"][2]["t_score"]
    assert math.isfinite(res["per_submission"][1]["logit"])
    assert math.isfinite(res["per_submission"][2]["logit"])

    # Legacy fixture with score=0 and incomplete wrong list must NOT score unanswered items correct
    legacy_zero = SimpleNamespace(
        id=3,
        student_name="Blank Legacy",
        variant="1",
        score=0.0,
        total=5.0,
        percentage=0.0,
        answers_json={"wrong": ["1"]},
    )
    res_zero = compute_rasch_1pl([legacy_zero], ak)
    assert res_zero["per_submission"][3]["raw_score"] == 0

    # Non-finite score/total fallback (no answer key)
    nan_sub = SimpleNamespace(id=4, student_name="NaN", score=float("nan"), total=float("inf"))
    res_nan = compute_rasch_1pl([nan_sub], {})
    assert math.isfinite(res_nan["per_submission"][4]["t_score"])
    assert res_nan["per_submission"][4]["raw_score"] == 0


def test_excel_formula_injection_and_raw_name_delta_lookup(tmp_path):
    assert _sanitize_excel_value("=1+1") == "'=1+1"
    assert _sanitize_excel_value("+SUM(A1)") == "'+SUM(A1)"
    assert _sanitize_excel_value("-1+2") == "'-1+2"
    assert _sanitize_excel_value("@cmd") == "'@cmd"
    assert _sanitize_excel_value("\t+cmd") == "'\t+cmd"
    assert _sanitize_excel_value("   -cmd") == "'   -cmd"
    assert _sanitize_excel_value(float("nan")) == ""
    assert _sanitize_excel_value(float("inf")) == ""
    assert _sanitize_excel_value(42) == 42

    exam = SimpleNamespace(
        id=77,
        title="Sanitize Test",
        group_name="G-1",
        closed_count=3,
        open_count=0,
        answer_key_json={"closed": {"1": "A", "2": "B", "3": "=BAD"}, "open": {}},
        sections_json=[{"type": "mcq_4", "start": 1, "end": 3}],
    )
    subs = [
        SimpleNamespace(
            id=1,
            student_name="-Aliyev",
            variant="1",
            score=2.0,
            total=3.0,
            percentage=66.67,
            answers_json={"closed": {"1": "A", "2": "B", "3": "C"}, "open": {}, "wrong": ["3"]},
            anomalies_json=[],
        ),
        SimpleNamespace(
            id=2,
            student_name="=CMD|'/c calc'!A0",
            variant="1",
            score=1.0,
            total=3.0,
            percentage=33.33,
            answers_json={"closed": {"1": "A", "2": "=D", "3": "C"}, "open": {}, "wrong": ["2", "3"]},
            anomalies_json=[],
        ),
    ]
    out_xlsx = tmp_path / "sanitized.xlsx"
    export_exam_excel(exam, subs, out_xlsx, progress_deltas={"-aliyev": 12.0})

    wb = openpyxl.load_workbook(out_xlsx)
    ws = wb["Natijalar"]
    # Names are sanitized
    assert ws.cell(2, 2).value == "'-Aliyev"
    assert ws.cell(3, 2).value == "'=CMD|'/c calc'!A0"
    # Raw-name delta lookup matched "-Aliyev" -> "+12%"
    headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
    d_col = headers.index("Dinamika") + 1
    assert ws.cell(2, d_col).value == "+12%"
    # Summary formula formatting
    assert ws.cell(5, 4).value == "=AVERAGE(D2:D3)"
    assert ws.cell(5, 4).number_format == "0.00"
    wb.close()


# ---------------------------------------------------------------------------
# 5. Legacy DB schema migration adds telegram_file_id + indexes idempotently
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_legacy_migration_adds_telegram_file_id_and_indexes(tmp_path):
    db_path = tmp_path / "legacy_audit.db"
    eng = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    try:
        async with eng.begin() as conn:
            await conn.execute(
                text(
                    "CREATE TABLE teachers (id INTEGER PRIMARY KEY, telegram_id BIGINT UNIQUE, full_name VARCHAR(255))"
                )
            )
            await conn.execute(
                text(
                    "CREATE TABLE student_groups (id INTEGER PRIMARY KEY, teacher_id INTEGER, name VARCHAR(255), roster_json JSON)"
                )
            )
            await conn.execute(
                text(
                    "CREATE TABLE students (id INTEGER PRIMARY KEY, group_id INTEGER, full_name VARCHAR(255))"
                )
            )
            await conn.execute(
                text(
                    "CREATE TABLE exams (id INTEGER PRIMARY KEY, teacher_id INTEGER, title VARCHAR(255), group_name VARCHAR(100), answer_key_json JSON)"
                )
            )
            await conn.execute(
                text(
                    "CREATE TABLE submissions (id INTEGER PRIMARY KEY, exam_id INTEGER, student_name VARCHAR(255), raw_ocr_name VARCHAR(255), score FLOAT, total FLOAT, percentage FLOAT)"
                )
            )

        async with eng.begin() as conn:
            added1 = await ensure_schema_columns(conn)
        assert ("submissions", "telegram_file_id") in added1
        assert ("submissions", "variant") in added1
        assert ("exams", "group_id") in added1
        assert ("students", "telegram_user_id") in added1

        # Verify indexes were created for migrated columns
        async with eng.connect() as conn:
            exam_idxs = {r[1] for r in (await conn.execute(text("PRAGMA index_list(exams)"))).fetchall()}
            stud_idxs = {r[1] for r in (await conn.execute(text("PRAGMA index_list(students)"))).fetchall()}
        assert "ix_exams_group_id" in exam_idxs
        assert "ix_students_telegram_user_id" in stud_idxs

        # Second run must be 100% idempotent
        async with eng.begin() as conn:
            added2 = await ensure_schema_columns(conn)
        assert added2 == []

        # ORM read works on migrated table
        factory = async_sessionmaker(eng, expire_on_commit=False, class_=AsyncSession)
        async with factory() as session:
            rows = (await session.execute(text("SELECT COUNT(*) FROM submissions"))).scalar_one()
            assert rows == 0
    finally:
        await eng.dispose()


def test_math_grader_fast_path_and_lru_cache_rejects_invalid_strings():
    from app.services.math_grader import _are_math_equivalent_cached, are_math_equivalent

    _are_math_equivalent_cached.cache_clear()
    assert are_math_equivalent("36", "36") is True
    assert are_math_equivalent("36/2", "36/2") is True
    assert are_math_equivalent("1/2", "0,5") is True
    assert are_math_equivalent("10", "11") is False
    # Identical syntax-invalid tokens must NOT short-circuit to True
    assert are_math_equivalent("???", "???") is False
    assert are_math_equivalent("(((", "(((") is False
    # Second identical lookup must hit the bounded LRU cache
    assert are_math_equivalent("1/2", "0,5") is True
    info = _are_math_equivalent_cached.cache_info()
    assert info.hits >= 1
    assert info.maxsize == 4096
