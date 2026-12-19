"""Phase 5 — FastAPI endpoint tests for the Titul Varaq Mini App scanner.

Uses FastAPI TestClient with DEV_MODE=true and OCR_MODE=mock so no live
Telegram token or OCR API is required.

Covers:
  * GET /health
  * GET /scanner
  * POST /api/scan with a tilted synthetic sheet (Phase 1 render_synthetic_sheet)
  * PATCH /api/submissions/{id} verifying score > 0, percentage, and renamed_filename updates
  * exam_dashboard_keyboard WebApp button when WEBAPP_URL is set
"""

import asyncio
import os
import sys
import tempfile

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

# Ensure the project root (parent of 'app' and 'tests') is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.api.main import app  # noqa: E402
from app.bot.keyboards import exam_dashboard_keyboard  # noqa: E402
from app.config import settings  # noqa: E402
from app.db.repository import (  # noqa: E402
    create_exam,
    create_teacher,
    get_submission,
)
from app.db.session import Base, async_session_factory, engine, init_db  # noqa: E402
from app.services.sheet_generator import (  # noqa: E402
    generate_exam_sheet,
    render_synthetic_sheet,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def prepare_database():
    async def _create_all():
        await init_db()
        await engine.dispose()

    asyncio.run(_create_all())

    yield

    async def _drop_all():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await engine.dispose()

    asyncio.run(_drop_all())


@pytest.fixture
def client():
    prev_dev = settings.DEV_MODE
    prev_ocr = settings.OCR_MODE
    os.environ["DEV_MODE"] = "true"
    os.environ["OCR_MODE"] = "mock"
    settings.DEV_MODE = True
    settings.OCR_MODE = "mock"
    try:
        with TestClient(app) as c:
            yield c
    finally:
        settings.DEV_MODE = prev_dev
        settings.OCR_MODE = prev_ocr


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_synthetic_exam(
    sections, title="API Test Exam", telegram_id=555666777, roster=None
):
    async def _create():
        async with async_session_factory() as session:
            teacher = await create_teacher(
                session, telegram_id=telegram_id, full_name="API Teacher"
            )
            answer_key = {"closed": {}, "open": {}}
            for s in sections:
                stype = s["type"]
                for q in range(s["start"], s["end"] + 1):
                    qstr = str(q)
                    if stype in ("mcq_4", "mcq_6"):
                        answer_key["closed"][qstr] = "A"
                    elif stype == "open_single":
                        answer_key["open"][qstr] = "1/2"
                    elif stype == "open_ab":
                        answer_key["open"][f"{qstr}a"] = "1/2"
                        answer_key["open"][f"{qstr}b"] = "1/2"

            exam = await create_exam(
                session,
                teacher_id=teacher.id,
                title=title,
                group_name="API-G",
                sections_json=sections,
                answer_key_json=answer_key,
                roster_json=roster,
            )
            tmpdir = tempfile.mkdtemp()
            pdf_path = os.path.join(tmpdir, "sheet.pdf")
            template_map = generate_exam_sheet(
                exam.id, title, "API-G", sections, pdf_path
            )
            exam.template_map_json = template_map
            await session.commit()
            exam_id = exam.id
        await engine.dispose()
        return exam_id

    return asyncio.run(_create())


def _build_distorted_sheet(sections, filled, exam_id):
    """Create a tilted synthetic sheet with a lighting gradient (like a phone photo)."""
    tmpdir = tempfile.mkdtemp()
    pdf_path = os.path.join(tmpdir, "sheet.pdf")
    tm = generate_exam_sheet(exam_id, "API Test", "API-G", sections, pdf_path)

    clean = render_synthetic_sheet(
        exam_id, sections, tm, filled, "API Oquvchi", defects=[]
    )
    h, w = clean.shape[:2]

    # Gradient (vignette)
    Y = np.linspace(0.85, 1.0, h)[:, None].astype(np.float32)
    X = np.linspace(0.85, 1.0, w)[None, :].astype(np.float32)
    shaded = (clean.astype(np.float32) * (Y * X)[..., None]).astype(np.uint8)

    # Mild perspective tilt
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[15, 10], [w - 15, 20], [w - 10, h - 40], [20, h - 30]])
    M = cv2.getPerspectiveTransform(src, dst)
    distorted = cv2.warpPerspective(shaded, M, (w, h), borderValue=255)

    return distorted, tm


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_scanner(client):
    resp = client.get("/scanner")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    assert b"Telegram.WebApp" in resp.content
    assert b"facingMode" in resp.content
    assert b"Keyingi varaq" in resp.content
    assert b"1600" in resp.content
    assert b"0.82" in resp.content


def test_post_api_scan(client):
    sections = [
        {"type": "mcq_4", "start": 1, "end": 10},
        {"type": "open_single", "start": 11, "end": 12},
    ]
    exam_id = _make_synthetic_exam(sections, telegram_id=555666778)

    # q=4 and q=8 map to "A", matching answer_key -> score=2.0 out of total=12.0
    filled = {str(q): ["A", "B", "C", "D"][q % 4] for q in range(1, 11)}
    filled["11"] = "1/2"
    filled["12"] = "x=5"

    distorted, _ = _build_distorted_sheet(sections, filled, exam_id)

    ok, buf = cv2.imencode(".jpg", distorted)
    assert ok

    resp = client.post(
        "/api/scan",
        files={"file": ("sheet.jpg", buf.tobytes(), "image/jpeg")},
        data={"exam_id": str(exam_id), "telegram_init_data": ""},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()

    assert data["submission_id"] is not None
    assert data["student_name"] == "Mock O'quvchi"
    assert data["score"] == 2.0
    assert data["score"] > 0
    assert data["total"] == 12.0
    assert data["percentage"] == 16.67
    assert data["renamed_filename"] == "2_12 - Mock_O'quvchi.jpg"

    async def _check():
        async with async_session_factory() as session:
            sub = await get_submission(session, submission_id=data["submission_id"])
        await engine.dispose()
        return sub

    sub = asyncio.run(_check())
    assert sub is not None
    assert sub.student_name == "Mock O'quvchi"
    assert sub.score == 2.0
    assert sub.total == 12.0
    assert sub.percentage == 16.67
    assert sub.renamed_filename == "2_12 - Mock_O'quvchi.jpg"


def test_patch_submission_rename_and_score(client):
    sections = [{"type": "mcq_4", "start": 1, "end": 5}]
    exam_id = _make_synthetic_exam(sections, telegram_id=555666779)

    # All 5 closed questions marked "A", matching answer_key -> score=5.0, total=5.0
    filled = {str(q): "A" for q in range(1, 6)}
    distorted, _ = _build_distorted_sheet(sections, filled, exam_id)

    ok, buf = cv2.imencode(".jpg", distorted)
    assert ok

    resp = client.post(
        "/api/scan",
        files={"file": ("sheet.jpg", buf.tobytes(), "image/jpeg")},
        data={"exam_id": str(exam_id), "telegram_init_data": ""},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    sub_id = data["submission_id"]
    orig_filename = data["renamed_filename"]
    assert data["score"] == 5.0
    assert data["total"] == 5.0
    assert data["percentage"] == 100.0
    assert orig_filename == "5_5 - Mock_O'quvchi.jpg"

    # Rename student
    resp = client.patch(
        f"/api/submissions/{sub_id}",
        json={"student_name": "Yangi Ism"},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["student_name"] == "Yangi Ism"
    assert data["score"] == 5.0
    assert data["total"] == 5.0
    assert data["percentage"] == 100.0
    assert data["renamed_filename"] == "5_5 - Yangi_Ism.jpg"
    assert data["renamed_filename"] != orig_filename

    # Update score
    resp = client.patch(
        f"/api/submissions/{sub_id}",
        json={"score": 3.0},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["score"] == 3.0
    assert data["total"] == 5.0
    assert data["percentage"] == 60.0
    assert data["renamed_filename"] == "3_5 - Yangi_Ism.jpg"

    async def _check():
        async with async_session_factory() as session:
            sub = await get_submission(session, submission_id=sub_id)
        await engine.dispose()
        return sub

    sub = asyncio.run(_check())
    assert sub is not None
    assert sub.student_name == "Yangi Ism"
    assert sub.score == 3.0
    assert sub.total == 5.0
    assert sub.percentage == 60.0
    assert sub.renamed_filename == "3_5 - Yangi_Ism.jpg"


def test_patch_submission_not_found(client):
    resp = client.patch("/api/submissions/999999", json={"student_name": "Nope"})
    assert resp.status_code == 404


def test_dashboard_keyboard_webapp_button():
    kb_with = exam_dashboard_keyboard(42, webapp_url="https://titul.example.com/")
    buttons_with = [btn for row in kb_with.inline_keyboard for btn in row]
    webapp_btns = [b for b in buttons_with if b.web_app is not None]
    assert len(webapp_btns) == 1
    assert webapp_btns[0].text == "📷 Jonli Skaner (Mini App)"
    assert webapp_btns[0].web_app.url == "https://titul.example.com/scanner?exam_id=42"
    assert any(b.text == "👥 O'quvchilar ro'yxati" for b in buttons_with)

    kb_without = exam_dashboard_keyboard(42, webapp_url="")
    buttons_without = [btn for row in kb_without.inline_keyboard for btn in row]
    assert all(b.web_app is None for b in buttons_without)


def test_post_api_scan_applies_roster_matcher(client):
    import time
    import hmac
    import hashlib
    import json
    import urllib.parse

    sections = [{"type": "mcq_4", "start": 1, "end": 5}]
    telegram_id = 555666780
    exam_id = _make_synthetic_exam(
        sections,
        telegram_id=telegram_id,
        roster=["Mock O‘quvchi", "Valiyev Bobur"],
    )
    filled = {str(q): "A" for q in range(1, 6)}
    distorted, _ = _build_distorted_sheet(sections, filled, exam_id)
    ok, buf = cv2.imencode(".jpg", distorted)
    assert ok

    # Build valid initData for the exam's teacher
    bot_token = settings.TELEGRAM_BOT_TOKEN or "123456:test"
    user_json = json.dumps({"id": telegram_id, "first_name": "API", "username": "api_teacher"})
    fields = {
        "auth_date": str(int(time.time())),
        "query_id": "AAEAAAE",
        "user": user_json,
    }
    data_check_string = "\n".join(f"{k}={fields[k]}" for k in sorted(fields))
    secret_key = hmac.new(b"WebAppData", bot_token.encode(), hashlib.sha256).digest()
    h = hmac.new(secret_key, data_check_string.encode(), hashlib.sha256).hexdigest()
    fields["hash"] = h
    init_data = urllib.parse.urlencode(fields)

    resp = client.post(
        "/api/scan",
        files={"file": ("sheet.jpg", buf.tobytes(), "image/jpeg")},
        data={"exam_id": str(exam_id), "telegram_init_data": init_data},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["student_name"] == "Mock O‘quvchi"
    assert data["score"] == 5.0


def test_post_api_scan_non_aruco_fallback(client):
    sections = [{"type": "mcq_4", "start": 1, "end": 5}]
    exam_id = _make_synthetic_exam(sections, telegram_id=555666781)

    bmb_img = np.full((1200, 900, 3), 245, dtype=np.uint8)
    cv2.rectangle(bmb_img, (60, 60), (840, 1140), (0, 0, 0), 2)
    cv2.putText(bmb_img, "BMB SHEET", (250, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    ok, buf = cv2.imencode(".jpg", bmb_img)
    assert ok

    resp = client.post(
        "/api/scan",
        files={"file": ("bmb.jpg", buf.tobytes(), "image/jpeg")},
        data={"exam_id": str(exam_id), "telegram_init_data": ""},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["score"] == 5.0
    assert data["total"] == 5.0
    assert data["renamed_filename"] == "5_5 - Mock_O'quvchi.jpg"
