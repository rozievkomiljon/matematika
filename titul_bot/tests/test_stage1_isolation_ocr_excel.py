"""Stage 1 verification: teacher isolation, desk-photo header OCR fix, and 10-sheet V1 Excel."""

from __future__ import annotations

import hashlib
import hmac
import json
import urllib.parse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import cv2
import numpy as np
import openpyxl
import pytest
import pytest_asyncio
from aiogram.fsm.context import FSMContext
from aiogram.fsm.storage.base import StorageKey
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import Chat, User
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.api import main as api_main
from app.api.main import app as fastapi_app
from app.bot.handlers import exam as exam_handlers
from app.bot.handlers import export as export_handlers
from app.bot.handlers import scan as scan_handlers
from app.config import settings
from app.db import session as db_session_mod
from app.db.repository import (
    create_exam,
    create_group,
    create_submission,
    create_teacher,
    get_exam,
    get_group,
    get_submission_for_teacher,
    grant_allowed_user,
    list_groups,
)
from app.db.session import Base
from app.services.export_service import export_exam_excel
from app.services.math_grader import grade_submission
from app.services.ocr_service import OpenAICompatibleVisionOCR
from app.services.omr_engine import (
    classify_closed_questions,
    crop_external_bmb_regions,
    crop_external_header_variant,
    decode_qr,
    warp_document_fallback,
    warp_sheet,
)
from app.services.pdf_service import render_pdf_page_bgr
from app.services.rasch_service import compute_rasch_1pl
from app.services.sheet_generator import generate_exam_sheet, render_synthetic_sheet

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture
async def isolated_db(tmp_path, monkeypatch):
    db_path = tmp_path / "stage1_test.db"
    test_engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    test_factory = async_sessionmaker(test_engine, expire_on_commit=False)

    monkeypatch.setattr(db_session_mod, "engine", test_engine)
    monkeypatch.setattr(db_session_mod, "async_session_factory", test_factory)
    monkeypatch.setattr(exam_handlers, "async_session_factory", test_factory)
    monkeypatch.setattr(export_handlers, "async_session_factory", test_factory)
    monkeypatch.setattr(scan_handlers, "async_session_factory", test_factory)
    monkeypatch.setattr(api_main, "async_session_factory", test_factory)

    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        yield test_factory
    finally:
        await test_engine.dispose()


def _make_fsm(user_id: int) -> FSMContext:
    storage = MemoryStorage()
    return FSMContext(
        storage=storage,
        key=StorageKey(bot_id=1, chat_id=user_id, user_id=user_id),
    )


def _fake_callback(user_id: int, full_name: str, data: str) -> SimpleNamespace:
    msg = SimpleNamespace(
        chat=Chat(id=user_id, type="private"),
        message_id=101,
        answer=AsyncMock(),
        answer_document=AsyncMock(),
        answer_photo=AsyncMock(),
        edit_text=AsyncMock(),
        edit_reply_markup=AsyncMock(),
    )
    cb = SimpleNamespace(
        id="cb_1",
        from_user=User(id=user_id, is_bot=False, first_name=full_name),
        data=data,
        message=msg,
        bot=SimpleNamespace(),
        answer=AsyncMock(),
    )
    return cb


def _build_webapp_init_data(user_id: int, bot_token: str, username: str = "ustoz") -> str:
    import time
    user_json = json.dumps({"id": user_id, "first_name": "Ustoz", "username": username})
    fields = {
        "auth_date": str(int(time.time())),
        "query_id": "AAEAAAE",
        "user": user_json,
    }
    data_check_string = "\n".join(f"{k}={fields[k]}" for k in sorted(fields))
    secret_key = hmac.new(b"WebAppData", bot_token.encode(), hashlib.sha256).digest()
    h = hmac.new(secret_key, data_check_string.encode(), hashlib.sha256).hexdigest()
    fields["hash"] = h
    return urllib.parse.urlencode(fields)


# ---------------------------------------------------------------------------
# 1. Strict per-teacher isolation across groups, exams, exports & API
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_teacher_isolation_groups_exams_exports_and_submissions(isolated_db, tmp_path):
    async with isolated_db() as session:
        t1 = await create_teacher(session, telegram_id=710001, full_name="Ustoz A")
        t2 = await create_teacher(session, telegram_id=710002, full_name="Ustoz B")
        g1 = await create_group(
            session, teacher_id=t1.id, name="A-Guruh", roster=["Aliyev Vali"]
        )
        g2 = await create_group(
            session, teacher_id=t2.id, name="B-Guruh", roster=["Karimov Sardor"]
        )
        e1 = await create_exam(
            session,
            teacher_id=t1.id,
            title="Ustoz A Imtihoni",
            group_id=g1.id,
            group_name=g1.name,
            sections_json=[{"type": "mcq_4", "start": 1, "end": 5}],
            answer_key_json={"closed": {"1": "A", "2": "B", "3": "C", "4": "D", "5": "A"}, "open": {}},
        )
        s1 = await create_submission(
            session,
            exam_id=e1.id,
            student_name="Aliyev Vali",
            raw_ocr_name="Aliyev Vali",
            score=4.0,
            total=5.0,
            answers_json={"closed": {"1": "A"}, "open": {}, "wrong": ["2"]},
        )
        await session.commit()

        # Repository-level isolation
        assert await get_group(session, group_id=g1.id, teacher_id=t1.id) is not None
        assert await get_group(session, group_id=g1.id, teacher_id=t2.id) is None
        assert await get_exam(session, exam_id=e1.id, teacher_id=t1.id) is not None
        assert await get_exam(session, exam_id=e1.id, teacher_id=t2.id) is None
        assert await get_submission_for_teacher(session, submission_id=s1.id, teacher_id=t1.id) is not None
        assert await get_submission_for_teacher(session, submission_id=s1.id, teacher_id=t2.id) is None

        t2_groups = await list_groups(session, teacher_id=t2.id)
        assert [g.id for g in t2_groups] == [g2.id]

    # Handler-level isolation: Teacher B cannot open, delete, export, or edit Teacher A's resources
    cb_group = _fake_callback(710002, "Ustoz B", f"group:delete:{g1.id}")
    await exam_handlers.cb_group_delete(cb_group)
    cb_group.answer.assert_awaited_with("❌ Guruh topilmadi.")

    cb_dash = _fake_callback(710002, "Ustoz B", f"dashboard:open:{e1.id}")
    await exam_handlers.cb_dashboard_open(cb_dash, _make_fsm(710002))
    cb_dash.answer.assert_awaited_with("Imtihon topilmadi.")

    cb_xlsx = _fake_callback(710002, "Ustoz B", f"export:xlsx:{e1.id}")
    await export_handlers.cb_export_xlsx(cb_xlsx)
    cb_xlsx.answer.assert_awaited_with("❌ Imtihon topilmadi.")
    cb_xlsx.message.answer_document.assert_not_awaited()

    cb_del_sub = _fake_callback(710002, "Ustoz B", f"sub:delok:{s1.id}")
    await scan_handlers.cb_sub_delete_confirm(cb_del_sub)
    cb_del_sub.answer.assert_awaited_with("❌ Ish topilmadi.")

    # Confirm Teacher A's group, exam, and submission still exist untouched
    async with isolated_db() as session:
        assert await get_group(session, group_id=g1.id, teacher_id=t1.id) is not None
        assert await get_exam(session, exam_id=e1.id, teacher_id=t1.id) is not None
        assert await get_submission_for_teacher(session, submission_id=s1.id, teacher_id=t1.id) is not None


@pytest.mark.asyncio
async def test_api_webapp_initdata_hmac_and_teacher_isolation(isolated_db, monkeypatch):
    async with isolated_db() as session:
        t1 = await create_teacher(session, telegram_id=720001, full_name="API Ustoz 1")
        _t2 = await create_teacher(session, telegram_id=720002, full_name="API Ustoz 2")
        await grant_allowed_user(session, telegram_user_id=720001, role="teacher")
        await grant_allowed_user(session, telegram_user_id=720002, role="teacher")
        e1 = await create_exam(
            session,
            teacher_id=t1.id,
            title="API Isolated Exam",
            sections_json=[{"type": "mcq_4", "start": 1, "end": 5}],
            answer_key_json={"closed": {"1": "A"}, "open": {}},
        )
        await session.commit()

    monkeypatch.setattr(settings, "DEV_MODE", False)
    monkeypatch.setattr(settings, "TELEGRAM_BOT_TOKEN", "123456:TEST_BOT_TOKEN")
    monkeypatch.setattr(settings, "ADMIN_IDS", "5582178765")

    dummy_img = np.full((200, 200, 3), 255, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", dummy_img)
    assert ok

    client = TestClient(fastapi_app)

    # Unauthorized stranger rejected (403)
    stranger_init = _build_webapp_init_data(999999, settings.TELEGRAM_BOT_TOKEN)
    r_stranger = client.post(
        "/api/scan",
        files={"file": ("sheet.jpg", buf.tobytes(), "image/jpeg")},
        data={"exam_id": str(e1.id), "telegram_init_data": stranger_init},
    )
    assert r_stranger.status_code == 403

    # Teacher 2 cannot scan into Teacher 1's exam (403)
    t2_init = _build_webapp_init_data(720002, settings.TELEGRAM_BOT_TOKEN)
    r_other = client.post(
        "/api/scan",
        files={"file": ("sheet.jpg", buf.tobytes(), "image/jpeg")},
        data={"exam_id": str(e1.id), "telegram_init_data": t2_init},
    )
    assert r_other.status_code == 403


# ---------------------------------------------------------------------------
# 2. Desk-background paper crop & Header OCR (Qodirova Malika bugfix)
# ---------------------------------------------------------------------------


def test_desk_background_portrait_paper_crop_and_header_zone():
    """Desk photo of portrait A4 sheet must crop desk out and keep ISM VA FAMILIYA inside header crop."""
    # Wooden brown desk (1600x1200) with portrait white A4 paper + ~12% top desk margin
    canvas = np.full((1600, 1200, 3), (65, 110, 155), dtype=np.uint8)
    paper = np.array([[110, 190], [1060, 200], [1080, 1520], [95, 1510]], dtype=np.int32)
    cv2.fillPoly(canvas, [paper], (242, 242, 242))

    # Draw BMB-style coat of arms & title at top 0..20% of paper, then ISM VA FAMILIYA at ~25% of paper
    cv2.putText(canvas, "MILLIY SERTIFIKAT", (260, 310), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)
    cv2.putText(canvas, "ISM VA FAMILIYA: Qodirova Malika", (160, 520), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (120, 30, 30), 2)
    cv2.putText(canvas, "Variant: 1", (500, 590), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    # Dark ink marker at the name location (y=520 on original -> y=330 on paper)
    cv2.rectangle(canvas, (160, 500), (740, 540), (0, 0, 180), -1)

    warped = warp_document_fallback(canvas)
    # Desk margin must be cropped out (significantly smaller than 1600x1200)
    assert warped.shape[0] < 1450 and warped.shape[1] < 1100

    # Header crop (0..36%) and external variant crop must contain the red/blue ink bar (not clipped!)
    regions = crop_external_bmb_regions(warped)
    header_img = cv2.imdecode(np.frombuffer(regions["header"], np.uint8), cv2.IMREAD_COLOR)
    assert header_img is not None
    # Verify the dark name bar (low green/blue channel) is present in the header crop
    assert int(header_img[:, :, 1].min()) < 40

    hdr_var_bytes = crop_external_header_variant(warped, top_ratio=0.36)
    assert hdr_var_bytes is not None
    hdr_var_img = cv2.imdecode(np.frombuffer(hdr_var_bytes, np.uint8), cv2.IMREAD_COLOR)
    assert hdr_var_img is not None and int(hdr_var_img[:, :, 1].min()) < 40


@pytest.mark.asyncio
async def test_external_bmb_header_retry_recovers_name_when_first_pass_empty(monkeypatch):
    """If primary 0..36% header pass returns empty name, wider 0..46% retry recovers it."""
    provider = OpenAICompatibleVisionOCR(
        api_base_url="https://test.vision/v1",
        api_key="k",
        model="m",
        fallback_base_url="",
        fallback_api_key="",
        fallback_model="",
    )
    header_calls = 0

    async def _fake_single(image_b64, prompt, fallback, *, mime_type="image/png", max_tokens=512):
        nonlocal header_calls
        if "top header" in prompt.lower():
            header_calls += 1
            if header_calls == 1:
                return {"student_name": "", "name_confidence": 0.0, "variant": None, "variant_confidence": 0.0}
            return {"student_name": "Qodirova Malika", "name_confidence": 0.92, "variant": "1", "variant_confidence": 0.9}
        return {"open_answers": {}}

    async def _fake_multi(images_b64, prompt, fallback, *, max_tokens=2048):
        return {"1": "A", "2": "B"}

    monkeypatch.setattr(provider, "_vision_json", _fake_single)
    monkeypatch.setattr(provider, "_vision_json_multi", _fake_multi)

    img = np.full((1200, 900, 3), 250, dtype=np.uint8)
    res = await provider.extract_external_bmb_split(
        img,
        [{"type": "mcq_4", "start": 1, "end": 2}],
        {"closed": {"1": "A", "2": "B"}, "open": {}},
    )
    assert header_calls == 2
    assert res["student_name"] == "Qodirova Malika"
    assert res["variant"] == "1"


def test_real_sample_desk_photos_crop_cleanly():
    """Verify real desk sample photos (if present locally) warp out desk and retain header."""
    base_dir = Path(__file__).resolve().parents[2]
    samples = ["v1 1.jpeg", "v1 2.jpeg", "v2 1.jpeg", "v2 2.jpeg"]
    if not all((base_dir / s).exists() for s in samples):
        pytest.skip("Local sample JPEGs not present in workspace")

    for s in samples:
        raw = cv2.imdecode(np.fromfile(str(base_dir / s), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert raw is not None
        warped = warp_document_fallback(raw)
        if s in ("v1 2.jpeg", "v2 2.jpeg"):
            # Desk photos must be cropped tighter than the original frame
            assert warped.shape[0] < raw.shape[0] and warped.shape[1] < raw.shape[1]
        regions = crop_external_bmb_regions(warped)
        assert set(regions.keys()) == {"header", "mcq_left", "mcq_right", "open"}
        hdr = cv2.imdecode(np.frombuffer(regions["header"], np.uint8), cv2.IMREAD_COLOR)
        # Adaptive header ends just above the measured bubble grid (name + variant
        # retained) instead of the legacy fixed 36% band.
        from app.services.omr_engine import detect_bubble_grid_bbox

        grid = detect_bubble_grid_bbox(warped)
        assert hdr is not None and hdr.shape[0] >= int(warped.shape[0] * 0.12)
        if grid is not None:
            assert hdr.shape[0] <= grid[1]


# ---------------------------------------------------------------------------
# 3. 10-student Variant 1 multi-page PDF & Excel (.xlsx) calculation audit
# ---------------------------------------------------------------------------


def test_variant1_10_students_pdf_and_excel_calculations(tmp_path):
    """End-to-end 10-page Variant 1 Milliy Sertifikat PDF -> OMR -> Rasch -> Excel check."""
    sections = [
        {"type": "mcq_4", "start": 1, "end": 32},
        {"type": "mcq_6", "start": 33, "end": 35},
        {"type": "open_ab", "start": 36, "end": 45},
    ]
    closed_v1 = {
        "1": "A", "2": "B", "3": "C", "4": "D", "5": "A", "6": "C", "7": "B", "8": "D",
        "9": "A", "10": "B", "11": "C", "12": "D", "13": "A", "14": "B", "15": "C", "16": "A",
        "17": "D", "18": "B", "19": "C", "20": "D", "21": "A", "22": "B", "23": "D", "24": "C",
        "25": "A", "26": "B", "27": "C", "28": "D", "29": "B", "30": "A", "31": "C", "32": "D",
        "33": "E", "34": "B", "35": "F",
    }
    open_v1 = {
        "36a": "1/2", "36b": "2√2", "37a": "5", "37b": "-3/2", "38a": "0.75", "38b": "[1; 3)",
        "39a": "12", "39b": "2", "40a": "7", "40b": "4√3", "41a": "15", "41b": "(0; 5]",
        "42a": "24", "42b": "3/4", "43a": "10", "43b": "8", "44a": "1", "44b": "6",
        "45a": "-4", "45b": "9",
    }
    answer_key = {"closed": closed_v1, "open": open_v1}

    ref_pdf = tmp_path / "ref_v1.pdf"
    template_map = generate_exam_sheet(
        exam_id=101,
        title="MS Matematika V1",
        group_name="M-1",
        sections=sections,
        output_pdf_path=str(ref_pdf),
        variant="1",
    )

    students = [
        ("Karimov Alisher", 35, 20),   # 55/55
        ("Qodirova Malika", 33, 18),   # 51/55
        ("Valiyev Bobur", 30, 15),     # 45/55
        ("Rustamova Aziza", 28, 12),   # 40/55
        ("Toshmatov Sardor", 25, 10),  # 35/55
        ("Xolmatova Madina", 22, 8),   # 30/55
        ("Ergashev Jasur", 19, 6),     # 25/55
        ("Nazarova Dilnoza", 16, 4),   # 20/55
        ("Saidov Bekzod", 12, 3),      # 15/55
        ("Olimova Sevara", 8, 2),      # 10/55
    ]

    # Build 10-page Variant 1 PDF (variant1_10_talaba.pdf)
    closed_keys = list(closed_v1.keys())
    open_keys = list(open_v1.keys())
    pil_pages: list[Image.Image] = []
    expected_scores: dict[str, int] = {}

    for name, n_closed_ok, n_open_ok in students:
        filled_closed = {}
        for idx, q in enumerate(closed_keys):
            if idx < n_closed_ok:
                filled_closed[q] = closed_v1[q]
            else:
                # Pick a guaranteed wrong option
                wrong_opt = "B" if closed_v1[q] != "B" else "A"
                filled_closed[q] = wrong_opt
        sheet_bgr = render_synthetic_sheet(
            exam_id=101,
            sections=sections,
            template_map=template_map,
            filled_answers=filled_closed,
            student_name_text=name,
            variant="1",
        )
        pil_pages.append(Image.fromarray(cv2.cvtColor(sheet_bgr, cv2.COLOR_BGR2RGB)))
        expected_scores[name] = n_closed_ok + n_open_ok

    pdf_path = tmp_path / "variant1_10_talaba.pdf"
    pil_pages[0].save(
        str(pdf_path),
        "PDF",
        save_all=True,
        append_images=pil_pages[1:],
        resolution=150.0,
    )

    # Stream pages via pypdfium2 -> warp_sheet -> decode_qr -> classify_closed -> grade_submission
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf_path))
    assert len(doc) == 10

    submissions = []
    try:
        for page_idx, (name, _, n_open_ok) in enumerate(students):
            page_bgr = render_pdf_page_bgr(doc, page_idx, dpi=200)
            warped = warp_sheet(page_bgr)
            qr = decode_qr(warped)
            assert qr and str(qr.get("variant")) == "1"
            closed_res = classify_closed_questions(warped, template_map)

            open_ocr = {
                "open_answers": {
                    q: {
                        "value": open_v1[q] if idx < n_open_ok else "9999",
                        "confidence": 0.95,
                    }
                    for idx, q in enumerate(open_keys)
                }
            }
            graded = grade_submission(closed_res, open_ocr, answer_key)
            assert graded["total"] == 55.0
            assert graded["score"] == float(expected_scores[name])

            submissions.append(
                SimpleNamespace(
                    id=page_idx + 1,
                    student_name=name,
                    variant="1",
                    score=graded["score"],
                    total=graded["total"],
                    percentage=graded["percentage"],
                    answers_json={
                        "closed": {q: v.get("student_answer") for q, v in graded["per_question"].items() if q in closed_v1},
                        "open": {q: v.get("student_answer") for q, v in graded["per_question"].items() if q in open_v1},
                        "wrong": [
                            q for q, v in graded["per_question"].items() if not v.get("correct")
                        ],
                    },
                )
            )
    finally:
        doc.close()

    # Export Excel and verify Rasch + formulas + 2nd sheet
    exam_obj = SimpleNamespace(
        id=101,
        title="MS Matematika V1",
        sections_json=sections,
        answer_key_json=answer_key,
    )
    xlsx_path = tmp_path / "variant1_10_talaba_results.xlsx"
    export_exam_excel(exam_obj, submissions, str(xlsx_path))
    assert xlsx_path.exists()

    rasch = compute_rasch_1pl(submissions, answer_key)
    assert rasch["cohort_size"] == 10
    assert rasch["is_small_cohort"] is True

    wb = openpyxl.load_workbook(str(xlsx_path), data_only=False)
    assert wb.sheetnames == ["Natijalar", "Savollar tahlili"]

    ws = wb["Natijalar"]
    # 1 header + 10 students + 1 blank + 3 summary rows + 1 blank + 1 small-cohort note = 17 rows
    assert ws.max_row == 17
    assert "Kichik guruh rejimi" in str(ws.cell(17, 2).value)
    assert ws.cell(1, 1).value == "O'rin"
    assert ws.cell(1, 9).value == "T-ball"
    assert ws.cell(1, 10).value == "Daraja (A+..C)"

    # Verify ranked order descending by T-ball & raw score accuracy
    prev_t = 999.0
    for row_idx in range(2, 12):
        rank = ws.cell(row_idx, 1).value
        s_name = ws.cell(row_idx, 2).value
        variant_val = ws.cell(row_idx, 3).value
        raw_sc = ws.cell(row_idx, 4).value
        tot_sc = ws.cell(row_idx, 5).value
        t_ball = float(ws.cell(row_idx, 9).value)
        assert rank == row_idx - 1
        assert variant_val == "V1"
        assert raw_sc == expected_scores[s_name]
        assert tot_sc == 55
        assert t_ball <= prev_t
        prev_t = t_ball

    # Summary formulas reference rows 2..11
    assert ws.cell(13, 2).value == "O'rtacha"
    assert ws.cell(13, 4).value == "=AVERAGE(D2:D11)"
    assert ws.cell(13, 9).value == "=AVERAGE(I2:I11)"
    assert ws.cell(14, 4).value == "=MAX(D2:D11)"
    assert ws.cell(15, 4).value == "=MIN(D2:D11)"

    ws2 = wb["Savollar tahlili"]
    # 1 header + 55 items = 56 rows
    assert ws2.max_row == 56
    assert len(ws2._charts) == 1
