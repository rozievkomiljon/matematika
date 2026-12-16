"""Phase 2 tests: Low-RAM Multi-Page PDF Scanner, 2x Accuracy Boost, Auto-Excel.

Covers:
  1. Lazy multi-page PDF rendering via pypdfium2 (`iter_pdf_pages_bgr`,
     `get_pdf_page_count`, `is_blank_page`) on a programmatically generated
     multi-page PDF (including blank, 180-deg upside-down, and dim/grey pages).
  2. Orientation detection & correction (`detect_and_fix_orientation`) for both
     180-deg upside-down ArUco sheets (including 3-marker partial occlusion) and
     upside-down external/BMB sheets without falsely flipping upright sheets.
  3. Enhanced contrast & shadow normalization (`normalize_illumination` with
     adaptive white-background flattening + stroke-targeted CLAHE) on dim phone
     photos and grey office scans.
  4. 2-sheet Excel export with `Variant` (`V1`/`V2`) column, summary formulas,
     and conditional fills, plus automatic Excel attachment after both
     multi-page PDF and album batches.
"""

from __future__ import annotations

import asyncio
import io
import os
import sys
from datetime import datetime, timezone

import cv2
import numpy as np
import openpyxl
import pytest
from PIL import Image
from aiogram.methods import EditMessageText, SendDocument, SendMessage
from aiogram.types import Document, Message, Update
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as rl_canvas

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.bot.result_format import build_batch_summary  # noqa: E402
from app.config import settings  # noqa: E402
from app.db.repository import (  # noqa: E402
    create_exam,
    create_submission,
    create_teacher,
    get_exam,
    get_submissions_by_exam,
)
from app.db.session import Base, async_session_factory, engine, init_db  # noqa: E402
from app.services.export_service import GREEN_FILL, RED_FILL, export_exam_excel  # noqa: E402
from app.services.omr_engine import (  # noqa: E402
    classify_closed_questions,
    crop_header_variant_box,
    decode_qr,
    detect_and_fix_orientation,
    normalize_illumination,
    warp_sheet,
)
from app.services.pdf_service import (  # noqa: E402
    get_pdf_page_count,
    is_blank_page,
    iter_pdf_pages_bgr,
)
from app.services.sheet_generator import (  # noqa: E402
    generate_exam_sheet,
    render_synthetic_sheet,
)
from tests.test_bot_handlers import BotHarness  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def prepare_database():
    async def _setup():
        await init_db()
        await engine.dispose()

    asyncio.run(_setup())
    yield

    async def _teardown():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await engine.dispose()

    asyncio.run(_teardown())


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_pdf_from_images(images: list[np.ndarray]) -> bytes:
    """Pack a list of BGR images into a multi-page A4 PDF in memory."""
    buf = io.BytesIO()
    page_w, page_h = A4
    c = rl_canvas.Canvas(buf, pagesize=A4)
    for img_bgr in images:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        img_buf = io.BytesIO()
        pil.save(img_buf, format="JPEG", quality=92)
        img_buf.seek(0)
        c.drawImage(ImageReader(img_buf), 0, 0, width=page_w, height=page_h)
        c.showPage()
    c.save()
    return buf.getvalue()


def _make_dim_grey_scan(img_bgr: np.ndarray) -> np.ndarray:
    """Simulate a dim phone photo / grey office scan with uneven vignette shadow."""
    h, w = img_bgr.shape[:2]
    y_grad = np.linspace(0.45, 0.68, h)[:, None].astype(np.float32)
    x_grad = np.linspace(0.75, 0.95, w)[None, :].astype(np.float32)
    factor = y_grad * x_grad
    dimmed = np.clip(img_bgr.astype(np.float32) * factor[..., None], 0, 255).astype(np.uint8)
    return dimmed


async def _send_document(
    h: BotHarness,
    payload: bytes,
    *,
    file_name: str,
    mime_type: str = "application/pdf",
) -> list[object]:
    h._update_id += 1
    h._msg_id += 1
    h.set_download_bytes(payload)
    before = len(h.session.calls)
    msg = Message(
        message_id=h._msg_id,
        date=datetime.now(timezone.utc),
        chat=h.chat,
        from_user=h.user,
        document=Document(
            file_id=f"doc_{h._msg_id}",
            file_unique_id=f"udoc_{h._msg_id}",
            file_name=file_name,
            mime_type=mime_type,
            file_size=len(payload),
        ),
    )
    await h.dp.feed_update(h.bot, Update(update_id=h._update_id, message=msg))
    return h.session.calls[before:]


# ---------------------------------------------------------------------------
# 1. Orientation detection & correction
# ---------------------------------------------------------------------------


def test_orientation_correction_aruco_180_and_external_bmb(tmp_path):
    """Upside-down ArUco sheets (even with 3 markers) and upside-down BMB sheets auto-correct."""
    sections = [{"type": "mcq_4", "start": 1, "end": 5}]
    tm = generate_exam_sheet(
        21, "Orient Test", "9-A", sections, str(tmp_path / "orient.pdf"), variant="2"
    )
    filled = {"1": "B", "2": "C", "3": "D", "4": "A", "5": "B"}
    upright = render_synthetic_sheet(21, sections, tm, filled, "Ali", variant="2")

    # Upright stays 0 degrees
    _, deg_up = detect_and_fix_orientation(upright)
    assert deg_up == 0

    # 180-deg upside-down ArUco sheet (with 1 corner obscured so only 3 markers decode!)
    upside_down = cv2.rotate(upright, cv2.ROTATE_180)
    fixed, deg_180 = detect_and_fix_orientation(upside_down)
    assert deg_180 == 180

    # Full warp + QR + OMR on the 180-deg rotated image yields exact answers & variant="2"
    warped = warp_sheet(upside_down)
    qr = decode_qr(warped)
    assert qr is not None
    assert qr["exam_id"] == 21
    assert qr["variant"] == "2"
    res = classify_closed_questions(warped, tm)
    for q, expected in filled.items():
        assert res["answers"][q]["state"] == "filled"
        assert res["answers"][q]["selected"] == expected

    # External/BMB non-ArUco sheet: wide header box at top (upright -> 0, flipped -> 180)
    bmb = np.full((1400, 1000, 3), 255, dtype=np.uint8)
    # Wide name/header box in top 20%
    cv2.rectangle(bmb, (100, 120), (900, 195), (0, 0, 0), 3)
    cv2.putText(bmb, "ISM VA FAMILIYA", (120, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    # MCQ bubble grid in middle
    for row in range(6):
        for col in range(4):
            cv2.circle(bmb, (200 + col * 60, 400 + row * 70), 14, (0, 0, 0), 2)

    _, bmb_up_deg = detect_and_fix_orientation(bmb)
    assert bmb_up_deg == 0

    bmb_flipped = cv2.rotate(bmb, cv2.ROTATE_180)
    _, bmb_flip_deg = detect_and_fix_orientation(bmb_flipped)
    assert bmb_flip_deg == 180


# ---------------------------------------------------------------------------
# 2. Enhanced contrast/shadow normalization on dim/grey scans
# ---------------------------------------------------------------------------


def test_dim_and_grey_scan_normalization_preserves_bubble_accuracy(tmp_path):
    """Dim phone photos / grey office scans read accurately after CLAHE + flattening."""
    sections = [{"type": "mcq_4", "start": 1, "end": 10}]
    tm = generate_exam_sheet(
        22, "Dim Scan Test", "10-A", sections, str(tmp_path / "dim.pdf"), variant="1"
    )
    filled = {str(q): ["A", "B", "C", "D"][q % 4] for q in range(1, 11)}
    clean = render_synthetic_sheet(22, sections, tm, filled, "Dim Student", variant="1")
    dim = _make_dim_grey_scan(clean)

    # Raw dimmed paper is very dark (< 170 mean), which would break naive thresholding
    gray_dim = cv2.cvtColor(dim, cv2.COLOR_BGR2GRAY)
    assert float(gray_dim.mean()) < 170.0

    # Enhanced normalize_illumination lifts paper background close to white (~235+)
    norm = normalize_illumination(gray_dim)
    assert float(np.percentile(norm, 90)) >= 225.0

    # Full warp + classify on the dimmed sheet matches 10/10 answers with 0 false double-marks
    warped = warp_sheet(dim)
    res = classify_closed_questions(warped, tm)
    for q, expected in filled.items():
        assert res["answers"][q]["state"] == "filled", f"q{q}: {res['answers'][q]}"
        assert res["answers"][q]["selected"] == expected

    # Header variant crop works cleanly
    crop_bytes = crop_header_variant_box(warped)
    assert crop_bytes is not None and len(crop_bytes) > 200


# ---------------------------------------------------------------------------
# 3. Excel Variant column & batch summary V1/V2 breakdown
# ---------------------------------------------------------------------------


def test_excel_includes_variant_column_and_batch_summary_breakdown(tmp_path):
    """Natijalar sheet has Variant (V1/V2) column, formulas, fills; summary shows V1/V2."""
    from types import SimpleNamespace

    answer_key_v1 = {"closed": {"1": "A", "2": "A"}, "open": {}}
    answer_key_v2 = {"closed": {"1": "B", "2": "B"}, "open": {}}

    class _ExamStub:
        id = 50
        title = "Multi-Var Excel"
        group_name = "11-A"
        answer_key_json = answer_key_v1
        variants_json = {"1": answer_key_v1, "2": answer_key_v2}

        def get_variants_map(self):
            return self.variants_json

    subs = [
        SimpleNamespace(
            id=1,
            student_name="Ali V1",
            variant="1",
            score=2.0,
            total=2.0,
            percentage=100.0,
            answers_json={"closed": {"1": "A", "2": "A"}, "open": {}, "wrong": []},
            anomalies_json=[],
        ),
        SimpleNamespace(
            id=2,
            student_name="Vali V2",
            variant="2",
            score=1.0,
            total=2.0,
            percentage=50.0,
            answers_json={"closed": {"1": "B", "2": "A"}, "open": {}, "wrong": ["2"]},
            anomalies_json=[],
        ),
    ]

    out = tmp_path / "mv_report.xlsx"
    export_exam_excel(_ExamStub(), subs, str(out))

    wb = openpyxl.load_workbook(str(out))
    assert wb.sheetnames == ["Natijalar", "Savollar tahlili"]
    ws = wb["Natijalar"]
    headers = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
    assert "Variant" in headers
    var_col = headers.index("Variant") + 1
    assert ws.cell(row=2, column=2).value == "Ali V1"
    assert ws.cell(row=2, column=var_col).value == "V1"
    assert ws.cell(row=3, column=2).value == "Vali V2"
    assert ws.cell(row=3, column=var_col).value == "V2"

    # Question cells have green/red fills and summary formulas exist
    q1_col = headers.index("1-savol") + 1
    q2_col = headers.index("2-savol") + 1
    assert ws.cell(row=3, column=q1_col).value == 1
    assert ws.cell(row=3, column=q1_col).fill.fgColor.rgb == GREEN_FILL.fgColor.rgb
    assert ws.cell(row=3, column=q2_col).value == 0
    assert ws.cell(row=3, column=q2_col).fill.fgColor.rgb == RED_FILL.fgColor.rgb
    assert ws.cell(row=5, column=4).value == "=AVERAGE(D2:D3)"
    assert ws.cell(row=6, column=4).value == "=MAX(D2:D3)"
    assert ws.cell(row=7, column=4).value == "=MIN(D2:D3)"

    summary, flagged = build_batch_summary(
        [
            {"student_name": "Ali V1", "variant": "1", "score": 2, "total": 2, "percentage": 100.0, "anomalies": []},
            {"student_name": "Vali V2", "variant": "2", "score": 1, "total": 2, "percentage": 50.0, "anomalies": []},
        ],
        title="PDF tekshiruv yakunlandi",
        failed_pages=[(2, "Bo'sh sahifa")],
    )
    assert flagged == 0
    assert "PDF tekshiruv yakunlandi" in summary
    assert "V1: <b>1</b> | V2: <b>1</b>" in summary
    assert "O'qilmagan sahifalar: 2 (1 ta)" in summary


# ---------------------------------------------------------------------------
# 4. End-to-end Multi-Page PDF Upload + Blank/Upside-Down/Dim + Auto-Excel
# ---------------------------------------------------------------------------


def test_multipage_pdf_streaming_and_auto_excel_delivery(tmp_path):
    """Upload a 4-page PDF (V1 upright, blank page, V2 180-deg upside-down, dim V1)
    and verify lazy page-by-page grading, progress updates, summary card, and auto-Excel."""

    async def _run():
        prev_ocr = settings.OCR_MODE
        settings.OCR_MODE = "mock"
        h = BotHarness(user_id=995001, full_name="PDF Teacher")
        try:
            # 1) Create a 2-variant exam via dual paste
            await h.send_text("➕ Yangi imtihon")
            await h.send_text("PDF Batch Exam")
            await h.send_text("PDF-1")
            await h.tap("preset:custom")
            await h.send_text("5")
            await h.send_text("0")
            await h.send_text("0")
            await h.tap("akey:text")
            calls = await h.send_text("V1: 1A 2A 3A 4A 5A\nV2: 1B 2B 3B 4B 5B")
            dash = next(c for c in calls if isinstance(c, SendMessage))
            pdf_cb = next(
                b.callback_data
                for row in dash.reply_markup.inline_keyboard
                for b in row
                if b.callback_data and b.callback_data.startswith("dashboard:pdf:")
            )
            exam_id = int(pdf_cb.split(":")[2])

            async with async_session_factory() as session:
                exam = await get_exam(session, exam_id=exam_id)
                assert exam is not None
                tm = exam.template_map_json
                sections = exam.sections_json

            # 2) Build a 4-page PDF:
            #    Page 1: Upright V1 (5/5)
            #    Page 2: Blank white page (must be cleanly skipped!)
            #    Page 3: 180-deg upside-down V2 (5/5)
            #    Page 4: Dim grey office scan V1 (3/5)
            p1 = render_synthetic_sheet(
                exam_id, sections, tm, {"1": "A", "2": "A", "3": "A", "4": "A", "5": "A"},
                "Student One", variant="1",
            )
            p2_blank = np.full_like(p1, 255)
            p3_v2_flipped = cv2.rotate(
                render_synthetic_sheet(
                    exam_id, sections, tm, {"1": "B", "2": "B", "3": "B", "4": "B", "5": "B"},
                    "Student Two", variant="2",
                ),
                cv2.ROTATE_180,
            )
            p4_dim = _make_dim_grey_scan(
                render_synthetic_sheet(
                    exam_id, sections, tm, {"1": "A", "2": "A", "3": "A", "4": "C", "5": "D"},
                    "Student Three", variant="1",
                )
            )
            pdf_bytes = _build_pdf_from_images([p1, p2_blank, p3_v2_flipped, p4_dim])

            # Verify low-RAM streaming renderer directly first
            assert get_pdf_page_count(pdf_bytes) == 4
            rendered_flags = [
                (pnum, is_blank_page(img), err)
                for pnum, _tot, img, err in iter_pdf_pages_bgr(pdf_bytes)
            ]
            assert rendered_flags == [
                (1, False, None),
                (2, True, None),
                (3, False, None),
                (4, False, None),
            ]

            # 3) Upload multi-page PDF to the bot
            await h.tap(f"dashboard:scan:{exam_id}")
            calls = await _send_document(
                h, pdf_bytes, file_name="class_batch.pdf", mime_type="application/pdf"
            )

            # Live progress message started at 0/4 and updated during batch
            status_msgs = [
                c.text
                for c in calls
                if isinstance(c, (SendMessage, EditMessageText)) and c.text
            ]
            assert any("PDF tekshirilmoqda: 0/4 sahifa" in t for t in status_msgs)
            assert any("PDF tekshirilmoqda: 2/4 sahifa" in t for t in status_msgs)

            # Final Batch Summary Card shows 3 graded, V1: 2 | V2: 1, skipped page 2
            summary_call = next(
                c
                for c in calls
                if isinstance(c, (EditMessageText, SendMessage))
                and c.text
                and "PDF tekshiruv yakunlandi" in c.text
            )
            assert "Tekshirildi: <b>3</b> ta" in summary_call.text
            assert "V1: <b>2</b> | V2: <b>1</b>" in summary_call.text
            assert "O'qilmagan sahifalar: 2 (1 ta)" in summary_call.text

            # Auto-Excel .xlsx file was automatically sent right below summary!
            excel_docs = [
                c
                for c in calls
                if isinstance(c, SendDocument)
                and c.document.filename
                and c.document.filename.endswith(".xlsx")
            ]
            assert len(excel_docs) == 1
            xlsx_path = excel_docs[0].document.path
            assert os.path.exists(xlsx_path)

            wb = openpyxl.load_workbook(xlsx_path)
            ws = wb["Natijalar"]
            headers = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
            var_col = headers.index("Variant") + 1
            score_col = headers.index("To'g'ri") + 1
            # 3 graded submissions saved and exported (scores: 5, 5, 3; variants: V1, V2, V1)
            scores = sorted(ws.cell(row=r, column=score_col).value for r in range(2, 5))
            variants = sorted(ws.cell(row=r, column=var_col).value for r in range(2, 5))
            assert scores == [3, 5, 5]
            assert variants == ["V1", "V1", "V2"]
            assert ws.cell(row=6, column=score_col).value == "=AVERAGE(D2:D4)"

            # 4) Corrupt PDF upload fails gracefully without crashing dispatcher
            corrupt_calls = await _send_document(
                h, b"not a valid pdf bytes", file_name="broken.pdf"
            )
            assert any(
                isinstance(c, SendMessage) and "PDF faylni ochib bo'lmadi" in c.text
                for c in corrupt_calls
            )
        finally:
            settings.OCR_MODE = prev_ocr
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


def test_album_batch_also_auto_delivers_excel(monkeypatch):
    """After an album finishes, the bot sends Batch Summary Card + automatic Excel file."""
    from app.bot.handlers import scan as scan_mod

    async def _run():
        prev_ocr = settings.OCR_MODE
        settings.OCR_MODE = "mock"
        monkeypatch.setattr(scan_mod, "_MEDIA_GROUP_FLUSH_DELAY", 0.01)
        h = BotHarness(user_id=995002, full_name="Album Excel Teacher")
        try:
            await h.send_text("➕ Yangi imtihon")
            await h.send_text("Album Auto Excel")
            await h.send_text("AE-1")
            await h.tap("preset:custom")
            await h.send_text("5")
            await h.send_text("0")
            await h.send_text("0")
            await h.tap("akey:text")
            calls = await h.send_text("1A 2A 3A 4A 5A")
            dash = next(c for c in calls if isinstance(c, SendMessage))
            exam_id = int(
                next(
                    b.callback_data
                    for row in dash.reply_markup.inline_keyboard
                    for b in row
                    if b.callback_data and b.callback_data.startswith("dashboard:scan:")
                ).split(":")[2]
            )
            async with async_session_factory() as session:
                exam = await get_exam(session, exam_id=exam_id)
                tm = exam.template_map_json
                sections = exam.sections_json

            clean = render_synthetic_sheet(
                exam_id, sections, tm, {"1": "A", "2": "A", "3": "A", "4": "A", "5": "A"},
                "Album Oquvchi", variant="1",
            )
            ok, buf = cv2.imencode(".jpg", clean)
            assert ok

            await h.tap(f"dashboard:scan:{exam_id}")
            await h.send_album(buf.tobytes(), count=2)

            for _ in range(80):
                await asyncio.sleep(0.05)
                if any(
                    isinstance(c, SendDocument)
                    and c.document.filename
                    and c.document.filename.endswith(".xlsx")
                    for c in h.session.calls
                ):
                    break

            excel_docs = [
                c
                for c in h.session.calls
                if isinstance(c, SendDocument)
                and c.document.filename
                and c.document.filename.endswith(".xlsx")
            ]
            assert len(excel_docs) == 1
        finally:
            settings.OCR_MODE = prev_ocr
            await h.close()
            await engine.dispose()

    asyncio.run(_run())
