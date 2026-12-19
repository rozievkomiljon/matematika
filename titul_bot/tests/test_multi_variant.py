"""Phase 1 Multi-Variant Exam tests.

Covers:
  1. Zero-downtime idempotent schema migration (`ensure_schema_columns`) on
     legacy SQLite databases and PostgreSQL/Neon dialect statements, plus
     backward compatibility for single-key exams and Phase 3 nullable columns.
  2. Variant-aware A4 PDF generation (V1, V2, combined multi-page V1+V2, V1-V4)
     with QR `"variant"` payload and bold `Variant: N` header badge.
  3. Variant auto-detection via QR (generated sheets) and Vision OCR header
     `"variant"` (external/BMB sheets), plus safe fallback + flag when
     undetected on multi-variant exams.
  4. End-to-end Aiogram 3 handlers: V1/V2 creation & editing (text + master-key
     scan), Dashboard variant status & PDF picker, auto-grading against the
     matched variant key, and 1-tap `🔄 Variant (V1 ↔ V2)` regrading.
"""

from __future__ import annotations

import asyncio
import base64
import os
import re
import sys
import zlib

import cv2
import httpx
import numpy as np
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aiogram.methods import EditMessageText, SendDocument, SendMessage  # noqa: E402

from app.bot.result_format import build_result_caption  # noqa: E402
from app.config import settings  # noqa: E402
from app.db.database import ensure_schema_columns  # noqa: E402
from app.db.models import Exam, Student, StudentGroup, Submission, parse_variant_label  # noqa: E402
from app.db.repository import (  # noqa: E402
    create_exam,
    create_group,
    create_submission,
    create_teacher,
    get_exam,
    get_review_queue,
    get_submission,
    get_teacher,
    set_exam_variant_key,
    switch_submission_variant,
)
from app.db.session import Base, async_session_factory, engine, init_db  # noqa: E402
from app.services.ocr_service import (  # noqa: E402
    MockOCRProvider,
    OpenAICompatibleVisionOCR,
    full_sheet_to_grader_inputs,
)
from app.services.omr_engine import (  # noqa: E402
    annotate_and_save,
    decode_qr,
    warp_sheet,
)
from app.services.sheet_generator import (  # noqa: E402
    generate_exam_sheet,
    generate_multi_variant_sheets,
    render_synthetic_sheet,
)
from tests.test_bot_handlers import BotHarness  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def prepare_database():
    """Ensure clean tables before and after this test module."""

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


def _extract_pdf_text_streams(pdf_bytes: bytes) -> str:
    """Decompress FlateDecode / ASCII85Decode streams from a ReportLab PDF."""
    chunks: list[str] = [pdf_bytes.decode("latin1", errors="ignore")]
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\n?endstream", pdf_bytes, re.DOTALL):
        raw = m.group(1).strip()
        try:
            chunks.append(zlib.decompress(raw).decode("latin1", errors="ignore"))
            continue
        except zlib.error:
            pass
        try:
            a85_body = raw[:-2] if raw.endswith(b"~>") else raw
            decoded = base64.a85decode(a85_body, adobe=False)
            chunks.append(zlib.decompress(decoded).decode("latin1", errors="ignore"))
        except Exception:  # noqa: BLE001
            pass
    return "\n".join(chunks)


def _count_pdf_pages(pdf_bytes: bytes) -> int:
    """Count page objects (/Type /Page, excluding /Type /Pages) in a PDF."""
    return len(re.findall(rb"/Type\s*/Page\b(?!s)", pdf_bytes))


# ---------------------------------------------------------------------------
# 1. Schema migration & backward compatibility
# ---------------------------------------------------------------------------


def test_sqlite_legacy_schema_migration_is_zero_downtime_and_idempotent(tmp_path):
    """Legacy titul.db without multi-variant or Phase-3 columns migrates safely."""
    db_file = tmp_path / "legacy_titul.db"
    test_engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}")

    async def _run():
        # Create legacy tables (no variants_json, no variant, no telegram_* columns)
        async with test_engine.begin() as conn:
            await conn.execute(
                text(
                    "CREATE TABLE teachers ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "telegram_id BIGINT UNIQUE NOT NULL, "
                    "full_name VARCHAR(255) NOT NULL, "
                    "created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL)"
                )
            )
            await conn.execute(
                text(
                    "CREATE TABLE student_groups ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "teacher_id INTEGER NOT NULL, "
                    "name VARCHAR(255) NOT NULL, "
                    "roster_json JSON NOT NULL DEFAULT '[]', "
                    "created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL, "
                    "updated_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL)"
                )
            )
            await conn.execute(
                text(
                    "CREATE TABLE students ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "group_id INTEGER, "
                    "full_name VARCHAR(255) NOT NULL, "
                    "created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL)"
                )
            )
            await conn.execute(
                text(
                    "CREATE TABLE exams ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "teacher_id INTEGER NOT NULL, "
                    "title VARCHAR(255) NOT NULL, "
                    "group_name VARCHAR(100), "
                    "closed_count INTEGER NOT NULL DEFAULT 35, "
                    "open_count INTEGER NOT NULL DEFAULT 10, "
                    "answer_key_json JSON NOT NULL DEFAULT '{}', "
                    "sections_json JSON NOT NULL DEFAULT '[]', "
                    "template_map_json JSON, "
                    "created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL)"
                )
            )
            await conn.execute(
                text(
                    "CREATE TABLE submissions ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "exam_id INTEGER NOT NULL, "
                    "student_name VARCHAR(255) NOT NULL, "
                    "raw_ocr_name VARCHAR(255) NOT NULL, "
                    "score FLOAT NOT NULL DEFAULT 0.0, "
                    "total FLOAT NOT NULL DEFAULT 0.0, "
                    "percentage FLOAT NOT NULL DEFAULT 0.0, "
                    "answers_json JSON NOT NULL DEFAULT '{}', "
                    "low_confidence_json JSON NOT NULL DEFAULT '{}', "
                    "anomalies_json JSON NOT NULL DEFAULT '{}', "
                    "raw_image_path VARCHAR(512) NOT NULL DEFAULT '', "
                    "annotated_image_path VARCHAR(512) NOT NULL DEFAULT '', "
                    "renamed_filename VARCHAR(255) NOT NULL DEFAULT '', "
                    "created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL, "
                    "updated_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL)"
                )
            )
            # Insert pre-existing rows that MUST survive migration untouched
            await conn.execute(
                text(
                    "INSERT INTO teachers (telegram_id, full_name) "
                    "VALUES (101010, 'Legacy Teacher')"
                )
            )
            await conn.execute(
                text(
                    "INSERT INTO exams (teacher_id, title, group_name, answer_key_json) "
                    "VALUES (1, 'Legacy Exam', '9-A', '{\"closed\": {\"1\": \"A\"}}')"
                )
            )
            await conn.execute(
                text(
                    "INSERT INTO submissions (exam_id, student_name, raw_ocr_name, score, total, percentage) "
                    "VALUES (1, 'Ali Valiyev', 'Ali Valiyev', 1.0, 1.0, 100.0)"
                )
            )

        # First run adds all missing columns
        async with test_engine.begin() as conn:
            added_first = await ensure_schema_columns(conn)
        assert ("exams", "variants_json") in added_first
        assert ("exams", "telegram_chat_id") in added_first
        assert ("exams", "roster_json") in added_first
        assert ("exams", "group_id") in added_first
        assert ("student_groups", "telegram_chat_id") in added_first
        assert ("students", "telegram_user_id") in added_first
        assert ("submissions", "variant") in added_first

        # Second run is 100% idempotent
        async with test_engine.begin() as conn:
            added_second = await ensure_schema_columns(conn)
        assert added_second == []

        # Verify pre-existing data survived and ORM reads backward-compatible defaults
        SessionLocal = async_sessionmaker(
            test_engine, expire_on_commit=False, class_=AsyncSession
        )
        async with SessionLocal() as session:
            exam = await get_exam(session, exam_id=1)
            assert exam is not None
            assert exam.title == "Legacy Exam"
            assert exam.variants_json is None
            assert exam.telegram_chat_id is None
            # Single-key exam treated as Variant "1"
            assert exam.get_variants_map() == {"1": {"closed": {"1": "A"}}}
            assert exam.get_answer_key("1") == {"closed": {"1": "A"}}
            assert exam.available_variants == ["1"]
            assert exam.has_multiple_variants is False

            sub = await get_submission(session, submission_id=1)
            assert sub is not None
            assert sub.student_name == "Ali Valiyev"
            assert sub.variant == "1"

            # Verify Phase 3 Student model with telegram_user_id persists cleanly
            group = await create_group(session, teacher_id=1, name="9-B")
            group.telegram_chat_id = -1001234567890
            student = Student(
                group_id=group.id,
                full_name="Karimov Alisher",
                telegram_user_id=555444333,
            )
            session.add(student)
            await session.commit()
            assert student.id is not None
            assert student.telegram_user_id == 555444333
            assert group.telegram_chat_id == -1001234567890

        await test_engine.dispose()

    asyncio.run(_run())


def test_postgres_dialect_migration_emits_if_not_exists_statements():
    """PostgreSQL/Neon path checks information_schema and uses ADD COLUMN IF NOT EXISTS."""

    class _FakeDialect:
        name = "postgresql"

    class _FakeResult:
        def __init__(self, rows):
            self._rows = rows

        def first(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return list(self._rows)

    class _FakePGConn:
        dialect = _FakeDialect()

        def __init__(self):
            self.executed: list[str] = []

        async def execute(self, stmt, params=None):
            sql = str(stmt)
            self.executed.append(sql)
            if "information_schema.tables" in sql:
                return _FakeResult([(params["tbl"],)])
            if "information_schema.columns" in sql:
                # Pretend tables exist with only 'id' column so all new columns are added
                return _FakeResult([("id",)])
            return _FakeResult([])

    async def _run():
        conn = _FakePGConn()
        added = await ensure_schema_columns(conn)
        assert ("exams", "variants_json") in added
        assert ("exams", "telegram_chat_id") in added
        assert ("student_groups", "telegram_chat_id") in added
        assert ("students", "telegram_user_id") in added
        assert ("submissions", "variant") in added
        alters = [s for s in conn.executed if s.startswith("ALTER TABLE")]
        assert all("ADD COLUMN IF NOT EXISTS" in s for s in alters)

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Variant-aware PDF & synthetic sheet generation
# ---------------------------------------------------------------------------


def test_variant_pdf_generation_single_and_combined_multipage(tmp_path):
    """Single V1/V2 PDFs and combined V1+V2 (2-page) / V1-V4 PDFs render badges & QR."""
    sections = [{"type": "mcq_4", "start": 1, "end": 10}]

    pdf_v1 = tmp_path / "exam_v1.pdf"
    pdf_v2 = tmp_path / "exam_v2.pdf"
    pdf_both = tmp_path / "exam_v1_v2.pdf"
    pdf_four = tmp_path / "exam_v1_v4.pdf"

    tm1 = generate_exam_sheet(42, "Algebra", "9-A", sections, str(pdf_v1), variant="1")
    tm2 = generate_exam_sheet(42, "Algebra", "9-A", sections, str(pdf_v2), variant="2")
    tm_both = generate_multi_variant_sheets(
        42, "Algebra", "9-A", sections, str(pdf_both), variants=("1", "2")
    )
    generate_multi_variant_sheets(
        42, "Algebra", "9-A", sections, str(pdf_four), variants=("1", "2", "3", "4")
    )

    assert tm1 == tm2 == tm_both

    b1 = pdf_v1.read_bytes()
    b2 = pdf_v2.read_bytes()
    bb = pdf_both.read_bytes()
    b4 = pdf_four.read_bytes()

    assert b1.startswith(b"%PDF") and len(b1) > 10_000
    assert b2.startswith(b"%PDF") and len(b2) > 10_000
    assert bb.startswith(b"%PDF") and len(bb) > 15_000

    assert _count_pdf_pages(b1) == 1
    assert _count_pdf_pages(b2) == 1
    assert _count_pdf_pages(bb) == 2
    assert _count_pdf_pages(b4) == 4

    assert "Variant: 1" in _extract_pdf_text_streams(b1)
    assert "Variant: 2" in _extract_pdf_text_streams(b2)
    both_text = _extract_pdf_text_streams(bb)
    assert "Variant: 1" in both_text
    assert "Variant: 2" in both_text


# ---------------------------------------------------------------------------
# 3. Auto-detection (QR & Vision OCR) + Annotated Banner
# ---------------------------------------------------------------------------


def test_qr_variant_auto_detection_and_banner(tmp_path):
    """QR payload carries 'variant' and survives perspective warp; banner renders cleanly."""
    sections = [{"type": "mcq_4", "start": 1, "end": 5}]
    tm = generate_exam_sheet(
        77, "Variant QR Test", "10-A", sections, str(tmp_path / "v2.pdf"), variant="2"
    )
    img_v2 = render_synthetic_sheet(
        77, sections, tm, {"1": "B", "2": "C"}, "Valiyev Bobur", variant="2"
    )
    warped = warp_sheet(img_v2)
    qr = decode_qr(warped)
    assert qr is not None
    assert qr["exam_id"] == 77
    assert qr["variant"] == "2"

    # Annotate with variant="2" and verify valid JPG written cleanly
    saved_path, renamed = annotate_and_save(
        warped,
        tm,
        {
            "score": 2.0,
            "total": 5.0,
            "percentage": 40.0,
            "answers": {},
            "anomalies": [],
            "variant": "2",
        },
        "Valiyev Bobur",
        str(tmp_path / "ann"),
    )
    assert os.path.exists(saved_path)
    assert renamed == "2_5 - Valiyev_Bobur.jpg"
    annotated = cv2.imread(saved_path)
    assert annotated is not None
    # Dark top banner strip exists with bright white text pixels
    top_strip = annotated[:44, :700]
    assert int((top_strip > 200).sum()) > 100


def test_vision_ocr_extracts_header_variant_field(monkeypatch):
    """OpenAICompatibleVisionOCR extracts header 'variant' for external/BMB sheets."""

    class _FakeResp:
        status_code = 200

        def __init__(self, content: str):
            self._content = content

        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": self._content}}]}

    captured_prompts: list[str] = []

    async def _fake_post(self, url, headers=None, json=None):
        captured_prompts.append(json["messages"][0]["content"][0]["text"])
        return _FakeResp(
            '{"student_name": "Karimov Ali", "name_confidence": 0.95, '
            '"variant": "Variant 2", '
            '"closed_answers": {"1": {"selected": "B", "confidence": 0.92}}, '
            '"open_answers": {}}'
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)
    provider = OpenAICompatibleVisionOCR(
        api_base_url="https://test.local/v1", api_key="k", model="m"
    )
    img = np.full((300, 220, 3), 255, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok

    res = asyncio.run(
        provider.extract_full_sheet(
            buf.tobytes(),
            [{"type": "mcq_4", "start": 1, "end": 1}],
            {"closed": {"1": "B"}, "open": {}},
        )
    )
    assert '"variant"' in captured_prompts[0]
    assert res["variant"] == "2"

    closed_res, open_res = full_sheet_to_grader_inputs(res)
    assert closed_res["answers"]["1"]["selected"] == "B"
    assert open_res["variant"] == "2"

    assert parse_variant_label("V1") == "1"
    assert parse_variant_label("2-variant") == "2"
    assert parse_variant_label(3) == "3"
    assert parse_variant_label(None) is None
    assert parse_variant_label("unknown") is None


def test_result_caption_shows_variant_and_undetected_flag():
    """Result caption renders 📄 Variant: N and flags undetected multi-variant fallback."""
    c1 = build_result_caption(
        "Ali", 5, 5, 100.0, variant="2", variant_undetected=False
    )
    assert "📄 Variant: <b>2</b>" in c1
    assert "Barcha javoblar to'g'ri" in c1
    assert "aniqlanmadi" not in c1

    c2 = build_result_caption(
        "Ali", 1, 5, 20.0, wrong_questions=["2", "3", "4", "5"],
        variant="1", variant_undetected=True,
    )
    assert "📄 Variant: <b>1</b>" in c2
    assert "avtomatik aniqlanmadi" in c2


# ---------------------------------------------------------------------------
# 4. End-to-end Bot Handler flows (V1/V2 editing, PDF picker, auto-detect, toggle)
# ---------------------------------------------------------------------------


def test_bot_multi_variant_end_to_end_creation_pdf_autodetect_and_toggle(monkeypatch):
    """Full bot flow: create exam, add V2 (text + scan), PDF V1/V2/all, scan V1/V2,
    external OCR variant detection, undetected fallback, and 1-tap V1 <-> V2 toggle."""
    from app.bot.handlers import scan as scan_mod

    async def _run():
        await init_db()
        prev_ocr = settings.OCR_MODE
        settings.OCR_MODE = "mock"
        h = BotHarness(user_id=990101, full_name="Variant Teacher")
        try:
            # 1) Create exam with V1 key (1A 2A 3A 4A 5A)
            await h.send_text("➕ Yangi imtihon")
            await h.send_text("Multi Variant Exam")
            await h.send_text("MV-1")
            await h.tap("preset:custom")
            await h.send_text("5")
            await h.send_text("0")
            await h.send_text("0")
            await h.tap("akey:text")
            calls = await h.send_text("1A 2A 3A 4A 5A")
            dash_msg = next(c for c in calls if isinstance(c, SendMessage))
            assert "Variantlar: V1 ✅ | V2 ➖" in dash_msg.text
            dash_datas = [
                btn.callback_data
                for row in dash_msg.reply_markup.inline_keyboard
                for btn in row
                if btn.callback_data
            ]
            pdf_cb = next(d for d in dash_datas if d.startswith("dashboard:pdf:"))
            exam_id = int(pdf_cb.split(":")[2])
            assert f"dashboard:variants:{exam_id}" in dash_datas

            # 2) Open Variant management -> add Variant 2 directly via text (no scan menu)
            calls = await h.tap(f"dashboard:variants:{exam_id}")
            var_menu = next(c for c in calls if isinstance(c, EditMessageText))
            assert "Variantlar: V1 ✅ | V2 ➖" in var_menu.text
            prompt_calls = await h.tap(f"variant:edit:{exam_id}:2")
            prompt_msg = next(c for c in prompt_calls if isinstance(c, SendMessage))
            assert "Variant 2" in prompt_msg.text
            assert "Kalit varaq skaner" not in prompt_msg.text
            calls = await h.send_text("1B 2B 3B 4B 5B")
            saved_msg = next(c for c in calls if isinstance(c, SendMessage))
            assert "Variant 2" in saved_msg.text
            assert "Variantlar: V1 ✅ | V2 ✅" in saved_msg.text

            # Verify Dashboard now shows V1 ✅ | V2 ✅
            calls = await h.tap(f"dashboard:open:{exam_id}")
            dash_open = next(c for c in calls if isinstance(c, EditMessageText))
            assert "Variantlar: V1 ✅ | V2 ✅" in dash_open.text

            # 3) PDF picker on multi-variant exam: V1, V2, and combined V1+V2 (2 pages)
            calls = await h.tap(f"dashboard:pdf:{exam_id}")
            picker = next(c for c in calls if isinstance(c, EditMessageText))
            picker_datas = [
                btn.callback_data
                for row in picker.reply_markup.inline_keyboard
                for btn in row
                if btn.callback_data
            ]
            assert f"dashboard:pdfv:{exam_id}:1" in picker_datas
            assert f"dashboard:pdfv:{exam_id}:2" in picker_datas
            assert f"dashboard:pdfv:{exam_id}:all" in picker_datas

            calls_v2 = await h.tap(f"dashboard:pdfv:{exam_id}:2")
            doc_v2 = next(c for c in calls_v2 if isinstance(c, SendDocument))
            assert "V2" in doc_v2.document.filename
            assert "Variant 2" in doc_v2.caption

            calls_all = await h.tap(f"dashboard:pdfv:{exam_id}:all")
            doc_all = next(c for c in calls_all if isinstance(c, SendDocument))
            assert "V1_V2" in doc_all.document.filename
            assert "2 sahifa" in doc_all.caption
            assert _count_pdf_pages(doc_all.document.data) == 2

            async with async_session_factory() as session:
                exam = await get_exam(session, exam_id=exam_id)
                assert exam is not None
                tm = exam.template_map_json
                sections = exam.sections_json

            # 4) Scan a Variant 2 ArUco sheet filled with all B's -> auto-detects V2 -> 5/5!
            sheet_v2 = render_synthetic_sheet(
                exam_id,
                sections,
                tm,
                {"1": "B", "2": "B", "3": "B", "4": "B", "5": "B"},
                "Bobur V2",
                variant="2",
            )
            ok, buf_v2 = cv2.imencode(".jpg", sheet_v2)
            assert ok

            await h.tap(f"dashboard:scan:{exam_id}")
            calls = await h.send_photo(buf_v2.tobytes())
            res_v2 = next(c for c in calls if isinstance(c, SendDocument))
            assert "5/5" in res_v2.caption
            assert "📄 Variant: <b>2</b>" in res_v2.caption
            assert "aniqlanmadi" not in res_v2.caption
            v2_buttons = [
                btn
                for row in res_v2.reply_markup.inline_keyboard
                for btn in row
            ]
            toggle_btn = next(
                (b for b in v2_buttons if b.callback_data and b.callback_data.startswith("sub:variant:")),
                None,
            )
            assert toggle_btn is not None
            assert toggle_btn.text == "🔄 Variant (V1 ↔ V2)"
            sub_v2_id = int(toggle_btn.callback_data.split(":")[2])

            async with async_session_factory() as session:
                sub_v2 = await get_submission(session, submission_id=sub_v2_id)
                assert sub_v2 is not None
                assert sub_v2.variant == "2"
                assert sub_v2.score == 5.0

            # 5) 1-Tap Variant Toggle on V2 submission: V2 -> V1 -> score becomes 0/5!
            calls = await h.tap(f"sub:variant:{sub_v2_id}")
            toggled_doc = next(c for c in calls if isinstance(c, SendDocument))
            assert "0/5" in toggled_doc.caption
            assert "📄 Variant: <b>1</b>" in toggled_doc.caption
            async with async_session_factory() as session:
                sub_after = await get_submission(session, submission_id=sub_v2_id)
                assert sub_after.variant == "1"
                assert sub_after.score == 0.0

            # Tap again: V1 -> V2 -> score jumps right back to 5/5!
            calls = await h.tap(f"sub:variant:{sub_v2_id}")
            toggled_back = next(c for c in calls if isinstance(c, SendDocument))
            assert "5/5" in toggled_back.caption
            assert "📄 Variant: <b>2</b>" in toggled_back.caption
            async with async_session_factory() as session:
                sub_back = await get_submission(session, submission_id=sub_v2_id)
                assert sub_back.variant == "2"
                assert sub_back.score == 5.0

            # 6) External (non-ArUco) sheet with undetected variant -> falls back to V1 & flags cleanly
            bmb = np.full((1200, 900, 3), 245, dtype=np.uint8)
            cv2.rectangle(bmb, (40, 40), (860, 1160), (0, 0, 0), 2)
            ok_bmb, buf_bmb = cv2.imencode(".jpg", bmb)
            assert ok_bmb

            # Mock provider returns ambiguous answers (1/5 on V1, 1/5 on V2 -> genuine tie)
            # with variant=None so Lock 3 cannot auto-match and safely flags undetected.
            class _UndetectedAmbiguousMock(MockOCRProvider):
                async def extract_full_sheet(self, image_bytes, sections, answer_key):
                    return {
                        "student_name": "BMB Student",
                        "name_confidence": 0.95,
                        "variant": None,
                        "closed_answers": {
                            "1": {"selected": "A", "confidence": 0.95},
                            "2": {"selected": "B", "confidence": 0.95},
                            "3": {"selected": "C", "confidence": 0.95},
                            "4": {"selected": "C", "confidence": 0.95},
                            "5": {"selected": "C", "confidence": 0.95},
                        },
                        "open_answers": {},
                    }

            monkeypatch.setattr(scan_mod, "get_ocr_provider", lambda: _UndetectedAmbiguousMock())
            calls = await h.send_photo(buf_bmb.tobytes())
            bmb_doc = next(c for c in calls if isinstance(c, SendDocument))
            # Fell back to V1 -> 1/5 against V1 key + flagged undetected!
            assert "1/5" in bmb_doc.caption
            assert "📄 Variant: <b>1</b> (⚠️ avtomatik aniqlanmadi)" in bmb_doc.caption
            bmb_sub_id = int(
                next(
                    b.callback_data
                    for row in bmb_doc.reply_markup.inline_keyboard
                    for b in row
                    if b.callback_data and b.callback_data.startswith("sub:variant:")
                ).split(":")[2]
            )
            async with async_session_factory() as session:
                queue = await get_review_queue(session, exam_id=exam_id)
                assert any(s.id == bmb_sub_id for s in queue)

            # Teacher taps 🔄 Variant (V1 ↔ V2) -> switches to V2 & clears flag!
            calls = await h.tap(f"sub:variant:{bmb_sub_id}")
            fixed_doc = next(c for c in calls if isinstance(c, SendDocument))
            assert "1/5" in fixed_doc.caption
            assert "📄 Variant: <b>2</b>" in fixed_doc.caption
            assert "aniqlanmadi" not in fixed_doc.caption

            # 7) Edit Variant 2 directly via text input (preserving V1 untouched)
            await h.tap(f"variant:edit:{exam_id}:2")
            calls = await h.send_text("1C 2C 3C 4C 5C")
            assert any(
                isinstance(c, SendMessage) and "Kalit saqlandi (Variant 2)" in c.text
                for c in calls
            )
            async with async_session_factory() as session:
                refreshed_exam = await get_exam(session, exam_id=exam_id)
                assert refreshed_exam.get_answer_key("2")["closed"]["1"] == "C"
                # Variant 1 stayed untouched!
                assert refreshed_exam.get_answer_key("1")["closed"]["1"] == "A"
        finally:
            settings.OCR_MODE = prev_ocr
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


def test_bot_exam_creation_supports_combined_v1_v2_paste():
    """Pasting both V1 and V2 in one message during creation configures both variants."""

    async def _run():
        await init_db()
        h = BotHarness(user_id=990102, full_name="Dual Paste Teacher")
        try:
            await h.send_text("➕ Yangi imtihon")
            await h.send_text("Dual Paste Exam")
            await h.send_text("DP-1")
            await h.tap("preset:custom")
            await h.send_text("3")
            await h.send_text("0")
            await h.send_text("0")
            await h.tap("akey:text")
            calls = await h.send_text("V1: 1A 2B 3C\nV2: 1C 2A 3B")
            dash = next(c for c in calls if isinstance(c, SendMessage))
            assert "Variantlar: V1 ✅ | V2 ✅" in dash.text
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
                assert exam.get_answer_key("1")["closed"] == {"1": "A", "2": "B", "3": "C"}
                assert exam.get_answer_key("2")["closed"] == {"1": "C", "2": "A", "3": "B"}
        finally:
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


def test_api_scan_auto_detects_variant_2_and_grades_against_v2(tmp_path):
    """POST /api/scan detects Variant 2 from QR and grades against V2 answer key."""
    from fastapi.testclient import TestClient
    import time
    import hmac
    import hashlib
    import json
    import urllib.parse

    from app.api.main import app

    sections = [{"type": "mcq_4", "start": 1, "end": 5}]
    telegram_id = 990205

    async def _setup():
        await init_db()
        async with async_session_factory() as session:
            teacher = await get_teacher(session, telegram_id=telegram_id)
            if teacher is None:
                teacher = await create_teacher(
                    session, telegram_id=telegram_id, full_name="API Variant Teacher"
                )
            exam = await create_exam(
                session,
                teacher_id=teacher.id,
                title="API MV Exam",
                group_name="API-MV",
                sections_json=sections,
                variants_json={
                    "1": {"closed": {str(i): "A" for i in range(1, 6)}, "open": {}},
                    "2": {"closed": {str(i): "D" for i in range(1, 6)}, "open": {}},
                },
            )
            tm = generate_exam_sheet(
                exam.id,
                exam.title,
                "API-MV",
                sections,
                str(tmp_path / "api_v2.pdf"),
                variant="2",
            )
            exam.template_map_json = tm
            await session.commit()
            exam_id = exam.id
        await engine.dispose()
        return exam_id, tm

    exam_id, tm = asyncio.run(_setup())
    sheet_v2 = render_synthetic_sheet(
        exam_id,
        sections,
        tm,
        {str(i): "D" for i in range(1, 6)},
        "Variant Two",
        variant="2",
    )
    ok, buf = cv2.imencode(".jpg", sheet_v2)
    assert ok

    # Build valid initData for the exam's teacher
    bot_token = settings.TELEGRAM_BOT_TOKEN or "123456:test"
    user_json = json.dumps({"id": telegram_id, "first_name": "API", "username": "api_variant_teacher"})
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

    prev_dev = settings.DEV_MODE
    prev_ocr = settings.OCR_MODE
    settings.DEV_MODE = True
    settings.OCR_MODE = "mock"
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/api/scan",
                files={"file": ("v2.jpg", buf.tobytes(), "image/jpeg")},
                data={"exam_id": str(exam_id), "telegram_init_data": init_data},
            )
        assert resp.status_code == 200, resp.text
        payload = resp.json()
        assert payload["variant"] == "2"
        assert payload["variant_undetected"] is False
        assert payload["score"] == 5.0
        assert payload["total"] == 5.0
        assert payload["percentage"] == 100.0
    finally:
        settings.DEV_MODE = prev_dev
        settings.OCR_MODE = prev_ocr
        asyncio.run(engine.dispose())

