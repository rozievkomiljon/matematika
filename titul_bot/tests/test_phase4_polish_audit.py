"""Phase 4 tests: Smart Review Queue, UX Guards, /health Diagnostics & Full Happy Path.

Covers:
  1. Smart Review Queue stepping: ONLY flagged submissions appear, 1-tap
     `✅ Tasdiqlash` approves & auto-advances, `active_exam_id` is preserved,
     and full action set (`✅ Tasdiqlash`, `✏️ Ism`, `🛠 Tuzatish`, `🔄 Variant`,
     `⏭ Keyingisi`, `🏠 Bosh menyu`) is present.
  2. Strict Telegram length guards (`safe_caption` <= 1024, `safe_message_text`
     <= 4096 with valid HTML tags, `safe_callback_data` <= 64 UTF-8 bytes) and
     standardized main menu + `❓ Yordam` / `/help`.
  3. `/health` diagnostics command: DB backend (`SQLite` & `PostgreSQL / Neon`),
     exam counts, disk usage, and strict secret masking (never leaks API keys
     or DB passwords).
  4. Full end-to-end production happy path: Create V1/V2 exam -> Link group ->
     Scan multi-page PDF (upright V1 + 180-deg upside-down V2) -> Fix 1 sheet
     -> Publish PNG leaderboard to group -> Export Excel + ZIP.
"""

from __future__ import annotations

import asyncio
import io
import os
import sys
import zipfile

import cv2
import openpyxl
import pytest
from aiogram.methods import EditMessageText, SendDocument, SendMessage, SendPhoto

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.bot.handlers.exam import build_health_report, mask_secret  # noqa: E402
from app.bot.keyboards import (  # noqa: E402
    MAIN_MENU_KEYBOARD,
    batch_summary_keyboard,
    confirm_student_delivery_keyboard,
    exam_dashboard_keyboard,
    fix_questions_keyboard,
    group_detail_keyboard,
    pdf_variant_picker_keyboard,
    question_actions_keyboard,
    review_nav_keyboard,
    student_name_confirm_keyboard,
    submission_actions_keyboard,
    variants_menu_keyboard,
)
from app.bot.result_format import (  # noqa: E402
    safe_callback_data,
    safe_caption,
    safe_message_text,
)
from app.config import settings  # noqa: E402
from app.db.repository import (  # noqa: E402
    create_exam,
    create_submission,
    create_teacher,
    get_exam,
    get_review_queue,
    get_submission,
    get_submissions_by_exam,
)
from app.db.session import Base, async_session_factory, engine, init_db  # noqa: E402
from app.services.sheet_generator import render_synthetic_sheet  # noqa: E402
from tests.test_bot_handlers import _validate_telegram_html  # noqa: E402
from tests.test_phase2_pdf_accuracy import _build_pdf_from_images, _send_document  # noqa: E402
from tests.test_phase3_distribution import Phase3Harness  # noqa: E402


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
# 1. Caption / Message / 64-Byte Callback Length Guards & Standardized Menu
# ---------------------------------------------------------------------------


def test_length_and_callback_guards_and_main_menu():
    """All truncation helpers preserve valid HTML & stay strictly within Telegram limits."""
    long_html = "<b>Sarlavha</b>\n" + "\n".join(
        f"• <i>O'quvchi &amp; {i}</i>: <code>1A 2B 3C 4D 5E</code>" for i in range(120)
    )
    cap = safe_caption(long_html)
    assert len(cap) <= 1024
    _validate_telegram_html(cap)

    msg = safe_message_text(long_html * 3)
    assert len(msg) <= 4096
    _validate_telegram_html(msg)

    # 64-byte UTF-8 callback data guard (including multi-byte Uzbek/emoji chars)
    long_cb = "sub:q:999999:" + "o‘quvchi_" * 15
    guarded = safe_callback_data(long_cb)
    assert len(guarded.encode("utf-8")) <= 64

    # Check every inline keyboard helper produces callback_data <= 64 UTF-8 bytes
    keyboards = [
        exam_dashboard_keyboard(12345, webapp_url="", review_count=4, variants=["1", "2"]),
        variants_menu_keyboard(12345, {"1": {"closed": {"1": "A"}}, "2": {"closed": {"1": "B"}}}),
        pdf_variant_picker_keyboard(12345, ["1", "2", "3", "4"]),
        submission_actions_keyboard(12345, flagged_count=3, variant="1", available_variants=["1", "2"]),
        review_nav_keyboard(12345, 1, 5, 67890, variant="1", available_variants=["1", "2"]),
        batch_summary_keyboard(12345, 3),
        fix_questions_keyboard(12345, [{"q": "x" * 70, "status": "wrong"}]),
        question_actions_keyboard(12345, "q" * 70, is_correct=False),
        group_detail_keyboard(12345),
        confirm_student_delivery_keyboard(12345, 10, group_id=99),
        student_name_confirm_keyboard(12345, ["Ali", "Vali"], "G'ulomov"),
    ]
    for kb in keyboards:
        for row in kb.inline_keyboard:
            for btn in row:
                if btn.callback_data is not None:
                    assert len(btn.callback_data.encode("utf-8")) <= 64, (
                        f"Callback too long: {btn.callback_data!r}"
                    )

    # Standardized persistent main menu
    menu_texts = [btn.text for row in MAIN_MENU_KEYBOARD.keyboard for btn in row]
    assert menu_texts == ["📝 Yangi imtihon", "📂 Imtihonlarim", "👥 Guruhlar", "❓ Yordam"]


# ---------------------------------------------------------------------------
# 2. Smart Review Queue Stepping & Approval
# ---------------------------------------------------------------------------


def test_smart_review_queue_step_approve_and_preserve_exam_id():
    """Review queue shows ONLY flagged sheets, offers full 1-tap actions, and auto-advances."""

    async def _run():
        h = Phase3Harness(user_id=997001, full_name="Queue Teacher")
        try:
            async with async_session_factory() as session:
                teacher = await create_teacher(
                    session, telegram_id=997001, full_name="Queue Teacher"
                )
                exam = await create_exam(
                    session,
                    teacher_id=teacher.id,
                    title="Review Queue Exam",
                    group_name="RQ-1",
                    variants_json={
                        "1": {"closed": {"1": "A", "2": "A"}, "open": {}},
                        "2": {"closed": {"1": "B", "2": "B"}, "open": {}},
                    },
                )
                # 1) Clean submission -> MUST NOT appear in review queue
                clean_sub = await create_submission(
                    session,
                    exam_id=exam.id,
                    student_name="Toza Oquvchi",
                    raw_ocr_name="Toza Oquvchi",
                    variant="1",
                    score=2.0,
                    total=2.0,
                    answers_json={"closed": {"1": "A", "2": "A"}, "open": {}, "wrong": []},
                    anomalies_json=[],
                )
                # 2) Flagged #1: Noma'lum name
                flag1 = await create_submission(
                    session,
                    exam_id=exam.id,
                    student_name="Noma'lum",
                    raw_ocr_name="Noma'lum",
                    variant="1",
                    score=2.0,
                    total=2.0,
                    answers_json={"closed": {"1": "A", "2": "A"}, "open": {}, "wrong": []},
                    anomalies_json=[],
                )
                # 3) Flagged #2: uncertain anomaly
                flag2 = await create_submission(
                    session,
                    exam_id=exam.id,
                    student_name="Shubhali Oquvchi",
                    raw_ocr_name="Shubhali Oquvchi",
                    variant="2",
                    score=1.0,
                    total=2.0,
                    answers_json={"closed": {"1": "B", "2": None}, "open": {}, "wrong": ["2"]},
                    anomalies_json=[{"question": "2", "type": "uncertain"}],
                )
                await session.commit()
                exam_id, clean_id, f1_id, f2_id = exam.id, clean_sub.id, flag1.id, flag2.id

            async with async_session_factory() as session:
                q = await get_review_queue(session, exam_id=exam_id)
                assert [s.id for s in q] == [f1_id, f2_id]
                assert clean_id not in [s.id for s in q]

            # Start review queue -> shows 1/2 with full 1-tap action bar
            calls = await h.tap(f"review:start:{exam_id}")
            card1 = next(c for c in calls if isinstance(c, (SendDocument, SendMessage)))
            body1 = getattr(card1, "caption", None) or card1.text
            assert "Tekshirish kerak</b> (1/2)" in body1
            btns1 = [b for row in card1.reply_markup.inline_keyboard for b in row]
            texts1 = [b.text for b in btns1]
            datas1 = [b.callback_data for b in btns1]
            assert "✅ Tasdiqlash" in texts1
            assert "✏️ Ism" in texts1
            assert "🛠 Tuzatish" in texts1
            assert "🔄 Variant (V1 ↔ V2)" in texts1
            assert "⏭ Keyingisi" in texts1
            assert "🏠 Bosh menyu" in texts1
            assert (await h.get_data()).get("active_exam_id") == exam_id

            # 1-tap ✅ Tasdiqlash on sheet 1 -> auto-advances to sheet 2 (now 1/1)
            ok1_cb = next(d for d in datas1 if d.startswith("review:ok:"))
            calls = await h.tap(ok1_cb)
            card2 = next(c for c in calls if isinstance(c, (SendDocument, SendMessage)))
            body2 = getattr(card2, "caption", None) or card2.text
            assert "Tekshirish kerak</b> (1/1)" in body2
            assert "Shubhali Oquvchi" in body2
            assert (await h.get_data()).get("active_exam_id") == exam_id

            # 1-tap ✅ Tasdiqlash on last sheet -> queue complete!
            ok2_cb = next(
                b.callback_data
                for row in card2.reply_markup.inline_keyboard
                for b in row
                if b.callback_data and b.callback_data.startswith("review:ok:")
            )
            calls = await h.tap(ok2_cb)
            assert any(
                isinstance(c, SendMessage) and "Barcha shubhali varaqlar tekshirildi" in c.text
                for c in calls
            )
            assert (await h.get_data()).get("active_exam_id") == exam_id

            async with async_session_factory() as session:
                assert await get_review_queue(session, exam_id=exam_id) == []
        finally:
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. /health Diagnostics Command & Secret Masking + Help
# ---------------------------------------------------------------------------


def test_health_command_masks_secrets_and_reports_neon(monkeypatch):
    """/health reports DB backend, exam counts, storage usage & strictly masks API keys."""
    assert mask_secret("") == "sozlanmagan"
    assert mask_secret("short") == "****"
    assert mask_secret("sk-proj-1234567890abcdef") == "sk-p…def"

    async def _run():
        h = Phase3Harness(user_id=997002, full_name="Admin Teacher")
        try:
            monkeypatch.setattr(settings, "OCR_API_KEY", "sk-super-secret-primary-98765")
            monkeypatch.setattr(settings, "OCR_FALLBACK_BASE_URL", "https://fallback.example/v1")
            monkeypatch.setattr(settings, "OCR_FALLBACK_API_KEY", "sk-fallback-secret-12345")
            monkeypatch.setattr(settings, "OCR_FALLBACK_MODEL", "gpt-4o-mini")

            calls = await h.send_text("/health")
            health_msg = next(c for c in calls if isinstance(c, SendMessage))
            assert "Tizim holati (/health)" in health_msg.text
            assert "SQLite (local)" in health_msg.text
            assert "Faol imtihonlar:" in health_msg.text
            assert "Disk bandligi:" in health_msg.text
            assert "uploads/:" in health_msg.text
            assert "exports/:" in health_msg.text
            # Secrets MUST NEVER leak!
            assert "sk-super-secret-primary-98765" not in health_msg.text
            assert "sk-fallback-secret-12345" not in health_msg.text
            assert "sk-s…765" in health_msg.text
            assert "sk-f…345" in health_msg.text

            # Verify PostgreSQL / Neon detection without leaking DB password
            monkeypatch.setattr(
                settings,
                "DATABASE_URL",
                "postgresql+asyncpg://titul_user:TOP_SECRET_DB_PASS@ep-cool-123.us-east-2.aws.neon.tech/titul?ssl=require",
            )
            neon_report = await build_health_report()
            assert "PostgreSQL / Neon" in neon_report
            assert "TOP_SECRET_DB_PASS" not in neon_report

            # Standardized ❓ Yordam works cleanly
            help_calls = await h.send_text("❓ Yordam")
            assert any(
                isinstance(c, SendMessage) and "Tezkor qo'llanma" in c.text
                for c in help_calls
            )
        finally:
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. Full End-to-End Happy Path
# ---------------------------------------------------------------------------


def test_full_production_happy_path_v1_v2_pdf_fix_publish_export():
    """Create V1/V2 exam -> Scan multi-page PDF -> Fix 1 sheet -> Publish -> Excel + ZIP."""

    async def _run():
        prev_ocr = settings.OCR_MODE
        settings.OCR_MODE = "mock"
        h = Phase3Harness(user_id=997003, full_name="Happy Path Ustoz")
        try:
            # 1) Create V1/V2 exam via standardized menu button
            await h.send_text("📝 Yangi imtihon")
            await h.send_text("Yakuniy Imtihon")
            await h.send_text("11-A")
            await h.tap("preset:custom")
            await h.send_text("5")
            await h.send_text("0")
            await h.send_text("0")
            await h.tap("akey:text")
            calls = await h.send_text("V1: 1A 2A 3A 4A 5A\nV2: 1B 2B 3B 4B 5B")
            dash = next(c for c in calls if isinstance(c, SendMessage))
            assert "Variantlar: V1 ✅ | V2 ✅" in dash.text
            exam_id = int(
                next(
                    b.callback_data
                    for row in dash.reply_markup.inline_keyboard
                    for b in row
                    if b.callback_data and b.callback_data.startswith("dashboard:pdf:")
                ).split(":")[2]
            )

            # 2) Link Telegram group via -100... chat ID
            await h.tap(f"exam:linkchat:{exam_id}")
            await h.send_text("-100999888777")

            async with async_session_factory() as session:
                exam = await get_exam(session, exam_id=exam_id)
                tm = exam.template_map_json
                sections = exam.sections_json

            # 3) Scan 2-page PDF: Page 1 = V1 (4/5, q5 wrong), Page 2 = 180-deg V2 (5/5)
            p1 = render_synthetic_sheet(
                exam_id, sections, tm, {"1": "A", "2": "A", "3": "A", "4": "A", "5": "C"},
                "Student One", variant="1",
            )
            p2 = cv2.rotate(
                render_synthetic_sheet(
                    exam_id, sections, tm, {"1": "B", "2": "B", "3": "B", "4": "B", "5": "B"},
                    "Student Two", variant="2",
                ),
                cv2.ROTATE_180,
            )
            pdf_bytes = _build_pdf_from_images([p1, p2])
            await h.tap(f"dashboard:scan:{exam_id}")
            pdf_calls = await _send_document(h, pdf_bytes, file_name="happy_batch.pdf")
            assert any(
                isinstance(c, (EditMessageText, SendMessage))
                and c.text
                and "Tekshirildi: <b>2</b> ta" in c.text
                for c in pdf_calls
            )
            assert any(
                isinstance(c, SendDocument) and c.document.filename.endswith(".xlsx")
                for c in pdf_calls
            )

            # 4) Fix question 5 on the 4/5 V1 sheet -> becomes 5/5!
            async with async_session_factory() as session:
                subs = await get_submissions_by_exam(session, exam_id=exam_id)
                assert len(subs) == 2
                sub_v1 = next(s for s in subs if s.variant == "1")
                assert sub_v1.score == 4.0
                sub_v1_id = sub_v1.id

            fix_calls = await h.tap(f"sub:toggle:{sub_v1_id}:5")
            assert any(
                isinstance(c, SendDocument) and "5/5" in (c.caption or "")
                for c in fix_calls
            )
            async with async_session_factory() as session:
                fixed = await get_submission(session, submission_id=sub_v1_id)
                assert fixed.score == 5.0

            # 5) Publish PNG Leaderboard to linked Telegram group
            pub_calls = await h.tap(f"publish:group:{exam_id}")
            photo = next(c for c in pub_calls if isinstance(c, SendPhoto))
            assert int(photo.chat_id) == -100999888777
            assert photo.photo.data.startswith(b"\x89PNG\r\n\x1a\n")

            # 6) Export Excel + ZIP
            xlsx_calls = await h.tap(f"export:xlsx:{exam_id}")
            xlsx_doc = next(c for c in xlsx_calls if isinstance(c, SendDocument))
            assert xlsx_doc.document.filename.endswith(".xlsx")
            wb = openpyxl.load_workbook(io.BytesIO(xlsx_doc.document.data))
            assert wb.sheetnames == ["Natijalar", "Savollar tahlili"]

            zip_calls = await h.tap(f"export:zip:{exam_id}")
            zip_doc = next(c for c in zip_calls if isinstance(c, SendDocument))
            assert zip_doc.document.filename.endswith(".zip")
            with zipfile.ZipFile(io.BytesIO(zip_doc.document.data)) as zf:
                assert len(zf.namelist()) == 2
        finally:
            settings.OCR_MODE = prev_ocr
            await h.close()
            await engine.dispose()

    asyncio.run(_run())
