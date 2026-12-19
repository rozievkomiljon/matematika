"""Unit and end-to-end handler tests for the 4 productivity, access & accuracy upgrades:

  1. Flexible Custom Question Counts (35-q preset, arbitrary/closed+open spec,
     auto-detect from pasted key) + clean 100% mode + matching A4 PDF generation.
  2. Group Classification (DB auto-migration, category picker, schedule note,
     1-tap category filters in ``👥 Guruhlar``).
  3. Owner-Controlled Access Whitelist (``AccessControlMiddleware``, student
     ``/start join_`` bypass, ``📩 Ruxsat so'rash`` -> admin 1-tap approve/reject,
     ``/admin`` stats, grant by ID/``@username``, revoke, expiration).
  4. Accuracy & Productivity Upgrades (exam-aware split OCR skipping open crop
     on closed-only exams, duplicate-student warning + replace/drop callbacks,
     1-tap exam cloning preserving layout/mode/group).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import cv2
import numpy as np
import pytest
from aiogram.methods import EditMessageText, SendDocument, SendMessage
from aiogram.types import CallbackQuery, Chat, Message, PhotoSize, Update, User
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings  # noqa: E402
from app.db.database import ensure_schema_columns  # noqa: E402
from app.db.repository import (  # noqa: E402
    create_exam,
    create_group,
    create_submission,
    create_teacher,
    find_duplicate_submission,
    get_exam,
    get_exams_by_teacher,
    get_group,
    get_submission,
    get_submissions_by_exam,
    get_teacher,
    grant_allowed_user,
    is_user_allowed,
    list_groups,
)
from app.db.session import async_session_factory, engine, init_db  # noqa: E402
from app.services.ocr_service import OpenAICompatibleVisionOCR  # noqa: E402
from app.services.rasch_service import is_milliy_sertifikat_45  # noqa: E402
from app.services.sheet_generator import (  # noqa: E402
    generate_exam_sheet,
    infer_sections_from_answer_key,
    parse_custom_question_spec,
    render_synthetic_sheet,
)
from tests.test_bot_handlers import BotHarness  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers for multi-user BotHarness interactions
# ---------------------------------------------------------------------------


class MultiUserHarness(BotHarness):
    """BotHarness supporting sending messages/callbacks as any Telegram user ID."""

    async def send_text_as(
        self,
        user_id: int,
        text: str,
        *,
        full_name: str = "User",
        username: str | None = None,
    ) -> list[object]:
        self._update_id += 1
        self._msg_id += 1
        start_idx = len(self.session.calls)
        msg = Message(
            message_id=self._msg_id,
            date=datetime.now(timezone.utc),
            chat=Chat(id=user_id, type="private"),
            from_user=User(
                id=user_id,
                is_bot=False,
                first_name=full_name,
                username=username,
            ),
            text=text,
        )
        await self.dp.feed_update(self.bot, Update(update_id=self._update_id, message=msg))
        return self.session.calls[start_idx:]

    async def tap_as(
        self,
        user_id: int,
        callback_data: str,
        *,
        full_name: str = "User",
        username: str | None = None,
    ) -> list[object]:
        self._update_id += 1
        self._msg_id += 1
        start_idx = len(self.session.calls)
        origin = Message(
            message_id=self._msg_id,
            date=datetime.now(timezone.utc),
            chat=Chat(id=user_id, type="private"),
            from_user=User(id=999999, is_bot=True, first_name="TitulBot"),
            text="menu",
        )
        cb = CallbackQuery(
            id=f"cb_{self._update_id}",
            from_user=User(
                id=user_id,
                is_bot=False,
                first_name=full_name,
                username=username,
            ),
            chat_instance=f"ci_{user_id}",
            message=origin,
            data=callback_data,
        )
        await self.dp.feed_update(
            self.bot, Update(update_id=self._update_id, callback_query=cb)
        )
        return self.session.calls[start_idx:]


def _texts(calls: list[object]) -> list[str]:
    out: list[str] = []
    for c in calls:
        if isinstance(c, (SendMessage, EditMessageText)) and c.text:
            out.append(c.text)
        elif isinstance(c, SendDocument) and c.caption:
            out.append(c.caption)
    return out


# ---------------------------------------------------------------------------
# 1. Flexible Custom Question Counts & Auto-Detect from Key
# ---------------------------------------------------------------------------


def test_parse_custom_question_spec_and_infer_from_key():
    sections_35, c35, o35 = parse_custom_question_spec("35")
    assert sections_35 == [{"type": "mcq_4", "start": 1, "end": 35}]
    assert (c35, o35) == (35, 0)

    sections_25_5, c25, o5 = parse_custom_question_spec("25+5")
    assert sections_25_5 == [
        {"type": "mcq_4", "start": 1, "end": 25},
        {"type": "open_single", "start": 26, "end": 30},
    ]
    assert (c25, o5) == (25, 5)

    with pytest.raises(ValueError):
        parse_custom_question_spec("0")
    with pytest.raises(ValueError):
        parse_custom_question_spec("abc")
    with pytest.raises(ValueError):
        parse_custom_question_spec("120")

    # Infer 35 closed A-D from pasted key
    key_35 = {"closed": {str(i): "ABCD"[(i - 1) % 4] for i in range(1, 36)}, "open": {}}
    sec, cc, oc = infer_sections_from_answer_key(key_35)
    assert sec == [{"type": "mcq_4", "start": 1, "end": 35}]
    assert (cc, oc) == (35, 0)

    # Infer Milliy Sertifikat 45 (1..32 mcq_4, 33..35 mcq_6, 36..45 open_ab)
    key_45 = {
        "closed": {
            **{str(i): "A" for i in range(1, 33)},
            **{str(i): "E" for i in range(33, 36)},
        },
        "open": {f"{q}{p}": "1" for q in range(36, 46) for p in ("a", "b")},
    }
    sec45, cc45, oc45 = infer_sections_from_answer_key(key_45)
    assert sec45 == [
        {"type": "mcq_4", "start": 1, "end": 32},
        {"type": "mcq_6", "start": 33, "end": 35},
        {"type": "open_ab", "start": 36, "end": 45},
    ]
    assert (cc45, oc45) == (35, 10)


def test_bot_custom_35_and_auto_key_creation_uses_100_percent_mode(tmp_path):
    async def _run():
        await init_db()
        h = BotHarness(user_id=981001, full_name="Custom Count Teacher")
        try:
            # A) 📙 35 talik (100%) preset
            await h.send_text("📝 Yangi imtihon")
            await h.send_text("35-talik Nazorat")
            await h.send_text("10-F")
            await h.tap("preset:closed_35")
            await h.tap("akey:text")
            key_35_text = " ".join(f"{i}:{'ABCD'[(i - 1) % 4]}" for i in range(1, 36))
            calls = await h.send_text(key_35_text)
            joined = "\n".join(_texts(calls))
            assert "100% foiz tizimi" in joined
            assert "Rash" not in joined

            # B) ✏️ Boshqa son kiritish -> "25+5"
            await h.send_text("📝 Yangi imtihon")
            await h.send_text("25+5 Aralash")
            await h.send_text("10-F")
            await h.tap("preset:custom_count")
            spec_calls = await h.send_text("25+5")
            assert any("25 ta yopiq + 5 ta ochiq" in t for t in _texts(spec_calls))
            await h.tap("akey:text")
            key_30_mix = " ".join(f"{i}A" for i in range(1, 26)) + " " + " ".join(
                f"{i}: {i}" for i in range(26, 31)
            )
            mix_calls = await h.send_text(key_30_mix)
            assert any("100% foiz tizimi" in t for t in _texts(mix_calls))

            # C) ⚡ Kalitdan avto-yaratish -> 35 closed questions auto-detected!
            await h.send_text("📝 Yangi imtihon")
            await h.send_text("Avto 35 Imtihon")
            await h.send_text("10-F")
            await h.tap("preset:auto_key")
            auto_calls = await h.send_text(key_35_text)
            auto_joined = "\n".join(_texts(auto_calls))
            assert "Imtihon yaratildi" in auto_joined
            assert "100% foiz tizimi" in auto_joined

            async with async_session_factory() as session:
                teacher = await get_teacher(session, telegram_id=981001)
                exams = await get_exams_by_teacher(session, teacher_id=teacher.id)
                auto_exam = next(e for e in exams if e.title == "Avto 35 Imtihon")
                assert auto_exam.closed_count == 35
                assert auto_exam.open_count == 0
                assert auto_exam.sections_json == [{"type": "mcq_4", "start": 1, "end": 35}]
                assert is_milliy_sertifikat_45(auto_exam) is False
                assert auto_exam.template_map_json is not None
                assert len(auto_exam.template_map_json["closed_questions"]) == 35
                assert len(auto_exam.template_map_json["open_questions"]) == 0
        finally:
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Exam-Aware External Split OCR (skip open crop when closed-only)
# ---------------------------------------------------------------------------


def test_external_split_ocr_skips_open_crop_for_closed_only_35q_and_30q():
    async def _run():
        ocr = OpenAICompatibleVisionOCR(
            api_base_url="http://mock.local/v1", api_key="k", model="m"
        )
        sheet_bgr = np.full((1200, 900, 3), 255, dtype=np.uint8)

        single_calls: list[str] = []
        multi_calls: list[str] = []

        async def _fake_vision_json(img_b64, prompt, fallback, **kwargs):
            single_calls.append(prompt)
            return {
                "student_name": "Karimov Ali",
                "name_confidence": 0.95,
                "variant": "1",
                "variant_confidence": 0.95,
            }

        async def _fake_vision_multi(images_b64, prompt, fallback, **kwargs):
            multi_calls.append(prompt)
            return {str(i): "A" for i in range(1, 36)}

        ocr._vision_json = _fake_vision_json  # type: ignore[method-assign]
        ocr._vision_json_multi = _fake_vision_multi  # type: ignore[method-assign]

        # 35-question closed-only exam: Pass 3 (open crop) MUST be skipped!
        sections_35 = [{"type": "mcq_4", "start": 1, "end": 35}]
        key_35 = {"closed": {str(i): "A" for i in range(1, 36)}, "open": {}}
        res_35 = await ocr.extract_external_bmb_split(
            sheet_bgr,
            sections_35,
            key_35,
            closed_questions=[str(i) for i in range(1, 36)],
            open_questions=[],
        )
        assert len(single_calls) == 1  # ONLY header crop; NO open-ended OCR call!
        assert len(multi_calls) == 1
        assert "1..35" in multi_calls[0]
        assert '"35":"D"' in multi_calls[0]
        assert len(res_35["closed_answers"]) == 35
        assert res_35["open_answers"] == {}

        # 30-question DTM exam: prompt says 1..30 and skips open crop!
        single_calls.clear()
        multi_calls.clear()
        sections_30 = [{"type": "mcq_4", "start": 1, "end": 30}]
        key_30 = {"closed": {str(i): "B" for i in range(1, 31)}, "open": {}}
        res_30 = await ocr.extract_external_bmb_split(
            sheet_bgr,
            sections_30,
            key_30,
            closed_questions=[str(i) for i in range(1, 31)],
            open_questions=[],
        )
        assert len(single_calls) == 1
        assert "1..30" in multi_calls[0]
        assert '"30":"D"' in multi_calls[0]
        assert len(res_30["closed_answers"]) == 30
        assert res_30["open_answers"] == {}

        # 45-question Milliy Sertifikat WITH open questions: Pass 3 MUST execute!
        single_calls.clear()
        multi_calls.clear()
        sections_45 = [
            {"type": "mcq_4", "start": 1, "end": 32},
            {"type": "mcq_6", "start": 33, "end": 35},
            {"type": "open_ab", "start": 36, "end": 45},
        ]
        key_45 = {
            "closed": {str(i): "A" for i in range(1, 36)},
            "open": {f"{q}{p}": "1" for q in range(36, 46) for p in ("a", "b")},
        }
        await ocr.extract_external_bmb_split(sheet_bgr, sections_45, key_45)
        assert len(single_calls) == 2  # Header + Open-ended crop!

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. Group Classification (DB auto-migration + creation + filtering)
# ---------------------------------------------------------------------------


def test_group_classification_migration_creation_and_filtering(tmp_path):
    async def _run():
        # A) Verify ensure_schema_columns safely adds category & schedule_note on legacy DB
        legacy_db = tmp_path / "legacy_groups.db"
        leg_engine = create_async_engine(f"sqlite+aiosqlite:///{legacy_db}")
        try:
            async with leg_engine.begin() as conn:
                await conn.execute(
                    text(
                        "CREATE TABLE student_groups ("
                        "id INTEGER PRIMARY KEY, teacher_id INTEGER NOT NULL, "
                        "name VARCHAR(255) NOT NULL, roster_json JSON NOT NULL)"
                    )
                )
                await conn.execute(
                    text(
                        "INSERT INTO student_groups (id, teacher_id, name, roster_json) "
                        "VALUES (1, 1, 'Legacy 9-A', '[]')"
                    )
                )
                added = await ensure_schema_columns(conn)
                assert ("student_groups", "category") in added
                assert ("student_groups", "schedule_note") in added
                # Existing row preserved with default 'Boshqa'
                row = (
                    await conn.execute(
                        text("SELECT name, category, schedule_note FROM student_groups WHERE id = 1")
                    )
                ).first()
                assert row == ("Legacy 9-A", "Boshqa", None)
        finally:
            await leg_engine.dispose()

        # B) Bot flow: create 2 groups with different categories + schedule note, then filter
        await init_db()
        h = BotHarness(user_id=981002, full_name="Group Cat Teacher")
        try:
            await h.send_text("👥 Guruhlar")
            await h.tap("group:new")
            await h.send_text("11-DTM Pro")
            async with async_session_factory() as session:
                t = await get_teacher(session, telegram_id=981002)
                g_dtm = (await list_groups(session, teacher_id=t.id))[0]

            # Pick category DTM and enter schedule note
            await h.tap(f"group:setcat:{g_dtm.id}:DTM")
            sched_calls = await h.send_text("Dush-Chor-Jum 14:00")
            joined = "\n".join(_texts(sched_calls))
            assert "📗 DTM" in joined
            assert "Dush-Chor-Jum 14:00" in joined

            # Create a second group classified as Milliy Sertifikat (skip schedule)
            await h.tap("group:new")
            await h.send_text("11-MS Elite")
            async with async_session_factory() as session:
                g_ms = next(
                    g
                    for g in await list_groups(session, teacher_id=t.id)
                    if g.name == "11-MS Elite"
                )
            await h.tap(f"group:setcat:{g_ms.id}:Milliy Sertifikat")
            await h.tap(f"group:sched_skip:{g_ms.id}")

            # Filter by DTM -> ONLY 11-DTM Pro appears in group buttons!
            filter_calls = await h.tap("group:filter:DTM")
            edit_msg = next(
                c for c in filter_calls if isinstance(c, (EditMessageText, SendMessage))
            )
            btn_texts = [
                b.text
                for row in edit_msg.reply_markup.inline_keyboard
                for b in row
            ]
            assert any("11-DTM Pro" in txt and "[DTM]" in txt for txt in btn_texts)
            assert not any("11-MS Elite" in txt for txt in btn_texts)
            assert "✅ DTM" in btn_texts

            # Filter by Hammasi -> BOTH groups appear
            all_calls = await h.tap("group:filter:Hammasi")
            all_msg = next(
                c for c in all_calls if isinstance(c, (EditMessageText, SendMessage))
            )
            all_btns = [
                b.text
                for row in all_msg.reply_markup.inline_keyboard
                for b in row
            ]
            assert any("11-DTM Pro" in txt for txt in all_btns)
            assert any("11-MS Elite" in txt for txt in all_btns)
        finally:
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. Owner-Controlled Access Whitelist & /admin Panel
# ---------------------------------------------------------------------------


def test_access_control_whitelist_student_bypass_admin_approval_and_revoke():
    async def _run():
        await init_db()
        prev_admins = settings.ADMIN_IDS
        admin_id = 5582178765
        teacher_id = 982002
        student_id = 982003
        pregrant_id = 982004
        expired_id = 982005
        settings.ADMIN_IDS = str(admin_id)
        h = MultiUserHarness(user_id=admin_id, full_name="Primary Owner")
        try:
            # Create a group owned by admin for valid student onboarding deep link test
            async with async_session_factory() as session:
                adm_teacher = await get_teacher(session, telegram_id=admin_id)
                if adm_teacher is None:
                    adm_teacher = await create_teacher(
                        session, telegram_id=admin_id, full_name="Primary Owner"
                    )
                grp = await create_group(
                    session,
                    teacher_id=adm_teacher.id,
                    name="Access Group",
                    roster=["Karimov Alisher"],
                )
                # Pre-insert an expired user to confirm expiry blocks access
                await grant_allowed_user(
                    session,
                    telegram_user_id=expired_id,
                    full_name="Expired Teacher",
                    expires_at=datetime.now(timezone.utc).replace(tzinfo=None)
                    - timedelta(days=1),
                )
                await session.commit()
                group_id = grp.id

            # 1) Primary admin (5582178765) has full bot + /admin access
            adm_start = await h.send_text_as(admin_id, "/start", full_name="Primary Owner")
            assert any("xush kelibsiz" in t.lower() for t in _texts(adm_start))

            adm_panel = await h.send_text_as(admin_id, "/admin", full_name="Primary Owner")
            adm_msg = next(c for c in adm_panel if isinstance(c, SendMessage))
            assert "Admin boshqaruv paneli" in adm_msg.text
            assert "Imtihonlar:" in adm_msg.text
            assert "Tekshirilgan ishlar:" in adm_msg.text
            adm_btn_texts = [
                b.text
                for row in adm_msg.reply_markup.inline_keyboard
                for b in row
            ]
            assert "➕ O'qituvchi qo'shish" in adm_btn_texts
            assert "📋 Ruxsat etilganlar" in adm_btn_texts

            # 2) Unauthorized stranger is strictly blocked with plain message ONLY
            #    (no self-signup button, zero messages sent to admin!)
            blocked_calls = await h.send_text_as(
                teacher_id, "/start", full_name="Yangi Ustoz", username="yangi_ustoz"
            )
            send_msgs = [c for c in blocked_calls if isinstance(c, SendMessage)]
            assert len(send_msgs) == 1
            assert send_msgs[0].chat_id == teacher_id
            assert (
                send_msgs[0].text
                == "🔒 Bu bot yopiq tizim. Foydalanish uchun admin ruxsati kerak."
            )
            assert send_msgs[0].reply_markup is None

            # Forged/non-existent /start join_99999999 is ALSO strictly blocked!
            fake_join = await h.send_text_as(
                teacher_id, "/start join_99999999", full_name="Stranger"
            )
            assert any("Bu bot yopiq tizim" in t for t in _texts(fake_join))

            # Expired AllowedUser is ALSO blocked
            exp_calls = await h.send_text_as(expired_id, "/start", full_name="Expired")
            assert any("Bu bot yopiq tizim" in t for t in _texts(exp_calls))

            # 3) Valid student /start join_<existing_group_id> & onboarding IS allowed
            stu_calls = await h.send_text_as(
                student_id, f"/start join_{group_id}", full_name="Alisher"
            )
            assert any("Access Group" in t for t in _texts(stu_calls))
            stu_done = await h.send_text_as(
                student_id, "Karimov Alisher", full_name="Alisher"
            )
            assert any("ulandingiz" in t for t in _texts(stu_done))
            # After onboarding finishes, student still cannot access teacher menu
            stu_teacher_try = await h.send_text_as(
                student_id, "📝 Yangi imtihon", full_name="Alisher"
            )
            assert any("Bu bot yopiq tizim" in t for t in _texts(stu_teacher_try))

            # 4) Admin adds teacher_id explicitly via /admin -> ➕ O'qituvchi qo'shish
            await h.tap_as(admin_id, "admin:add", full_name="Primary Owner")
            add_id_calls = await h.send_text_as(
                admin_id, str(teacher_id), full_name="Primary Owner"
            )
            assert any("Ruxsat berildi" in t for t in _texts(add_id_calls))

            # Whitelisted teacher now passes middleware cleanly!
            ok_calls = await h.send_text_as(
                teacher_id, "/start", full_name="Yangi Ustoz", username="yangi_ustoz"
            )
            assert any("xush kelibsiz" in t.lower() for t in _texts(ok_calls))

            # Whitelisted teacher still CANNOT access /admin
            non_admin_cmd = await h.send_text_as(
                teacher_id, "/admin", full_name="Yangi Ustoz"
            )
            assert any("faqat adminlar uchun" in t.lower() for t in _texts(non_admin_cmd))

            # 5) Admin also grants another teacher by @username
            await h.tap_as(admin_id, "admin:add", full_name="Primary Owner")
            await h.send_text_as(admin_id, "@pregranted_teacher", full_name="Primary Owner")
            pre_ok = await h.send_text_as(
                pregrant_id,
                "/start",
                full_name="Pre Granted",
                username="pregranted_teacher",
            )
            assert any("xush kelibsiz" in t.lower() for t in _texts(pre_ok))

            # 6) Admin lists allowed users and revokes teacher_id via 1-tap 🚫 O'chirish
            list_calls = await h.tap_as(admin_id, "admin:list", full_name="Primary Owner")
            list_msg = next(
                c for c in list_calls if isinstance(c, (EditMessageText, SendMessage))
            )
            revoke_cb = next(
                b.callback_data
                for row in list_msg.reply_markup.inline_keyboard
                for b in row
                if b.callback_data
                and b.callback_data.startswith("admin:revoke:")
                and str(teacher_id) in b.text
            )
            assert "🚫 O'chirish:" in next(
                b.text
                for row in list_msg.reply_markup.inline_keyboard
                for b in row
                if b.callback_data == revoke_cb
            )
            await h.tap_as(admin_id, revoke_cb, full_name="Primary Owner")

            # Revoked teacher is immediately blocked again!
            revoked_calls = await h.send_text_as(
                teacher_id, "/start", full_name="Yangi Ustoz", username="yangi_ustoz"
            )
            assert any("Bu bot yopiq tizim" in t for t in _texts(revoked_calls))
        finally:
            settings.ADMIN_IDS = prev_admins
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. Duplicate Student Guard & 1-Tap Exam Cloning
# ---------------------------------------------------------------------------


def test_duplicate_student_guard_and_1tap_exam_clone(tmp_path):
    async def _run():
        prev_ocr = settings.OCR_MODE
        settings.OCR_MODE = "mock"
        await init_db()
        h = BotHarness(user_id=983001, full_name="Dup Clone Teacher")
        try:
            # Create a group + 35-q exam via repository
            async with async_session_factory() as session:
                teacher = await get_teacher(session, telegram_id=983001)
                if teacher is None:
                    teacher = await create_teacher(
                        session, telegram_id=983001, full_name="Dup Clone Teacher"
                    )
                grp = await create_group(
                    session,
                    teacher_id=teacher.id,
                    name="10-Dup",
                    category="DTM",
                    roster=["Mock O'quvchi", "Valiyev Bobur"],
                )
                sections = [{"type": "mcq_4", "start": 1, "end": 5}]
                key = {"closed": {"1": "A", "2": "B", "3": "C", "4": "D", "5": "A"}, "open": {}}
                exam = await create_exam(
                    session,
                    teacher_id=teacher.id,
                    title="Original 5Q Exam",
                    group_id=grp.id,
                    group_name=grp.name,
                    closed_count=5,
                    open_count=0,
                    answer_key_json=key,
                    sections_json=sections,
                    roster_json=grp.roster_json,
                )
                await session.commit()
                exam_id = exam.id

            pdf_path = tmp_path / "orig.pdf"
            tmap = generate_exam_sheet(
                exam_id=exam_id,
                title="Original 5Q Exam",
                group_name="10-Dup",
                sections=sections,
                output_pdf_path=str(pdf_path),
                variant="1",
            )
            async with async_session_factory() as session:
                db_ex = await get_exam(session, exam_id=exam_id)
                db_ex.template_map_json = tmap
                await session.commit()

            # Build synthetic filled sheet (MockOCRProvider returns "Mock O'quvchi")
            sheet1 = render_synthetic_sheet(
                exam_id,
                sections,
                tmap,
                {"1": "A", "2": "B", "3": "C", "4": "D", "5": "A"},
                "Mock O'quvchi",
                variant="1",
            )
            ok, buf1 = cv2.imencode(".jpg", sheet1)
            assert ok
            jpg1 = buf1.tobytes()

            # Open dashboard so active_exam_id is set
            await h.tap(f"dashboard:open:{exam_id}")

            # 1st scan: NO duplicate warning
            c1 = await h.send_photo(jpg1)
            doc1 = next(c for c in c1 if isinstance(c, SendDocument))
            assert "allaqachon tekshirilgan" not in (doc1.caption or "")

            # 2nd scan for same student: triggers Duplicate Student Guard!
            c2 = await h.send_photo(jpg1)
            doc2 = next(c for c in c2 if isinstance(c, SendDocument))
            assert "Diqqat:" in (doc2.caption or "")
            assert "allaqachon tekshirilgan" in (doc2.caption or "")
            dup_cbs = [
                b.callback_data
                for row in doc2.reply_markup.inline_keyboard
                for b in row
            ]
            replace_cb = next(cb for cb in dup_cbs if cb.startswith("sub:dup_replace:"))
            drop_cb = next(cb for cb in dup_cbs if cb.startswith("sub:dup_drop_new:"))
            assert replace_cb and drop_cb

            # Tap "🔄 Eskisini o'chirib yangisini qoldirish" -> only 1 submission remains!
            old_id, new_id = [int(x) for x in replace_cb.split(":")[2:4]]
            await h.tap(replace_cb)
            async with async_session_factory() as session:
                assert await get_submission(session, submission_id=old_id) is None
                assert await get_submission(session, submission_id=new_id) is not None
                assert len(await get_submissions_by_exam(session, exam_id=exam_id)) == 1

            # 3rd scan + tap "🗑 Yangisini o'chirish" -> drops the new duplicate, keeps previous!
            c3 = await h.send_photo(jpg1)
            doc3 = next(c for c in c3 if isinstance(c, SendDocument))
            drop_cb_3 = next(
                b.callback_data
                for row in doc3.reply_markup.inline_keyboard
                for b in row
                if b.callback_data and b.callback_data.startswith("sub:dup_drop_new:")
            )
            new_id_3 = int(drop_cb_3.split(":")[2])
            await h.tap(drop_cb_3)
            async with async_session_factory() as session:
                assert await get_submission(session, submission_id=new_id_3) is None
                assert await get_submission(session, submission_id=new_id) is not None
                # "Noma'lum" is never flagged as duplicate
                assert (
                    await find_duplicate_submission(
                        session, exam_id=exam_id, student_name="Noma'lum"
                    )
                    is None
                )

            # 1-Tap Exam Clone ("📋 Nusxalash")
            clone_calls = await h.tap(f"dashboard:clone:{exam_id}")
            clone_joined = "\n".join(_texts(clone_calls))
            assert "Imtihon nusxalandi" in clone_joined
            assert "javob kalitini" in clone_joined.lower()

            # Immediately paste new answer key for the cloned exam
            key_calls = await h.send_text("1B 2C 3D 4A 5B")
            assert any("Kalit saqlandi" in t for t in _texts(key_calls))

            async with async_session_factory() as session:
                t = await get_teacher(session, telegram_id=983001)
                exams = await get_exams_by_teacher(session, teacher_id=t.id)
                cloned_ex = next(e for e in exams if "(nusxa)" in e.title)
                assert cloned_ex.group_id == grp.id
                assert cloned_ex.group_name == grp.name
                assert cloned_ex.sections_json == sections
                assert cloned_ex.closed_count == 5
                assert cloned_ex.open_count == 0
                assert cloned_ex.answer_key_json["closed"]["1"] == "B"
                assert is_milliy_sertifikat_45(cloned_ex) is False
        finally:
            settings.OCR_MODE = prev_ocr
            await h.close()
            await engine.dispose()

    asyncio.run(_run())
