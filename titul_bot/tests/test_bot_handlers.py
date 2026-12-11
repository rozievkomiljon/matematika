"""End-to-end Aiogram 3 runtime smoke tests for all Telegram bot handlers.

Uses a real ``Dispatcher`` (``build_dispatcher()`` + ``MemoryStorage``) and a
real ``Bot`` backed by a custom ``BaseSession`` so every outgoing Telegram
method (``SendMessage``, ``EditMessageText``, ``EditMessageReplyMarkup``,
``SendDocument``, ``AnswerCallbackQuery``) undergoes real Aiogram/Pydantic
validation plus strict Telegram HTML entity parsing.
"""

from __future__ import annotations

import asyncio
import io
import os
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import cv2
import numpy as np
import pytest
from aiogram import Bot
from aiogram.client.default import DefaultBotProperties
from aiogram.client.session.base import BaseSession
from aiogram.enums import ParseMode
from aiogram.methods import (
    AnswerCallbackQuery,
    EditMessageReplyMarkup,
    EditMessageText,
    GetFile,
    SendDocument,
    SendMessage,
)
from aiogram.types import (
    CallbackQuery,
    Chat,
    File as TgFile,
    Message,
    PhotoSize,
    ReplyKeyboardMarkup,
    Update,
    User,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.bot.keyboards import MAIN_MENU_KEYBOARD  # noqa: E402
from app.bot.main import build_dispatcher  # noqa: E402
from app.config import settings  # noqa: E402
from app.db.repository import get_exam, get_submission, list_groups  # noqa: E402
from app.db.session import Base, async_session_factory, engine, init_db  # noqa: E402
from app.services.sheet_generator import generate_exam_sheet, render_synthetic_sheet  # noqa: E402


# ---------------------------------------------------------------------------
# Strict mock Telegram session (Pydantic + HTML entity validator)
# ---------------------------------------------------------------------------


def _validate_telegram_html(text: str | None) -> None:
    """Validate Telegram-subset HTML tags/entities (catches unescaped <, >, &)."""
    if not text:
        return
    # Telegram <br> is not used; check strict XML well-formedness for tags/entities.
    try:
        ET.fromstring(f"<root>{text}</root>")
    except ET.ParseError as exc:
        raise AssertionError(f"Invalid Telegram HTML in message: {exc}\nText:\n{text}")


class RecordingTelegramSession(BaseSession):
    """Fake Aiogram BaseSession that validates & records every Telegram API call."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[object] = []
        self._msg_seq = 100

    async def close(self) -> None:
        return None

    async def make_request(self, bot: Bot, method, timeout: int | None = None):
        self.calls.append(method)

        if isinstance(method, (SendMessage, EditMessageText)):
            if method.parse_mode == ParseMode.HTML or (
                method.parse_mode is None
                and bot.default
                and bot.default.parse_mode == ParseMode.HTML
            ):
                _validate_telegram_html(method.text)

        if isinstance(method, EditMessageText):
            # Guard explicitly as well (Pydantic already rejects ReplyKeyboardMarkup)
            assert not isinstance(method.reply_markup, ReplyKeyboardMarkup)

        if isinstance(method, SendDocument):
            if method.parse_mode == ParseMode.HTML or (
                method.parse_mode is None
                and bot.default
                and bot.default.parse_mode == ParseMode.HTML
            ):
                _validate_telegram_html(method.caption)

        if isinstance(method, AnswerCallbackQuery):
            return True

        if isinstance(method, EditMessageReplyMarkup):
            return True

        if isinstance(method, GetFile):
            return TgFile(
                file_id=method.file_id,
                file_unique_id=f"uniq_{method.file_id}",
                file_path="photos/mock_file.jpg",
            )

        if isinstance(method, (SendMessage, EditMessageText, SendDocument)):
            self._msg_seq += 1
            chat_id = int(method.chat_id)
            return Message(
                message_id=self._msg_seq,
                date=datetime.now(timezone.utc),
                chat=Chat(id=chat_id, type="private"),
                from_user=User(id=999000, is_bot=True, first_name="TitulBot"),
                text=getattr(method, "text", None),
                caption=getattr(method, "caption", None),
                reply_markup=(
                    method.reply_markup
                    if not isinstance(method.reply_markup, ReplyKeyboardMarkup)
                    else None
                ),
            )

        return True

    async def stream_content(self, url: str, headers=None, timeout: int = 30, chunk_size: int = 65536, raise_for_status: bool = True):
        if False:
            yield b""


# ---------------------------------------------------------------------------
# Fixtures & update builders
# ---------------------------------------------------------------------------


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


_SHARED_DP = build_dispatcher()


class BotHarness:
    """Drives real Dispatcher updates against RecordingTelegramSession."""

    def __init__(self, user_id: int = 777001, full_name: str = "Ustoz <Test> & Co"):
        self.session = RecordingTelegramSession()
        self.bot = Bot(
            token="123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11",
            session=self.session,
            default=DefaultBotProperties(parse_mode=ParseMode.HTML),
        )
        self.dp = _SHARED_DP
        self.user = User(id=user_id, is_bot=False, first_name=full_name)
        self.chat = Chat(id=user_id, type="private")
        self._update_id = 0
        self._msg_id = 0
        self._cb_id = 0
        self.bot.download_file = AsyncMock(side_effect=self._fake_download)
        self._download_payload: bytes = b""

    async def _fake_download(self, file_path: str):
        return io.BytesIO(self._download_payload)

    def set_download_bytes(self, payload: bytes) -> None:
        self._download_payload = payload

    async def send_text(self, text: str) -> list[object]:
        self._update_id += 1
        self._msg_id += 1
        before = len(self.session.calls)
        msg = Message(
            message_id=self._msg_id,
            date=datetime.now(timezone.utc),
            chat=self.chat,
            from_user=self.user,
            text=text,
        )
        await self.dp.feed_update(self.bot, Update(update_id=self._update_id, message=msg))
        return self.session.calls[before:]

    async def send_photo(self, image_bytes: bytes) -> list[object]:
        self._update_id += 1
        self._msg_id += 1
        self.set_download_bytes(image_bytes)
        before = len(self.session.calls)
        msg = Message(
            message_id=self._msg_id,
            date=datetime.now(timezone.utc),
            chat=self.chat,
            from_user=self.user,
            photo=[
                PhotoSize(
                    file_id="photo_small",
                    file_unique_id="u_small",
                    width=100,
                    height=140,
                ),
                PhotoSize(
                    file_id="photo_large",
                    file_unique_id="u_large",
                    width=1240,
                    height=1754,
                ),
            ],
        )
        await self.dp.feed_update(self.bot, Update(update_id=self._update_id, message=msg))
        return self.session.calls[before:]

    async def tap(self, data: str, on_message: Message | None = None) -> list[object]:
        self._update_id += 1
        self._cb_id += 1
        before = len(self.session.calls)
        if on_message is None:
            self._msg_id += 1
            on_message = Message(
                message_id=self._msg_id,
                date=datetime.now(timezone.utc),
                chat=self.chat,
                from_user=User(id=999000, is_bot=True, first_name="TitulBot"),
                text="placeholder",
            )
        cb = CallbackQuery(
            id=f"cb_{self._cb_id}",
            from_user=self.user,
            chat_instance=str(self.chat.id),
            data=data,
            message=on_message,
        )
        await self.dp.feed_update(
            self.bot, Update(update_id=self._update_id, callback_query=cb)
        )
        new_calls = self.session.calls[before:]
        assert any(isinstance(c, AnswerCallbackQuery) for c in new_calls), (
            f"Callback {data!r} did not call callback.answer()"
        )
        return new_calls

    async def get_state(self) -> str | None:
        from aiogram.fsm.storage.base import StorageKey

        key = StorageKey(bot_id=self.bot.id, chat_id=self.chat.id, user_id=self.user.id)
        return await self.dp.storage.get_state(key)

    async def close(self) -> None:
        await self.bot.session.close()


# ---------------------------------------------------------------------------
# End-to-end handler flow tests
# ---------------------------------------------------------------------------


def test_start_custom_exam_akey_text_pdf_and_cancel():
    async def _run():
        h = BotHarness(user_id=888001)
        try:
            # /start
            calls = await h.send_text("/start")
            assert any(isinstance(c, SendMessage) and "xush kelibsiz" in c.text for c in calls)

            # ➕ Yangi imtihon -> custom counts -> akey:text -> PDF
            await h.send_text("➕ Yangi imtihon")
            await h.send_text("9-sinf <Algebra & Trigonometriya>")
            await h.send_text("9-A <Test>")

            # Choose Custom preset
            calls = await h.tap("preset:custom")
            assert any(isinstance(c, EditMessageText) for c in calls)

            await h.send_text("5")  # A-D closed
            await h.send_text("0")  # A-F
            calls = await h.send_text("1")  # open_single
            assert any(isinstance(c, SendMessage) and "kalitini" in c.text for c in calls)

            # Previously crashed with ValidationError (CANCEL_KEYBOARD inside edit_text)!
            calls = await h.tap("akey:text")
            assert any(
                isinstance(c, SendMessage)
                and isinstance(c.reply_markup, ReplyKeyboardMarkup)
                for c in calls
            )

            # Enter answer key (including `<` / `>` math edge cases? use valid key)
            calls = await h.send_text("1A 2B 3C 4D 5A 6: 1/2")
            dash_msg = next(c for c in calls if isinstance(c, SendMessage))
            assert "Imtihon yaratildi" in dash_msg.text
            assert dash_msg.reply_markup is not None
            # Extract exam_id from dashboard:pdf:{id}
            pdf_cb = next(
                btn.callback_data
                for row in dash_msg.reply_markup.inline_keyboard
                for btn in row
                if btn.callback_data and btn.callback_data.startswith("dashboard:pdf:")
            )
            exam_id = int(pdf_cb.split(":")[2])

            # Tap 📄 Titul varaq (PDF)
            calls = await h.tap(f"dashboard:pdf:{exam_id}")
            doc_call = next(c for c in calls if isinstance(c, SendDocument))
            assert doc_call.document.filename.endswith(".pdf")

            # Tap ⬅️ Orqaga (exam:list) on dashboard
            calls = await h.tap("exam:list")
            assert any(isinstance(c, EditMessageText) and "imtihonlaringiz" in c.text for c in calls)

            # Test ❌ Bekor qilish state reset from custom flow
            await h.send_text("➕ Yangi imtihon")
            await h.send_text("Cancel Test")
            await h.send_text("9-B")
            await h.tap("preset:custom")
            assert await h.get_state() is not None
            calls = await h.send_text("❌ Bekor qilish")
            assert await h.get_state() is None
            assert any(
                isinstance(c, SendMessage) and c.reply_markup == MAIN_MENU_KEYBOARD
                for c in calls
            )

            # Test inline exam:cancel from preset screen
            await h.send_text("➕ Yangi imtihon")
            await h.send_text("Cancel Inline")
            await h.send_text("9-C")
            calls = await h.tap("exam:cancel")
            assert await h.get_state() is None
            assert any(
                isinstance(c, SendMessage) and c.reply_markup == MAIN_MENU_KEYBOARD
                for c in calls
            )
        finally:
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


def test_group_management_and_photo_scan_rename_override_export():
    async def _run():
        prev_ocr = settings.OCR_MODE
        settings.OCR_MODE = "mock"
        h = BotHarness(user_id=888002)
        try:
            # 1. 👥 Mening guruhlarim -> create -> rename -> edit roster
            calls = await h.send_text("👥 Mening guruhlarim")
            assert any(isinstance(c, SendMessage) for c in calls)

            await h.tap("group:new")
            calls = await h.send_text("9-A <Guruh>")
            assert any("Guruh yaratildi" in c.text for c in calls if isinstance(c, SendMessage))

            async with async_session_factory() as session:
                groups = await list_groups(session, teacher_id=1)
                # Find the group created by 888002
                from app.db.repository import get_teacher

                t = await get_teacher(session, telegram_id=888002)
                groups = await list_groups(session, teacher_id=t.id)
                assert len(groups) == 1
                group_id = groups[0].id

            await h.tap(f"group:rename:{group_id}")
            calls = await h.send_text("10-A & B")
            assert any("yangilandi" in c.text for c in calls if isinstance(c, SendMessage))

            await h.tap(f"group:roster:{group_id}")
            await h.send_text("1. Mock O‘quvchi\n2. Valiyev Bobur\n3. Karimov Alisher")

            # 2. Create an exam linked to this group
            await h.send_text("➕ Yangi imtihon")
            await h.send_text("Scan <Test> Exam")
            await h.tap(f"exam_group_pick:{group_id}")
            await h.tap("preset:custom")
            await h.send_text("5")
            await h.send_text("0")
            await h.send_text("0")
            await h.tap("akey:text")
            calls = await h.send_text("1A 2A 3A 4A 5A")
            dash_msg = next(c for c in calls if isinstance(c, SendMessage))
            pdf_cb = next(
                btn.callback_data
                for row in dash_msg.reply_markup.inline_keyboard
                for btn in row
                if btn.callback_data and btn.callback_data.startswith("dashboard:pdf:")
            )
            exam_id = int(pdf_cb.split(":")[2])

            # Ensure PDF/template_map exists
            await h.tap(f"dashboard:pdf:{exam_id}")

            async with async_session_factory() as session:
                exam = await get_exam(session, exam_id=exam_id)
                tm = exam.template_map_json
                sections = exam.sections_json

            # Build a tilted synthetic sheet: q1..q3 = A, q4 = B (wrong), q5 = B (wrong)
            filled = {"1": "A", "2": "A", "3": "A", "4": "B", "5": "B"}
            clean = render_synthetic_sheet(exam_id, sections, tm, filled, "Mock Oquvchi", defects=[])
            ok, buf = cv2.imencode(".jpg", clean)
            assert ok

            # 3. Select scan mode & send photo
            await h.tap(f"dashboard:scan:{exam_id}")
            calls = await h.send_photo(buf.tobytes())
            doc_call = next(c for c in calls if isinstance(c, SendDocument))
            assert "3/5" in doc_call.caption
            assert doc_call.document.filename == "3_5 - Mock_O‘quvchi.jpg"

            # Extract submission_id from sub:rename:{id}
            rename_cb = next(
                btn.callback_data
                for row in doc_call.reply_markup.inline_keyboard
                for btn in row
                if btn.callback_data and btn.callback_data.startswith("sub:rename:")
            )
            sub_id = int(rename_cb.split(":")[2])

            # 4. Rename via 1-tap roster suggestion button
            calls = await h.tap(f"sub:rename:{sub_id}")
            sugg_msg = next(c for c in calls if isinstance(c, SendMessage))
            pick_cb = sugg_msg.reply_markup.inline_keyboard[1][0].callback_data  # Valiyev Bobur
            calls = await h.tap(pick_cb)
            ren_doc = next(c for c in calls if isinstance(c, SendDocument))
            assert "Valiyev Bobur" in ren_doc.caption
            assert ren_doc.document.filename == "3_5 - Valiyev_Bobur.jpg"

            # 5. Score override callback (+1 on question 4)
            calls = await h.tap(f"sub:score:{sub_id}")
            ovr_msg = next(c for c in calls if isinstance(c, SendMessage))
            fix_cb = next(
                btn.callback_data
                for row in ovr_msg.reply_markup.inline_keyboard
                for btn in row
                if btn.callback_data and btn.callback_data.startswith(f"sub:fixq:{sub_id}:4")
            )
            calls = await h.tap(fix_cb)
            ovr_doc = next(c for c in calls if isinstance(c, SendDocument))
            assert "4/5" in ovr_doc.caption
            assert ovr_doc.document.filename == "4_5 - Valiyev_Bobur.jpg"

            # 6. Results + Excel & ZIP export callbacks
            calls = await h.tap(f"dashboard:results:{exam_id}")
            res_call = next(c for c in calls if isinstance(c, EditMessageText))
            assert "Valiyev Bobur" in res_call.text
            assert "export:xlsx:" in str(res_call.reply_markup)

            calls = await h.tap(f"export:xlsx:{exam_id}")
            xlsx_doc = next(c for c in calls if isinstance(c, SendDocument))
            assert xlsx_doc.document.filename.endswith(".xlsx")

            calls = await h.tap(f"export:zip:{exam_id}")
            zip_doc = next(c for c in calls if isinstance(c, SendDocument))
            assert zip_doc.document.filename.endswith(".zip")

            # Verify group stats renders valid HTML
            calls = await h.tap(f"group:stats:{group_id}")
            assert any(isinstance(c, EditMessageText) and "Valiyev Bobur" in c.text for c in calls)

            # 7. Rename exam & bulk re-grade via dashboard
            await h.tap(f"dashboard:rename:{exam_id}")
            calls = await h.send_text("Renamed <Exam> & Final")
            assert any(
                isinstance(c, SendMessage) and "Renamed &lt;Exam&gt; &amp; Final" in c.text
                for c in calls
            )

            await h.tap(f"dashboard:editkey:{exam_id}")
            calls = await h.send_text("1A 2A 3A 4A 5B")
            assert any(
                isinstance(c, SendMessage) and "1</b> ta skanerlangan varaq" in c.text
                for c in calls
            )
            async with async_session_factory() as session:
                sub_after = await get_submission(session, submission_id=sub_id)
                assert sub_after.score == 5.0
                assert sub_after.percentage == 100.0
                assert sub_after.renamed_filename == "5_5 - Valiyev_Bobur.jpg"

            # 8. Master key scan flow (akey:scan -> photo -> confirm text)
            await h.send_text("➕ Yangi imtihon")
            await h.send_text("Master Scan Exam")
            await h.tap(f"exam_group_pick:{group_id}")
            await h.tap("preset:custom")
            await h.send_text("5")
            await h.send_text("0")
            await h.send_text("0")
            calls = await h.tap("akey:scan")
            assert any(
                isinstance(c, SendMessage)
                and isinstance(c.reply_markup, ReplyKeyboardMarkup)
                for c in calls
            )
            calls = await h.send_photo(buf.tobytes())
            assert any(
                isinstance(c, SendMessage) and "Kalit varaqdan" in c.text
                for c in calls
            )
            calls = await h.send_text("1A 2A 3A 4B 5B")
            assert any(
                isinstance(c, SendMessage) and "Imtihon yaratildi" in c.text
                for c in calls
            )
        finally:
            settings.OCR_MODE = prev_ocr
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


def test_non_aruco_external_sheet_fallback_scan():
    """Sending an external BMB-like sheet without ArUco/QR grades via fallback OCR."""
    async def _run():
        prev_ocr = settings.OCR_MODE
        settings.OCR_MODE = "mock"
        h = BotHarness(user_id=888003, full_name="BMB Teacher")
        try:
            # Create exam (without generating PDF, so template_map_json is None)
            await h.send_text("➕ Yangi imtihon")
            await h.send_text("BMB External Exam")
            await h.send_text("BMB-1")
            await h.tap("preset:custom")
            await h.send_text("5")
            await h.send_text("0")
            await h.send_text("0")
            await h.tap("akey:text")
            # Key: 1..3 = A, 4..5 = B -> MockOCRProvider returns "A" for 1..5 => score 3/5
            calls = await h.send_text("1A 2A 3A 4B 5B")
            dash_msg = next(c for c in calls if isinstance(c, SendMessage))
            scan_cb = next(
                btn.callback_data
                for row in dash_msg.reply_markup.inline_keyboard
                for btn in row
                if btn.callback_data and btn.callback_data.startswith("dashboard:scan:")
            )
            exam_id = int(scan_cb.split(":")[2])

            await h.tap(f"dashboard:scan:{exam_id}")

            # Build external sheet image WITHOUT ArUco markers or QR code
            bmb_img = np.full((1400, 1000, 3), 240, dtype=np.uint8)
            cv2.rectangle(bmb_img, (80, 60), (920, 1340), (255, 255, 255), -1)
            cv2.rectangle(bmb_img, (80, 60), (920, 1340), (30, 30, 30), 2)
            cv2.putText(bmb_img, "BMB ABITURIENT VARAQ", (220, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
            ok, buf = cv2.imencode(".jpg", bmb_img)
            assert ok

            calls = await h.send_photo(buf.tobytes())
            doc_call = next(c for c in calls if isinstance(c, SendDocument))
            assert "3/5" in doc_call.caption
            assert doc_call.document.filename == "3_5 - Mock_O'quvchi.jpg"

            rename_cb = next(
                btn.callback_data
                for row in doc_call.reply_markup.inline_keyboard
                for btn in row
                if btn.callback_data and btn.callback_data.startswith("sub:rename:")
            )
            sub_id = int(rename_cb.split(":")[2])

            async with async_session_factory() as session:
                sub = await get_submission(session, submission_id=sub_id)
                assert sub is not None
                assert sub.score == 3.0
                assert sub.total == 5.0
                assert sub.percentage == 60.0
                assert sub.renamed_filename == "3_5 - Mock_O'quvchi.jpg"
        finally:
            settings.OCR_MODE = prev_ocr
            await h.close()
            await engine.dispose()

    asyncio.run(_run())
