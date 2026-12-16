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
    SendPhoto,
)
from aiogram.types import (
    CallbackQuery,
    Chat,
    Document,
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
        self.cloud_files: dict[str, bytes] = {}
        self._path_to_fid: dict[str, str] = {}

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

        if isinstance(method, (SendDocument, SendPhoto)):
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
            fpath = f"cloud/{method.file_id}"
            self._path_to_fid[fpath] = method.file_id
            return TgFile(
                file_id=method.file_id,
                file_unique_id=f"uniq_{method.file_id}",
                file_path=fpath,
            )

        if isinstance(method, (SendMessage, EditMessageText, SendDocument, SendPhoto)):
            self._msg_seq += 1
            chat_id = int(method.chat_id)
            doc_obj = None
            photo_list = None
            if isinstance(method, SendDocument):
                if isinstance(method.document, str):
                    fid = method.document
                    fname = None
                else:
                    fid = f"tg_doc_{self._msg_seq}"
                    fname = getattr(method.document, "filename", None)
                    if hasattr(method.document, "data"):
                        self.cloud_files[fid] = bytes(method.document.data)
                    elif hasattr(method.document, "path") and os.path.exists(method.document.path):
                        with open(method.document.path, "rb") as fh:
                            self.cloud_files[fid] = fh.read()
                doc_obj = Document(
                    file_id=fid,
                    file_unique_id=f"uniq_{fid}",
                    file_name=fname,
                )
            elif isinstance(method, SendPhoto):
                if isinstance(method.photo, str):
                    fid = method.photo
                else:
                    fid = f"tg_photo_{self._msg_seq}"
                    if hasattr(method.photo, "data"):
                        self.cloud_files[fid] = bytes(method.photo.data)
                    elif hasattr(method.photo, "path") and os.path.exists(method.photo.path):
                        with open(method.photo.path, "rb") as fh:
                            self.cloud_files[fid] = fh.read()
                photo_list = [
                    PhotoSize(
                        file_id=fid,
                        file_unique_id=f"uniq_{fid}",
                        width=100,
                        height=100,
                    )
                ]
            return Message(
                message_id=self._msg_seq,
                date=datetime.now(timezone.utc),
                chat=Chat(id=chat_id, type="private"),
                from_user=User(id=999000, is_bot=True, first_name="TitulBot"),
                text=getattr(method, "text", None),
                caption=getattr(method, "caption", None),
                document=doc_obj,
                photo=photo_list,
                reply_markup=(
                    method.reply_markup
                    if not isinstance(method.reply_markup, ReplyKeyboardMarkup)
                    else None
                ),
            )

        return True

    async def stream_content(self, url: str, headers=None, timeout: int = 30, chunk_size: int = 65536, raise_for_status: bool = True):
        for fpath, fid in self._path_to_fid.items():
            if url.endswith(fpath) and fid in self.cloud_files:
                yield self.cloud_files[fid]
                return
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

    async def _fake_download(self, file_path: str, destination=None, **kwargs):
        fid = self.session._path_to_fid.get(file_path)
        if fid and fid in self.session.cloud_files:
            data = self.session.cloud_files[fid]
        else:
            data = self._download_payload
        if destination is not None:
            if hasattr(destination, "write"):
                destination.write(data)
                return destination
            with open(destination, "wb") as fh:
                fh.write(data)
            return None
        return io.BytesIO(data)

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

    async def send_album(
        self, image_bytes: bytes, count: int = 2, media_group_id: str | None = None
    ) -> list[object]:
        """Feed an album (media group) of ``count`` photo messages."""
        self.set_download_bytes(image_bytes)
        before = len(self.session.calls)
        mgid = media_group_id or f"album_{self._update_id + 1}"
        for _ in range(count):
            self._update_id += 1
            self._msg_id += 1
            msg = Message(
                message_id=self._msg_id,
                date=datetime.now(timezone.utc),
                chat=self.chat,
                from_user=self.user,
                media_group_id=mgid,
                photo=[
                    PhotoSize(
                        file_id="photo_large",
                        file_unique_id=f"u_large_{self._msg_id}",
                        width=1240,
                        height=1754,
                    )
                ],
            )
            await self.dp.feed_update(
                self.bot, Update(update_id=self._update_id, message=msg)
            )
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

    async def get_data(self) -> dict:
        from aiogram.fsm.storage.base import StorageKey

        key = StorageKey(bot_id=self.bot.id, chat_id=self.chat.id, user_id=self.user.id)
        return await self.dp.storage.get_data(key)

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

            # Analytics dashboard card
            calls = await h.tap(f"dashboard:analytics:{exam_id}")
            analytics_call = next(
                c
                for c in calls
                if isinstance(c, (EditMessageText, SendMessage))
                and "Tahlil:" in c.text
            )
            assert "Qatnashchilar" in analytics_call.text
            assert "Ball taqsimoti" in analytics_call.text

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
            key_msg = next(
                c
                for c in calls
                if isinstance(c, SendMessage) and "Kalit saqlandi" in c.text
            )
            regrade_cb = next(
                btn.callback_data
                for row in key_msg.reply_markup.inline_keyboard
                for btn in row
                if btn.callback_data and btn.callback_data.startswith("regrade:run:")
            )
            calls = await h.tap(regrade_cb)
            assert any(
                isinstance(c, (SendMessage, EditMessageText))
                and "Qayta hisoblash yakunlandi" in c.text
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


def test_second_photo_after_rename_preserves_active_exam_id(monkeypatch):
    """Sending a 2nd photo right after renaming/editing still remembers active_exam_id."""
    async def _run():
        prev_ocr = settings.OCR_MODE
        settings.OCR_MODE = "mock"
        h = BotHarness(user_id=888004, full_name="Persist Teacher")
        try:
            await h.send_text("➕ Yangi imtihon")
            await h.send_text("Persist Exam")
            await h.send_text("P-1")
            await h.tap("preset:custom")
            await h.send_text("10")
            await h.send_text("0")
            await h.send_text("0")
            await h.tap("akey:text")
            calls = await h.send_text(" ".join(f"{i}A" for i in range(1, 11)))
            dash_msg = next(c for c in calls if isinstance(c, SendMessage))
            scan_cb = next(
                btn.callback_data
                for row in dash_msg.reply_markup.inline_keyboard
                for btn in row
                if btn.callback_data and btn.callback_data.startswith("dashboard:scan:")
            )
            exam_id = int(scan_cb.split(":")[2])

            await h.tap(f"dashboard:pdf:{exam_id}")
            async with async_session_factory() as session:
                exam = await get_exam(session, exam_id=exam_id)
                tm = exam.template_map_json
                sections = exam.sections_json

            # Build an ArUco sheet with 9 blank questions (> 8 anomalies -> compact summary)
            clean = render_synthetic_sheet(
                exam_id, sections, tm, {"1": "A"}, "Oquvchi 1", defects=[]
            )
            ok, buf = cv2.imencode(".jpg", clean)
            assert ok

            await h.tap(f"dashboard:scan:{exam_id}")
            calls = await h.send_photo(buf.tobytes())
            doc1 = next(c for c in calls if isinstance(c, SendDocument))
            assert "Bo'sh: 2–10 (9 ta)" in doc1.caption
            assert "1-savol" not in doc1.caption
            rename_cb = next(
                btn.callback_data
                for row in doc1.reply_markup.inline_keyboard
                for btn in row
                if btn.callback_data and btn.callback_data.startswith("sub:rename:")
            )
            sub_id = int(rename_cb.split(":")[2])

            # Rename via typed text (previously called state.clear() and wiped scan_exam_id)
            await h.tap(f"sub:rename:{sub_id}")
            calls = await h.send_text("Birinchi Oquvchi")
            assert any(
                isinstance(c, SendDocument) and "Birinchi Oquvchi" in c.caption
                for c in calls
            )

            # Send a 2nd photo (external non-ArUco sheet with no QR) right away
            bmb = np.full((1000, 750, 3), 245, dtype=np.uint8)
            cv2.rectangle(bmb, (40, 40), (710, 960), (0, 0, 0), 2)
            ok2, buf2 = cv2.imencode(".jpg", bmb)
            assert ok2
            calls2 = await h.send_photo(buf2.tobytes())
            doc2 = next(c for c in calls2 if isinstance(c, SendDocument))
            assert "10/10" in doc2.caption
        finally:
            settings.OCR_MODE = prev_ocr
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


def test_download_file_with_retry_recovers_and_reports_timeout(monkeypatch):
    """_download_file_with_retry retries on TimeoutError and surfaces a clean Uzbek error."""
    from app.bot.handlers import scan as scan_mod

    async def _no_sleep(_sec: float) -> None:
        return None

    monkeypatch.setattr(scan_mod.asyncio, "sleep", _no_sleep)

    async def _run():
        # 1) Transient TimeoutError twice -> succeeds on 3rd attempt
        attempts = {"n": 0}

        class _FlakyBot:
            async def download_file(self, file_path: str, timeout: int = 60):
                attempts["n"] += 1
                assert timeout == 60
                if attempts["n"] < 3:
                    raise TimeoutError("timed out")
                return io.BytesIO(b"ok-bytes")

        data = await scan_mod._download_file_with_retry(_FlakyBot(), "photos/x.jpg", retries=3)
        assert data == b"ok-bytes"
        assert attempts["n"] == 3

        # 2) Persistent TimeoutError across all retries -> clean Uzbek message in handler
        prev_ocr = settings.OCR_MODE
        settings.OCR_MODE = "mock"
        h = BotHarness(user_id=888005, full_name="Timeout Teacher")
        try:
            await h.send_text("➕ Yangi imtihon")
            await h.send_text("Timeout Exam")
            await h.send_text("T-1")
            await h.tap("preset:custom")
            await h.send_text("5")
            await h.send_text("0")
            await h.send_text("0")
            await h.tap("akey:text")
            await h.send_text("1A 2A 3A 4A 5A")

            async def _always_timeout(file_path: str, **kwargs):
                raise TimeoutError("simulated timeout")

            h.bot.download_file = AsyncMock(side_effect=_always_timeout)
            calls = await h.send_photo(b"unused")
            assert any(
                isinstance(c, SendMessage)
                and "Telegramdan rasmni yuklab olishda tarmoq uzildi" in c.text
                for c in calls
            )
        finally:
            settings.OCR_MODE = prev_ocr
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Phase 2: compact result cards, quick fixes, album summary & review queue
# ---------------------------------------------------------------------------


def test_phase2_compact_caption_compression_and_batch_summary():
    """Anomalies collapse into ranges; batch summary computes average + top-3."""
    from app.bot.result_format import (
        build_batch_summary,
        build_result_caption,
        compress_ranges,
    )

    assert compress_ranges(list(range(1, 16)) + [22]) == "1–15, 22 (16 ta)"
    assert compress_ranges(["36a", "37b", "12"]) == "12, 36a, 37b (3 ta)"
    assert compress_ranges([]) == ""

    caption = build_result_caption(
        "Karimov <Alisher>",
        80.0,
        100.0,
        80.0,
        wrong_questions=["22"],
        anomalies=[
            {"question": str(q), "type": "blank"} for q in range(1, 16)
        ],
        per_question={"22": {"status": "filled"}},
    )
    # HTML must be escaped (strict Telegram parse in other tests).
    assert "Karimov &lt;Alisher&gt;" in caption
    assert "⚠️ Bo'sh: 1–15 (15 ta)" in caption
    assert "❌ Xato savollar: 22 (1 ta)" in caption
    # No per-question spam.
    assert "1-savol" not in caption
    assert len(caption) <= 1024

    perfect = build_result_caption("Ali", 5, 5, 100.0, per_question={})
    assert perfect.startswith("✅")
    assert "Barcha javoblar to'g'ri" in perfect

    summary, flagged = build_batch_summary(
        [
            {
                "student_name": "Ali",
                "score": 8,
                "total": 10,
                "percentage": 80.0,
                "anomalies": [],
            },
            {
                "student_name": "Noma'lum",
                "score": 3,
                "total": 10,
                "percentage": 30.0,
                "anomalies": [{"question": "2", "type": "blank"}],
            },
            {
                "student_name": "Zilola",
                "score": 5,
                "total": 10,
                "percentage": 50.0,
                "anomalies": [],
            },
        ]
    )
    assert flagged == 1
    assert "Albom yakunlandi" in summary
    assert "Tekshirildi: <b>3</b>" in summary
    assert "O'rtacha: <b>53.3%</b>" in summary
    assert "1. Ali — 8/10 (80%)" in summary
    assert "Tekshirish kerak: <b>1</b>" in summary


def test_phase2_quick_action_keyboards_layout():
    """New inline keyboards expose 1-tap actions, pagination and confirmations."""
    from app.bot.keyboards import (
        batch_summary_keyboard,
        delete_confirm_keyboard,
        fix_questions_keyboard,
        question_actions_keyboard,
        rename_suggestions_keyboard,
        review_nav_keyboard,
        submission_actions_keyboard,
    )

    def _buttons(markup):
        return [b for row in markup.inline_keyboard for b in row]

    actions = _buttons(submission_actions_keyboard(7, flagged_count=3))
    labels = [b.text for b in actions]
    datas = [b.callback_data for b in actions]
    assert labels[0] == "✏️ Ism"
    assert "🛠 Tuzatish (3)" in labels
    assert "🗑 O'chirish" in labels
    assert datas[:3] == [
        "sub:rename:7",
        "sub:fixmenu:7:0",
        "sub:delask:7",
    ]

    rename = _buttons(rename_suggestions_keyboard(7, ["Ali", "Bek", "Cem", "Dil"]))
    picks = [b for b in rename if b.callback_data.startswith("sub:pickname:")]
    assert len(picks) == 3  # top-3 only
    assert any(b.text == "✍️ Qo'lda yozish" for b in rename)
    assert "sub:manrename:7" in [b.callback_data for b in rename]

    items = [{"q": str(i), "status": "wrong"} for i in range(1, 21)]
    grid = _buttons(fix_questions_keyboard(7, items, page=0, page_size=8))
    assert "sub:q:7:1" in [b.callback_data for b in grid]
    assert "sub:q:7:9" not in [b.callback_data for b in grid]
    grid_datas = [b.callback_data for b in grid]
    assert "sub:fixmenu:7:1" in grid_datas
    assert "1/3" in [b.text for b in grid]

    last = _buttons(fix_questions_keyboard(7, items, page=99, page_size=8))
    assert "sub:fixmenu:7:1" in [b.callback_data for b in last]

    detail = _buttons(question_actions_keyboard(7, "4", is_correct=False))
    detail_datas = [b.callback_data for b in detail]
    assert "sub:toggle:7:4" in detail_datas
    assert "sub:ans:7:4" in detail_datas
    assert "sub:fixmenu:7:0" in detail_datas

    confirm = _buttons(delete_confirm_keyboard(7))
    assert "sub:delok:7" in [b.callback_data for b in confirm]

    batch = _buttons(batch_summary_keyboard(5, 2))
    assert "review:start:5" in [b.callback_data for b in batch]

    nav = [b.callback_data for b in _buttons(review_nav_keyboard(5, 1, 3, 42))]
    assert "review:go:5:0" in nav
    assert "review:go:5:2" in nav
    assert "sub:fixmenu:42:0" in nav


async def _create_exam_with_pdf(
    h: BotHarness, *, title: str, group: str, count: int, key: str
) -> tuple[int, dict, list]:
    """Create a custom closed-question exam and generate its template map."""
    await h.send_text("➕ Yangi imtihon")
    await h.send_text(title)
    await h.send_text(group)
    await h.tap("preset:custom")
    await h.send_text(str(count))
    await h.send_text("0")
    await h.send_text("0")
    await h.tap("akey:text")
    calls = await h.send_text(key)
    dash_msg = next(c for c in calls if isinstance(c, SendMessage))
    scan_cb = next(
        btn.callback_data
        for row in dash_msg.reply_markup.inline_keyboard
        for btn in row
        if btn.callback_data and btn.callback_data.startswith("dashboard:scan:")
    )
    exam_id = int(scan_cb.split(":")[2])
    await h.tap(f"dashboard:pdf:{exam_id}")
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id)
        assert exam is not None
        return exam_id, exam.template_map_json, exam.sections_json


def test_phase2_quick_fix_toggle_typed_answer_and_delete():
    """🛠 Tuzatish: tap a wrong question, toggle it, type an answer, then delete."""

    async def _run():
        prev_ocr = settings.OCR_MODE
        settings.OCR_MODE = "mock"
        h = BotHarness(user_id=888006, full_name="Fix Teacher")
        try:
            exam_id, tm, sections = await _create_exam_with_pdf(
                h,
                title="Fix Exam",
                group="F-1",
                count=5,
                key="1A 2A 3A 4A 5A",
            )
            filled = {"1": "A", "2": "A", "3": "A", "4": "B", "5": "B"}
            clean = render_synthetic_sheet(
                exam_id, sections, tm, filled, "Mock Oquvchi", defects=[]
            )
            ok, buf = cv2.imencode(".jpg", clean)
            assert ok

            await h.tap(f"dashboard:scan:{exam_id}")
            calls = await h.send_photo(buf.tobytes())
            doc = next(c for c in calls if isinstance(c, SendDocument))
            assert "3/5" in doc.caption
            action_datas = [
                btn.callback_data
                for row in doc.reply_markup.inline_keyboard
                for btn in row
            ]
            sub_id = int(
                next(d for d in action_datas if d.startswith("sub:rename:")).split(":")[2]
            )
            assert f"sub:fixmenu:{sub_id}:0" in action_datas
            assert f"sub:delask:{sub_id}" in action_datas

            # Open the compact question grid: wrong questions come first.
            calls = await h.tap(f"sub:fixmenu:{sub_id}:0")
            menu = next(c for c in calls if isinstance(c, EditMessageText))
            assert "Tuzatish" in menu.text
            grid_datas = [
                btn.callback_data
                for row in menu.reply_markup.inline_keyboard
                for btn in row
            ]
            assert f"sub:q:{sub_id}:4" in grid_datas
            data = await h.get_data()
            assert data.get("active_exam_id") == exam_id

            # One question detail: shows the key and the toggle.
            calls = await h.tap(f"sub:q:{sub_id}:4")
            detail = next(c for c in calls if isinstance(c, EditMessageText))
            assert "4-savol" in detail.text
            assert "A" in detail.text
            detail_datas = [
                btn.callback_data
                for row in detail.reply_markup.inline_keyboard
                for btn in row
            ]
            assert f"sub:toggle:{sub_id}:4" in detail_datas

            # 1-tap ✅: score recalculates (3/5 -> 4/5) and the card refreshes.
            calls = await h.tap(f"sub:toggle:{sub_id}:4")
            refreshed = next(c for c in calls if isinstance(c, SendDocument))
            assert "4/5" in refreshed.caption
            async with async_session_factory() as session:
                sub = await get_submission(session, submission_id=sub_id)
                assert sub is not None
                assert sub.score == 4.0
                assert sub.percentage == 80.0
            data = await h.get_data()
            assert data.get("active_exam_id") == exam_id

            # Typed answer for the last wrong question -> 5/5.
            calls = await h.tap(f"sub:ans:{sub_id}:5")
            assert any(
                isinstance(c, SendMessage) and "5-savol" in c.text for c in calls
            )
            calls = await h.send_text("A")
            final_doc = next(c for c in calls if isinstance(c, SendDocument))
            assert "5/5" in final_doc.caption
            assert await h.get_state() is None
            data = await h.get_data()
            assert data.get("active_exam_id") == exam_id

            # Delete requires confirmation, then removes the row.
            calls = await h.tap(f"sub:delask:{sub_id}")
            ask = next(c for c in calls if isinstance(c, EditMessageText))
            assert "o'chirasizmi" in ask.text
            ask_datas = [
                btn.callback_data
                for row in ask.reply_markup.inline_keyboard
                for btn in row
            ]
            assert f"sub:delok:{sub_id}" in ask_datas

            calls = await h.tap(f"sub:delok:{sub_id}")
            assert any(
                isinstance(c, EditMessageText) and "o'chirildi" in c.text
                for c in calls
            )
            async with async_session_factory() as session:
                assert await get_submission(session, submission_id=sub_id) is None
        finally:
            settings.OCR_MODE = prev_ocr
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


def test_phase2_album_progress_summary_and_review_queue(monkeypatch):
    """Albums show live progress, a batch summary card and a review queue."""
    from app.bot.handlers import scan as scan_mod

    def _texts(harness: BotHarness) -> list[str]:
        return [
            c.text
            for c in harness.session.calls
            if isinstance(c, (SendMessage, EditMessageText)) and c.text
        ]

    async def _run():
        prev_ocr = settings.OCR_MODE
        settings.OCR_MODE = "mock"
        monkeypatch.setattr(scan_mod, "_MEDIA_GROUP_FLUSH_DELAY", 0.01)
        h = BotHarness(user_id=888007, full_name="Album Teacher")
        try:
            exam_id, tm, sections = await _create_exam_with_pdf(
                h,
                title="Album Exam",
                group="A-1",
                count=5,
                key="1A 2A 3A 4A 5A",
            )
            clean = render_synthetic_sheet(
                exam_id, sections, tm, {"1": "A"}, "Mock Oquvchi", defects=[]
            )
            ok, buf = cv2.imencode(".jpg", clean)
            assert ok

            await h.tap(f"dashboard:scan:{exam_id}")
            await h.send_album(buf.tobytes(), count=2)
            # Wait for the buffered media-group flush + processing.
            for _ in range(80):
                await asyncio.sleep(0.05)
                if any("Albom yakunlandi" in t for t in _texts(h)):
                    break

            progress = [
                c.text
                for c in h.session.calls
                if isinstance(c, SendMessage)
                and "Tekshirilmoqda" in (c.text or "")
            ]
            assert progress, "album progress message was not sent"
            assert "0/2" in progress[0]

            # Batch summary card: count, average, top-3 and a review shortcut.
            summary_call = next(
                c
                for c in h.session.calls
                if isinstance(c, EditMessageText) and "Albom yakunlandi" in c.text
            )
            assert "Tekshirildi: <b>2</b>" in summary_call.text
            assert "O'rtacha:" in summary_call.text
            assert "Tekshirish kerak: <b>2</b>" in summary_call.text
            summary_datas = [
                btn.callback_data
                for row in summary_call.reply_markup.inline_keyboard
                for btn in row
            ]
            assert f"review:start:{exam_id}" in summary_datas

            # Dashboard exposes the review queue count.
            calls = await h.tap(f"dashboard:open:{exam_id}")
            dash = next(c for c in calls if isinstance(c, EditMessageText))
            dash_datas = [
                btn.callback_data
                for row in dash.reply_markup.inline_keyboard
                for btn in row
            ]
            assert f"review:start:{exam_id}" in dash_datas

            # Cycle through flagged submissions.
            calls = await h.tap(f"review:start:{exam_id}")
            first = next(c for c in calls if isinstance(c, SendDocument))
            assert "Tekshirish kerak</b> (1/2)" in first.caption
            nav_datas = [
                btn.callback_data
                for row in first.reply_markup.inline_keyboard
                for btn in row
            ]
            assert f"review:go:{exam_id}:1" in nav_datas
            sub_id = int(
                next(d for d in nav_datas if d.startswith("sub:fixmenu:")).split(":")[2]
            )
            assert sub_id > 0
            data = await h.get_data()
            assert data.get("active_exam_id") == exam_id

            calls = await h.tap(f"review:go:{exam_id}:1")
            second = next(c for c in calls if isinstance(c, SendDocument))
            assert "Tekshirish kerak</b> (2/2)" in second.caption

            calls = await h.tap(f"review:done:{exam_id}")
            assert any(
                isinstance(c, EditMessageText) and "Tekshiruv yakunlandi" in c.text
                for c in calls
            )
            data = await h.get_data()
            assert data.get("active_exam_id") == exam_id
        finally:
            settings.OCR_MODE = prev_ocr
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


def test_corrupt_and_dark_photos_do_not_crash_polling():
    """Phase 4 hardening: corrupt bytes get a friendly hint, dark photos are
    handled by the fallback pipeline, and the dispatcher stays alive."""

    async def _run():
        prev_ocr = settings.OCR_MODE
        settings.OCR_MODE = "mock"
        h = BotHarness(user_id=888007, full_name="Hardening Teacher")
        try:
            exam_id, tm, sections = await _create_exam_with_pdf(
                h,
                title="Hardening Exam",
                group="H-1",
                count=5,
                key="1A 2A 3A 4A 5A",
            )
            await h.tap(f"dashboard:scan:{exam_id}")

            # 1) Corrupt/non-image bytes -> Uzbek hint, no exception escapes.
            calls = await h.send_photo(b"this is not a jpeg image at all")
            assert any(
                isinstance(c, SendMessage) and "Varaq aniq o'qilmadi" in c.text
                for c in calls
            )

            # 2) Very dark photo -> fallback pipeline answers (never raises).
            dark = np.zeros((900, 700, 3), dtype=np.uint8)
            ok, buf = cv2.imencode(".jpg", dark)
            assert ok
            calls = await h.send_photo(buf.tobytes())
            assert any(
                isinstance(c, (SendMessage, SendDocument)) for c in calls
            )

            # 3) Dispatcher is still alive: a normal synthetic sheet scans fine.
            clean = render_synthetic_sheet(
                exam_id, sections, tm, {"1": "A"}, "Mock Oquvchi", defects=[]
            )
            ok, buf = cv2.imencode(".jpg", clean)
            assert ok
            calls = await h.send_photo(buf.tobytes())
            assert any(isinstance(c, SendDocument) for c in calls)
        finally:
            settings.OCR_MODE = prev_ocr
            await h.close()
            await engine.dispose()

    asyncio.run(_run())
