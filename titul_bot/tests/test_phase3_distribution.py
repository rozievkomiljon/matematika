"""Phase 3 tests: Group/Channel Linking, Visual PNG Leaderboard & Student Delivery.

Covers:
  1. 3-way group/channel linking: `/link_group` inside a group (auto-link &
     multi-group picker), forwarded channel message, `@channel_username` lookup,
     and numeric `-100...` chat ID entry + Dashboard status indicator.
  2. Visual PNG Leaderboard Poster rendering (`render_leaderboard_png`) —
     verifies valid non-empty PNG bytes, UTF-8 Uzbek rendering, overflow handling,
     1-tap `📤 Guruhga yuborish`, graceful `TelegramForbiddenError` fallback, and
     `📋 Guruh uchun nusxa` copy-to-chat delivery.
  3. Student deep-link onboarding (`/start join_<group_id>` exact + fuzzy match
     confirmation), invite link generation, confirmation prompt, throttled
     direct personal delivery (`📤 O'quvchilarga yuborish`) with annotated JPG
     attachment, `TelegramForbiddenError` resilience, and delivery summary report.
"""

from __future__ import annotations

import asyncio
import io
import os
import sys
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import pytest
from PIL import Image
from aiogram import Bot
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramForbiddenError
from aiogram.methods import (
    AnswerCallbackQuery,
    EditMessageText,
    GetChat,
    GetMe,
    SendDocument,
    SendMessage,
    SendPhoto,
)
from aiogram.types import (
    CallbackQuery,
    Chat,
    ChatFullInfo,
    Message,
    MessageOriginChannel,
    Update,
    User,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.bot.keyboards import batch_summary_keyboard, exam_dashboard_keyboard  # noqa: E402
from app.db.repository import (  # noqa: E402
    create_exam,
    create_group,
    create_submission,
    create_teacher,
    get_exam,
    get_group,
    get_linked_students_for_exam,
    resolve_exam_chat_id,
)
from app.db.session import Base, async_session_factory, engine, init_db  # noqa: E402
from app.services.export_service import (  # noqa: E402
    format_group_leaderboard_caption,
    format_student_personal_result,
    render_leaderboard_png,
)
from app.services.roster_matcher import match_submission_to_student  # noqa: E402
from tests.test_bot_handlers import (  # noqa: E402
    BotHarness,
    RecordingTelegramSession,
    _validate_telegram_html,
)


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


class Phase3TelegramSession(RecordingTelegramSession):
    """Extends RecordingTelegramSession with SendPhoto, GetMe, GetChat & blocked chats."""

    def __init__(self) -> None:
        super().__init__()
        self.blocked_chat_ids: set[int] = set()
        self.channel_lookup: dict[str, int] = {"@matematika_9a": -100777888999}

    async def make_request(self, bot: Bot, method, timeout: int | None = None):
        if isinstance(method, GetMe):
            self.calls.append(method)
            return User(
                id=999000,
                is_bot=True,
                first_name="TitulBot",
                username="titul_test_bot",
            )

        if isinstance(method, GetChat):
            self.calls.append(method)
            key = str(method.chat_id)
            cid = self.channel_lookup.get(key, -100999000111)
            return ChatFullInfo.model_construct(
                id=cid,
                type="channel",
                title="Matematika 9-A",
            )

        if isinstance(method, (SendPhoto, SendDocument, SendMessage)):
            target_id = int(method.chat_id)
            if target_id in self.blocked_chat_ids:
                self.calls.append(method)
                raise TelegramForbiddenError(
                    method=method, message="Forbidden: bot was blocked by the user"
                )

        if isinstance(method, SendPhoto):
            self.calls.append(method)
            _validate_telegram_html(method.caption)
            self._msg_seq += 1
            return Message(
                message_id=self._msg_seq,
                date=datetime.now(timezone.utc),
                chat=Chat(id=int(method.chat_id), type="private"),
                from_user=User(id=999000, is_bot=True, first_name="TitulBot"),
                caption=method.caption,
            )

        return await super().make_request(bot, method, timeout=timeout)


class Phase3Harness(BotHarness):
    """BotHarness backed by Phase3TelegramSession + group/forward/student helpers."""

    def __init__(self, user_id: int = 996001, full_name: str = "Phase3 Teacher"):
        super().__init__(user_id=user_id, full_name=full_name)
        self.session = Phase3TelegramSession()
        self.bot = Bot(
            token="123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11",
            session=self.session,
            default=DefaultBotProperties(parse_mode=ParseMode.HTML),
        )
        self.bot.download_file = AsyncMock(side_effect=self._fake_download)

    async def send_text_as(
        self,
        text: str,
        *,
        user_id: int | None = None,
        full_name: str = "Student",
        chat: Chat | None = None,
        forward_origin=None,
    ) -> list[object]:
        self._update_id += 1
        self._msg_id += 1
        before = len(self.session.calls)
        usr = (
            User(id=user_id, is_bot=False, first_name=full_name)
            if user_id is not None
            else self.user
        )
        target_chat = chat or (Chat(id=usr.id, type="private"))
        msg = Message(
            message_id=self._msg_id,
            date=datetime.now(timezone.utc),
            chat=target_chat,
            from_user=usr,
            text=text,
            forward_origin=forward_origin,
        )
        await self.dp.feed_update(
            self.bot, Update(update_id=self._update_id, message=msg)
        )
        return self.session.calls[before:]

    async def tap_as(
        self,
        data: str,
        *,
        user_id: int | None = None,
        full_name: str = "Student",
        chat: Chat | None = None,
    ) -> list[object]:
        self._update_id += 1
        self._cb_id += 1
        self._msg_id += 1
        before = len(self.session.calls)
        usr = (
            User(id=user_id, is_bot=False, first_name=full_name)
            if user_id is not None
            else self.user
        )
        target_chat = chat or Chat(id=usr.id, type="private")
        on_message = Message(
            message_id=self._msg_id,
            date=datetime.now(timezone.utc),
            chat=target_chat,
            from_user=User(id=999000, is_bot=True, first_name="TitulBot"),
            text="placeholder",
        )
        cb = CallbackQuery(
            id=f"cb_{self._cb_id}",
            from_user=usr,
            chat_instance=str(target_chat.id),
            data=data,
            message=on_message,
        )
        await self.dp.feed_update(
            self.bot, Update(update_id=self._update_id, callback_query=cb)
        )
        new_calls = self.session.calls[before:]
        assert any(isinstance(c, AnswerCallbackQuery) for c in new_calls)
        return new_calls


# ---------------------------------------------------------------------------
# 1. Visual PNG Leaderboard Rendering & Keyboards
# ---------------------------------------------------------------------------


def test_render_leaderboard_png_and_captions(tmp_path):
    """PNG poster returns valid non-empty PNG bytes with Uzbek UTF-8 text & handles overflow."""
    from types import SimpleNamespace

    exam = SimpleNamespace(
        id=10,
        title="9-sinf Algebra & O'lchov",
        group_name="9-A (G'oliblar)",
        answer_key_json={"closed": {"1": "A", "2": "B"}, "open": {}},
    )
    subs = [
        SimpleNamespace(
            id=i,
            student_name=f"O'quvchi G'ulomov #{i}",
            variant="1" if i % 2 else "2",
            score=float(20 - (i % 10)),
            total=20.0,
            percentage=float((20 - (i % 10)) * 5),
            answers_json={"closed": {"1": "A", "2": "B"}, "open": {}, "wrong": ["2"] if i > 1 else []},
            anomalies_json=[],
        )
        for i in range(1, 29)  # 28 students -> tests overflow footer too
    ]

    out_png = tmp_path / "leaderboard.png"
    png_bytes = render_leaderboard_png(exam, subs, output_path=out_png)
    assert out_png.exists()
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png_bytes) > 10_000

    with Image.open(io.BytesIO(png_bytes)) as im:
        assert im.format == "PNG"
        assert im.width == 1080
        assert im.height > 800

    caption = format_group_leaderboard_caption(exam, subs)
    assert "9-sinf Algebra &amp; O&#x27;lchov" in caption
    assert "🥇" in caption and "🥈" in caption and "🥉" in caption
    assert "O'rtacha:" in caption
    assert "Eng yuqori:" in caption
    assert len(caption) <= 1020
    _validate_telegram_html(caption)

    personal = format_student_personal_result(exam, subs[1], rank=2, total_students=28)
    assert "O'rin: <b>2/28</b>" in personal
    assert "Variant: <b>2</b>" in personal
    assert "Xato savollar: 2 (1 ta)" in personal

    # Verify Phase 3 publishing buttons exist on both Dashboard and Batch Summary
    dash_datas = [
        b.callback_data
        for row in exam_dashboard_keyboard(10, webapp_url="").inline_keyboard
        for b in row
        if b.callback_data
    ]
    assert "publish:group:10" in dash_datas
    assert "publish:copy:10" in dash_datas
    assert "publish:students:10" in dash_datas

    batch_datas = [
        b.callback_data
        for row in batch_summary_keyboard(10, 2).inline_keyboard
        for b in row
        if b.callback_data
    ]
    assert "publish:group:10" in batch_datas
    assert "publish:copy:10" in batch_datas
    assert "publish:students:10" in batch_datas


# ---------------------------------------------------------------------------
# 2. 3-Way Group/Channel Linking + Publishing + Copy-to-Chat Fallback
# ---------------------------------------------------------------------------


def test_three_way_group_linking_and_leaderboard_publishing():
    """Tests /link_group, forwarded channel msg, @username, -100 ID, publish & copy."""

    async def _run():
        h = Phase3Harness(user_id=996001, full_name="Link Teacher")
        try:
            async with async_session_factory() as session:
                teacher = await create_teacher(
                    session, telegram_id=996001, full_name="Link Teacher"
                )
                g1 = await create_group(
                    session,
                    teacher_id=teacher.id,
                    name="9-A",
                    roster=["Karimov Alisher", "Valiyev Bobur"],
                )
                exam = await create_exam(
                    session,
                    teacher_id=teacher.id,
                    title="Trigonometriya",
                    group_id=g1.id,
                    group_name="9-A",
                    answer_key_json={"closed": {"1": "A", "2": "B"}, "open": {}},
                )
                await create_submission(
                    session,
                    exam_id=exam.id,
                    student_name="Karimov Alisher",
                    raw_ocr_name="Karimov Alisher",
                    variant="1",
                    score=2.0,
                    total=2.0,
                    answers_json={"closed": {"1": "A", "2": "B"}, "open": {}, "wrong": []},
                )
                await session.commit()
                g1_id, exam_id = g1.id, exam.id

            # Before linking: tapping publish:group prompts to link or copy
            calls = await h.tap(f"publish:group:{exam_id}")
            assert any(
                isinstance(c, (EditMessageText, SendMessage))
                and "Telegram guruh ulanmagan" in c.text
                for c in calls
            )

            # Copy-to-chat works even when no group is linked!
            calls = await h.tap(f"publish:copy:{exam_id}")
            copy_photo = next(c for c in calls if isinstance(c, SendPhoto))
            assert int(copy_photo.chat_id) == 996001
            assert copy_photo.photo.data.startswith(b"\x89PNG\r\n\x1a\n")
            assert "Karimov Alisher" in copy_photo.caption

            # Way 1: /link_group inside a Telegram supergroup (auto-links single group)
            tg_group = Chat(id=-100111222333, type="supergroup", title="9-A Matematika")
            calls = await h.send_text_as("/link_group", user_id=996001, chat=tg_group)
            assert any(
                isinstance(c, SendMessage) and "9-A" in c.text and "ulandi" in c.text
                for c in calls
            )
            async with async_session_factory() as session:
                assert await resolve_exam_chat_id(session, exam_id=exam_id) == -100111222333

            # Exam Dashboard shows linked status
            calls = await h.tap(f"dashboard:open:{exam_id}")
            dash = next(c for c in calls if isinstance(c, EditMessageText))
            assert "Telegram guruh: ✅ Ulangan" in dash.text

            # Way 2: Forward a message from a channel to link via group:linkchat
            await h.tap(f"group:linkchat:{g1_id}")
            fwd_origin = MessageOriginChannel(
                date=datetime.now(timezone.utc),
                chat=Chat(id=-100444555666, type="channel", title="9-A Kanal"),
                message_id=12,
            )
            calls = await h.send_text_as(
                "Kanal xabari", user_id=996001, forward_origin=fwd_origin
            )
            assert any(
                isinstance(c, SendMessage) and "-100444555666" in c.text
                for c in calls
            )
            async with async_session_factory() as session:
                grp = await get_group(session, group_id=g1_id)
                assert grp.telegram_chat_id == -100444555666

            # Way 3a: Enter @channel_username
            await h.tap(f"exam:linkchat:{exam_id}")
            calls = await h.send_text("@matematika_9a")
            assert any(
                isinstance(c, SendMessage) and "-100777888999" in c.text
                for c in calls
            )
            async with async_session_factory() as session:
                assert await resolve_exam_chat_id(session, exam_id=exam_id) == -100777888999

            # Way 3b: Enter numeric -100... chat ID directly
            await h.tap(f"exam:linkchat:{exam_id}")
            await h.send_text("-100888999000")
            async with async_session_factory() as session:
                assert await resolve_exam_chat_id(session, exam_id=exam_id) == -100888999000

            # 1-tap publish:group sends PNG leaderboard to linked chat -100888999000!
            calls = await h.tap(f"publish:group:{exam_id}")
            pub_photo = next(c for c in calls if isinstance(c, SendPhoto))
            assert int(pub_photo.chat_id) == -100888999000
            assert pub_photo.photo.data.startswith(b"\x89PNG\r\n\x1a\n")
            assert "Trigonometriya" in pub_photo.caption

            # Permission error (bot not admin / kicked) returns friendly Uzbek hint
            h.session.blocked_chat_ids.add(-100888999000)
            calls = await h.tap(f"publish:group:{exam_id}")
            assert any(
                isinstance(c, SendMessage)
                and "Guruhga yuborib bo'lmadi" in c.text
                and "admin" in c.text
                for c in calls
            )
        finally:
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. Student Deep-Link Onboarding + Throttled Personal Delivery + Blocked Handling
# ---------------------------------------------------------------------------


def test_student_deep_link_registration_and_throttled_delivery(tmp_path, monkeypatch):
    """Students register via ?start=join_<group_id>, teacher delivers results with
    throttling (0.06s) and TelegramForbiddenError resilience."""
    from app.bot.handlers import exam as exam_mod

    sleep_calls: list[float] = []

    async def _record_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    monkeypatch.setattr(exam_mod.asyncio, "sleep", _record_sleep)

    async def _run():
        h = Phase3Harness(user_id=996002, full_name="Delivery Teacher")
        try:
            # Create annotated JPGs on disk for submissions
            jpg1 = tmp_path / "1.jpg"
            jpg2 = tmp_path / "2.jpg"
            jpg3 = tmp_path / "3.jpg"
            for p in (jpg1, jpg2, jpg3):
                Image.new("RGB", (200, 280), color="white").save(str(p), format="JPEG")

            async with async_session_factory() as session:
                teacher = await create_teacher(
                    session, telegram_id=996002, full_name="Delivery Teacher"
                )
                group = await create_group(
                    session,
                    teacher_id=teacher.id,
                    name="10-B",
                    roster=[
                        "Karimov Alisher",
                        "Valiyev Bobur",
                        "Toshmatov Jasur",
                        "Olimov Sardor",
                    ],
                )
                exam = await create_exam(
                    session,
                    teacher_id=teacher.id,
                    title="Geometriya Yakuniy",
                    group_id=group.id,
                    group_name="10-B",
                    answer_key_json={"closed": {"1": "A", "2": "B", "3": "C"}, "open": {}},
                )
                await create_submission(
                    session,
                    exam_id=exam.id,
                    student_name="Karimov Alisher",
                    raw_ocr_name="Karimov Alisher",
                    variant="1",
                    score=3.0,
                    total=3.0,
                    answers_json={"closed": {"1": "A", "2": "B", "3": "C"}, "open": {}, "wrong": []},
                    annotated_image_path=str(jpg1),
                    renamed_filename="3_3 - Karimov_Alisher.jpg",
                )
                await create_submission(
                    session,
                    exam_id=exam.id,
                    student_name="Valiyev Bobur",
                    raw_ocr_name="Valiyev Bobur",
                    variant="2",
                    score=2.0,
                    total=3.0,
                    answers_json={"closed": {"1": "A", "2": "B", "3": "A"}, "open": {}, "wrong": ["3"]},
                    annotated_image_path=str(jpg2),
                    renamed_filename="2_3 - Valiyev_Bobur.jpg",
                )
                await create_submission(
                    session,
                    exam_id=exam.id,
                    student_name="Toshmatov Jasur",
                    raw_ocr_name="Toshmatov Jasur",
                    variant="1",
                    score=1.0,
                    total=3.0,
                    answers_json={"closed": {"1": "A", "2": "D", "3": "D"}, "open": {}, "wrong": ["2", "3"]},
                    annotated_image_path=str(jpg3),
                    renamed_filename="1_3 - Toshmatov_Jasur.jpg",
                )
                await create_submission(
                    session,
                    exam_id=exam.id,
                    student_name="Olimov Sardor",  # Unlinked student
                    raw_ocr_name="Olimov Sardor",
                    variant="1",
                    score=1.0,
                    total=3.0,
                    answers_json={"closed": {"1": "A", "2": "C", "3": "D"}, "open": {}, "wrong": ["2", "3"]},
                )
                await session.commit()
                group_id, exam_id = group.id, exam.id

            # 1) Teacher generates deep-link invite URL
            calls = await h.tap(f"group:invite:{group_id}")
            invite_msg = next(c for c in calls if isinstance(c, SendMessage))
            assert f"https://t.me/titul_test_bot?start=join_{group_id}" in invite_msg.text

            # 2) Student 1 (500001) joins via deep link with exact roster name
            calls = await h.send_text_as(
                f"/start join_{group_id}", user_id=500001, full_name="Alisher"
            )
            assert any(
                isinstance(c, SendMessage) and "10-B" in c.text for c in calls
            )
            calls = await h.send_text_as(
                "Karimov Alisher", user_id=500001, full_name="Alisher"
            )
            assert any(
                isinstance(c, SendMessage) and "Karimov Alisher" in c.text and "ulandingiz" in c.text
                for c in calls
            )

            # 3) Student 2 (500002) joins with a minor typo -> fuzzy-match confirm button
            await h.send_text_as(
                f"/start join_{group_id}", user_id=500002, full_name="Bobur"
            )
            calls = await h.send_text_as(
                "Valiyew Bobr", user_id=500002, full_name="Bobur"
            )
            confirm_msg = next(c for c in calls if isinstance(c, SendMessage))
            pick_btn = confirm_msg.reply_markup.inline_keyboard[0][0]
            assert "Valiyev Bobur" in pick_btn.text
            calls = await h.tap_as(pick_btn.callback_data, user_id=500002, full_name="Bobur")
            assert any(
                isinstance(c, (EditMessageText, SendMessage))
                and "Valiyev Bobur" in c.text
                for c in calls
            )

            # 4) Student 3 (500003) joins, then blocks the bot before delivery
            await h.send_text_as(
                f"/start join_{group_id}", user_id=500003, full_name="Jasur"
            )
            await h.send_text_as(
                "Toshmatov Jasur", user_id=500003, full_name="Jasur"
            )
            h.session.blocked_chat_ids.add(500003)

            async with async_session_factory() as session:
                linked = await get_linked_students_for_exam(session, exam_id=exam_id)
                assert len(linked) == 3
                assert match_submission_to_student("Valiyev Bobur", linked).telegram_user_id == 500002

            # 5) Teacher taps "📤 O'quvchilarga yuborish" -> confirmation shows 3 linked
            calls = await h.tap(f"publish:students:{exam_id}")
            conf = next(c for c in calls if isinstance(c, EditMessageText))
            assert "<b>3</b> ta o'quvchi ulangan" in conf.text
            assert "<b>1</b> ta o'quvchi hali ulanmagan" in conf.text

            # 6) Confirm delivery -> throttled sends + blocked handling + report
            calls = await h.tap(f"publish:students_go:{exam_id}")

            # Verify Student 1 (500001) & Student 2 (500002) got their personal annotated JPGs
            sent_docs = [c for c in calls if isinstance(c, SendDocument)]
            by_chat = {int(c.chat_id): c for c in sent_docs}
            assert 500001 in by_chat
            assert "3/3" in by_chat[500001].caption
            assert "O'rin: <b>1/4</b>" in by_chat[500001].caption
            assert "Barcha javoblar to'g'ri" in by_chat[500001].caption

            assert 500002 in by_chat
            assert "2/3" in by_chat[500002].caption
            assert "O'rin: <b>2/4</b>" in by_chat[500002].caption
            assert "Xato savollar: 3" in by_chat[500002].caption

            # Verify throttling sleep(0.06) was called for every attempted linked delivery
            assert len(sleep_calls) == 3
            assert all(abs(d - 0.06) < 1e-6 for d in sleep_calls)

            # Verify exact delivery summary report
            report_call = next(
                c
                for c in calls
                if isinstance(c, (EditMessageText, SendMessage))
                and c.text
                and "Yuborildi:" in c.text
            )
            assert "✅ Yuborildi: 2 ta | ⚠️ Ulanmagan: 1 ta | 🚫 Bloklagan: 1 ta" in report_call.text
        finally:
            await h.close()
            await engine.dispose()

    asyncio.run(_run())
