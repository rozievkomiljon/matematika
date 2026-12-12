"""Phase 4 — Telegram bot handlers: exam creation, answer key, dashboard.

All user-facing text is in Uzbek Latin. Handlers are written to be
importable without a live bot token (they only reference aiogram types
and the service/repository layer).
"""

from __future__ import annotations

import html
import io
import json
import os
import re
from typing import Any

from aiogram import F, Router
from aiogram.filters import CommandStart, Command
from aiogram.fsm.context import FSMContext
from aiogram.types import (
    CallbackQuery,
    FSInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from app.bot.keyboards import (
    MAIN_MENU_KEYBOARD,
    CANCEL_KEYBOARD,
    exam_presets_keyboard,
    answer_key_method_keyboard,
    exam_dashboard_keyboard,
    exam_analytics_keyboard,
    regrade_offer_keyboard,
    back_to_exam_keyboard,
    groups_list_keyboard,
    group_detail_keyboard,
    exam_group_picker_keyboard,
)
from app.bot.states import ExamCreation, GroupManagement
from app.config import settings
from app.db.session import async_session_factory
from app.db.repository import (
    create_teacher,
    get_teacher,
    create_exam,
    get_exam,
    get_exams_by_teacher,
    rename_exam,
    regrade_exam_submissions,
    create_group,
    get_group,
    list_groups,
    rename_group,
    update_group_roster,
    delete_group,
    get_exams_by_group,
    get_submissions_by_exam,
    get_review_queue,
)
from app.services.sheet_generator import generate_exam_sheet

router = Router(name="exam")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _safe_filename(value: str, fallback: str = "file") -> str:
    """Sanitize a string for safe filesystem and Telegram document filenames."""
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", (value or "").strip()).strip("_")
    return cleaned or fallback


async def _safe_edit_or_send(
    callback: CallbackQuery,
    text: str,
    reply_markup: InlineKeyboardMarkup | None = None,
) -> None:
    """Edit callback message when accessible, otherwise send a new message."""
    msg = callback.message
    if msg is not None and hasattr(msg, "edit_text"):
        try:
            await msg.edit_text(text, reply_markup=reply_markup)
            return
        except Exception:  # noqa: BLE001 - fallback when message is inaccessible/unchanged
            pass
    if msg is not None and hasattr(msg, "answer"):
        await msg.answer(text, reply_markup=reply_markup)


@router.message(Command("cancel"))
@router.message(F.text == "❌ Bekor qilish")
async def global_cancel(message: Message, state: FSMContext) -> None:
    """Cancel any active FSM flow and return to the main menu."""
    await state.clear()
    await message.answer("Bekor qilindi.", reply_markup=MAIN_MENU_KEYBOARD)


@router.callback_query(F.data == "exam:cancel")
async def cb_exam_cancel(callback: CallbackQuery, state: FSMContext) -> None:
    """Cancel exam creation via inline button from any step."""
    await state.clear()
    if callback.message is not None:
        if hasattr(callback.message, "edit_reply_markup"):
            try:
                await callback.message.edit_reply_markup(reply_markup=None)
            except Exception:  # noqa: BLE001
                pass
        if hasattr(callback.message, "answer"):
            await callback.message.answer("Bekor qilindi.", reply_markup=MAIN_MENU_KEYBOARD)
    await callback.answer()

async def _ensure_teacher(telegram_id: int, full_name: str) -> Any:
    """Upsert a teacher record from a Telegram user."""
    async with async_session_factory() as session:
        teacher = await get_teacher(session, telegram_id=telegram_id)
        if teacher is None:
            teacher = await create_teacher(
                session, telegram_id=telegram_id, full_name=full_name
            )
            await session.commit()
        return teacher


def _preset_sections(preset: str) -> list[dict[str, Any]]:
    """Return sections_json for a built-in preset."""
    if preset == "milliy_sertifikat":
        return [
            {"type": "mcq_4", "start": 1, "end": 32},
            {"type": "mcq_6", "start": 33, "end": 35},
            {"type": "open_ab", "start": 36, "end": 45},
        ]
    if preset == "dtm_30":
        return [{"type": "mcq_4", "start": 1, "end": 30}]
    return []


def _parse_answer_key_text(text: str) -> dict[str, Any]:
    """Parse a teacher's answer-key text into answer_key_json.

    Supports formats like:
      * ``1A 2B 3C ...`` (closed answers)
      * ``36a: 1/2, 36b: 2√2`` (open answers)
      * Mixed with commas, newlines, semicolons
    Returns ``{"closed": {...}, "open": {...}}``.
    """
    closed: dict[str, str] = {}
    open_: dict[str, str] = {}

    # Normalize separators: commas, semicolons, newlines -> spaces
    normalized = re.sub(r"[,;\n]+", " ", text)
    tokens = normalized.split()

    i = 0
    while i < len(tokens):
        tok = tokens[i].strip()
        if not tok:
            i += 1
            continue

        # Case: "36a: 1/2" or "36a:1/2"
        if ":" in tok:
            q_part, _, val_part = tok.partition(":")
            q_part = q_part.strip()
            val_part = val_part.strip()
            if val_part:
                _store(q_part, val_part, closed, open_)
                i += 1
                continue
            # Colon at end: value is next token
            if i + 1 < len(tokens):
                val_part = tokens[i + 1].strip()
                _store(q_part, val_part, closed, open_)
                i += 2
                continue
            i += 1
            continue

        # Case: "1A" -> question 1, answer A
        m = re.match(r"^(\d+)([A-Fa-f])$", tok)
        if m:
            closed[m.group(1)] = m.group(2).upper()
            i += 1
            continue

        # Case: "1" followed by "A"
        m2 = re.match(r"^(\d+)$", tok)
        if m2 and i + 1 < len(tokens):
            nxt = tokens[i + 1].strip()
            m3 = re.match(r"^([A-Fa-f])$", nxt)
            if m3:
                closed[m2.group(1)] = m3.group(1).upper()
                i += 2
                continue

        i += 1

    return {"closed": closed, "open": open_}


def _store(
    q: str,
    val: str,
    closed: dict[str, str],
    open_: dict[str, str],
) -> None:
    """Store a parsed answer into closed or open based on question id and value."""
    m = re.match(r"^(\d+)([ab])$", q, re.IGNORECASE)
    if m:
        open_[f"{m.group(1)}{m.group(2).lower()}"] = val
    elif re.match(r"^\d+$", q) and not re.match(r"^[A-Fa-f]$", val):
        open_[q] = val
    else:
        closed[q] = val.upper()


# ---------------------------------------------------------------------------
# /start and main menu
# ---------------------------------------------------------------------------


@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    await _ensure_teacher(message.from_user.id, message.from_user.full_name or "")
    await message.answer(
        "Assalomu alaykum! Titul Varaq skaner botiga xush kelibsiz.\n"
        "Quyidagilardan birini tanlang:",
        reply_markup=MAIN_MENU_KEYBOARD,
    )


async def _show_exams_list(
    target: Message | CallbackQuery,
    telegram_id: int,
    full_name: str,
    *,
    edit: bool = False,
) -> None:
    await _ensure_teacher(telegram_id, full_name)
    async with async_session_factory() as session:
        teacher = await get_teacher(session, telegram_id=telegram_id)
        exams = (
            await get_exams_by_teacher(session, teacher_id=teacher.id)
            if teacher
            else []
        )

    if not exams:
        text = "Sizda hali imtihon yo'q. ➕ Yangi imtihon bosing."
        if edit and isinstance(target, CallbackQuery):
            await _safe_edit_or_send(target, text, reply_markup=None)
        elif isinstance(target, CallbackQuery) and target.message is not None:
            await target.message.answer(text, reply_markup=MAIN_MENU_KEYBOARD)
        elif isinstance(target, Message):
            await target.answer(text, reply_markup=MAIN_MENU_KEYBOARD)
        return

    lines = ["📂 <b>Sizning imtihonlaringiz:</b>"]
    buttons = []
    for ex in exams:
        title_esc = html.escape(ex.title)
        group_esc = html.escape(ex.group_name or "—")
        lines.append(f"• {title_esc} (guruh: {group_esc})")
        buttons.append(
            [InlineKeyboardButton(text=ex.title, callback_data=f"dashboard:open:{ex.id}")]
        )
    buttons.append([InlineKeyboardButton(text="⬅️ Asosiy menyu", callback_data="menu:main")])
    kb = InlineKeyboardMarkup(inline_keyboard=buttons)
    text = "\n".join(lines)
    if edit and isinstance(target, CallbackQuery):
        await _safe_edit_or_send(target, text, reply_markup=kb)
    elif isinstance(target, CallbackQuery) and target.message is not None:
        await target.message.answer(text, reply_markup=kb)
    elif isinstance(target, Message):
        await target.answer(text, reply_markup=kb)


@router.message(F.text == "📂 Mening imtihonlarim")
async def my_exams(message: Message, state: FSMContext) -> None:
    await state.clear()
    await _show_exams_list(
        message, message.from_user.id, message.from_user.full_name or ""
    )


@router.callback_query(F.data == "exam:list")
async def cb_exam_list(callback: CallbackQuery, state: FSMContext) -> None:
    await state.clear()
    await _show_exams_list(
        callback,
        callback.from_user.id,
        callback.from_user.full_name or "",
        edit=True,
    )
    await callback.answer()


@router.callback_query(F.data == "menu:main")
async def cb_main_menu(callback: CallbackQuery, state: FSMContext) -> None:
    await state.clear()
    await callback.message.answer(
        "Asosiy menyu:",
        reply_markup=MAIN_MENU_KEYBOARD,
    )
    await callback.answer()


# ---------------------------------------------------------------------------
# Persistent Student Groups (👥 Mening guruhlarim)
# ---------------------------------------------------------------------------


async def _show_groups_list(target: Message | CallbackQuery, telegram_id: int, full_name: str, *, edit: bool = False) -> None:
    teacher = await _ensure_teacher(telegram_id, full_name)
    async with async_session_factory() as session:
        groups = await list_groups(session, teacher_id=teacher.id)

    if groups:
        text = "👥 <b>Sizning guruhlaringiz:</b>\nGuruhni tanlang yoki yangi guruh yarating."
    else:
        text = "👥 Sizda hali saqlangan guruhlar yo'q. <b>➕ Yangi guruh</b> tugmasini bosing."

    kb = groups_list_keyboard(groups)
    if edit and isinstance(target, CallbackQuery):
        await _safe_edit_or_send(target, text, reply_markup=kb)
    elif isinstance(target, CallbackQuery) and target.message is not None:
        await target.message.answer(text, reply_markup=kb)
    elif isinstance(target, Message):
        await target.answer(text, reply_markup=kb)


async def _show_group_detail(target: Message | CallbackQuery, group_id: int, *, edit: bool = False) -> None:
    async with async_session_factory() as session:
        group = await get_group(session, group_id=group_id)
        if not group:
            msg = "❌ Guruh topilmadi."
            if isinstance(target, CallbackQuery):
                await target.answer(msg)
            else:
                await target.answer(msg, reply_markup=MAIN_MENU_KEYBOARD)
            return
        linked_exams = await get_exams_by_group(session, group_id=group_id)

    roster_count = len(group.roster_json or [])
    text = (
        f"👥 <b>Guruh: {html.escape(group.name)}</b>\n"
        f"👤 O'quvchilar soni: <b>{roster_count}</b> ta\n"
        f"📋 Bog'langan imtihonlar: <b>{len(linked_exams)}</b> ta"
    )
    kb = group_detail_keyboard(group.id)
    if edit and isinstance(target, CallbackQuery):
        await _safe_edit_or_send(target, text, reply_markup=kb)
    elif isinstance(target, CallbackQuery) and target.message is not None:
        await target.message.answer(text, reply_markup=kb)
    elif isinstance(target, Message):
        await target.answer(text, reply_markup=kb)


@router.message(F.text == "👥 Mening guruhlarim")
async def my_groups(message: Message, state: FSMContext) -> None:
    await state.clear()
    await _show_groups_list(
        message, message.from_user.id, message.from_user.full_name or ""
    )


@router.callback_query(F.data == "group:list")
async def cb_group_list(callback: CallbackQuery, state: FSMContext) -> None:
    await state.clear()
    await _show_groups_list(
        callback,
        callback.from_user.id,
        callback.from_user.full_name or "",
        edit=True,
    )
    await callback.answer()


@router.callback_query(F.data == "group:new")
async def cb_group_new(callback: CallbackQuery, state: FSMContext) -> None:
    await state.set_state(GroupManagement.waiting_for_group_name)
    await callback.message.answer(
        "Yangi guruh nomini kiriting (masalan: <i>9-A</i>):",
        reply_markup=CANCEL_KEYBOARD,
    )
    await callback.answer()


@router.message(GroupManagement.waiting_for_group_name)
async def process_new_group_name(message: Message, state: FSMContext) -> None:
    name = (message.text or "").strip()
    if name == "❌ Bekor qilish":
        await state.clear()
        await message.answer("Bekor qilindi.", reply_markup=MAIN_MENU_KEYBOARD)
        return
    if not name:
        await message.answer("Iltimos, guruh nomini kiriting:")
        return

    teacher = await _ensure_teacher(
        message.from_user.id, message.from_user.full_name or ""
    )
    async with async_session_factory() as session:
        group = await create_group(session, teacher_id=teacher.id, name=name)
        await session.commit()
        group_id = group.id

    await state.clear()
    await message.answer(
        f"✅ Guruh yaratildi: <b>{html.escape(name)}</b>", reply_markup=MAIN_MENU_KEYBOARD
    )
    await _show_group_detail(message, group_id)


@router.callback_query(F.data.startswith("group:open:"))
async def cb_group_open(callback: CallbackQuery, state: FSMContext) -> None:
    await state.clear()
    group_id = int(callback.data.split(":")[2])
    await _show_group_detail(callback, group_id, edit=True)
    await callback.answer()


@router.callback_query(F.data.startswith("group:rename:"))
async def cb_group_rename(callback: CallbackQuery, state: FSMContext) -> None:
    group_id = int(callback.data.split(":")[2])
    await state.set_state(GroupManagement.waiting_for_new_group_name)
    await state.update_data(manage_group_id=group_id)
    await callback.message.answer(
        "Guruhning yangi nomini kiriting:", reply_markup=CANCEL_KEYBOARD
    )
    await callback.answer()


@router.message(GroupManagement.waiting_for_new_group_name)
async def process_rename_group(message: Message, state: FSMContext) -> None:
    new_name = (message.text or "").strip()
    if new_name == "❌ Bekor qilish":
        await state.clear()
        await message.answer("Bekor qilindi.", reply_markup=MAIN_MENU_KEYBOARD)
        return
    if not new_name:
        await message.answer("Iltimos, guruh nomini kiriting:")
        return

    data = await state.get_data()
    group_id = int(data["manage_group_id"])
    async with async_session_factory() as session:
        group = await rename_group(session, group_id=group_id, new_name=new_name)
        await session.commit()

    await state.clear()
    if not group:
        await message.answer("❌ Guruh topilmadi.", reply_markup=MAIN_MENU_KEYBOARD)
        return

    await message.answer(
        f"✅ Guruh nomi yangilandi: <b>{html.escape(group.name)}</b>",
        reply_markup=MAIN_MENU_KEYBOARD,
    )
    await _show_group_detail(message, group_id)


@router.callback_query(F.data.startswith("group:roster:"))
async def cb_group_roster(callback: CallbackQuery, state: FSMContext) -> None:
    group_id = int(callback.data.split(":")[2])
    async with async_session_factory() as session:
        group = await get_group(session, group_id=group_id)
    if not group:
        await callback.answer("❌ Guruh topilmadi.")
        return
    preview = (
        "\n".join(f"• {html.escape(str(n))}" for n in (group.roster_json or [])[:15])
        or "— bo'sh —"
    )
    await state.set_state(GroupManagement.waiting_for_group_roster)
    await state.update_data(manage_group_id=group_id)
    await callback.message.answer(
        f"📝 <b>{html.escape(group.name)} — O'quvchilar ro'yxati</b>\n\n"
        f"Hozirgi ro'yxat:\n{preview}\n\n"
        "Yangi ro'yxatni har bir ismni alohida qatorda yuboring yoki "
        "<code>.txt</code>/<code>.csv</code>/<code>.xlsx</code> fayl tashlang:",
        reply_markup=CANCEL_KEYBOARD,
    )
    await callback.answer()


@router.message(GroupManagement.waiting_for_group_roster)
async def process_group_roster(
    message: Message, state: FSMContext, bot: Any = None
) -> None:
    data = await state.get_data()
    group_id = int(data["manage_group_id"])
    bot = bot or getattr(message, "bot", None)

    raw_text = ""
    if message.document and bot is not None:
        file_info = await bot.get_file(message.document.file_id)
        file_bytes = await bot.download_file(file_info.file_path)
        try:
            raw_text = _extract_roster_text(
                message.document.file_name, file_bytes.read()
            )
        except ValueError as exc:
            await message.answer(f"❌ {html.escape(str(exc))}")
            return
    elif message.text:
        if message.text.strip() == "❌ Bekor qilish":
            await state.clear()
            await message.answer("Bekor qilindi.", reply_markup=MAIN_MENU_KEYBOARD)
            return
        raw_text = message.text

    roster = _parse_roster_text(raw_text)
    if not roster:
        await message.answer("Ro'yxat bo'sh. Kamida bitta ism-familiya kiriting:")
        return

    async with async_session_factory() as session:
        group = await update_group_roster(session, group_id=group_id, roster=roster)
        await session.commit()

    await state.clear()
    if not group:
        await message.answer("❌ Guruh topilmadi.", reply_markup=MAIN_MENU_KEYBOARD)
        return

    await message.answer(
        f"✅ Guruh ro'yxati yangilandi: <b>{len(roster)}</b> ta o'quvchi.",
        reply_markup=MAIN_MENU_KEYBOARD,
    )
    await _show_group_detail(message, group_id)


@router.callback_query(F.data.startswith("group:stats:"))
async def cb_group_stats(callback: CallbackQuery) -> None:
    group_id = int(callback.data.split(":")[2])
    async with async_session_factory() as session:
        group = await get_group(session, group_id=group_id)
        if not group:
            await callback.answer("❌ Guruh topilmadi.")
            return
        exams = await get_exams_by_group(session, group_id=group_id)
        subs_by_exam = {
            ex.id: await get_submissions_by_exam(session, exam_id=ex.id)
            for ex in exams
        }

    from app.services.export_service import format_group_statistics

    text = format_group_statistics(group, exams, subs_by_exam)
    await _safe_edit_or_send(
        callback,
        text,
        reply_markup=group_detail_keyboard(group_id),
    )
    await callback.answer()


@router.callback_query(F.data.startswith("group:delete:"))
async def cb_group_delete(callback: CallbackQuery) -> None:
    group_id = int(callback.data.split(":")[2])
    async with async_session_factory() as session:
        deleted = await delete_group(session, group_id=group_id)
        await session.commit()
    if not deleted:
        await callback.answer("❌ Guruh topilmadi.")
        return
    await callback.answer("🗑 Guruh o'chirildi.")
    await _show_groups_list(
        callback,
        callback.from_user.id,
        callback.from_user.full_name or "",
        edit=True,
    )


# ---------------------------------------------------------------------------
# Yangi imtihon (exam creation FSM)
# ---------------------------------------------------------------------------


@router.message(F.text == "➕ Yangi imtihon")
async def new_exam(message: Message, state: FSMContext) -> None:
    await state.set_state(ExamCreation.waiting_for_title)
    await message.answer(
        "Imtihon nomini kiriting (masalan: <i>9-sinf Trigonometriya</i>):",
        reply_markup=CANCEL_KEYBOARD,
    )


@router.message(ExamCreation.waiting_for_title)
async def process_title(message: Message, state: FSMContext) -> None:
    title = (message.text or "").strip()
    if title == "❌ Bekor qilish":
        await state.clear()
        await message.answer("Bekor qilindi.", reply_markup=MAIN_MENU_KEYBOARD)
        return
    if not title:
        await message.answer("Iltimos, imtihon nomini kiriting:")
        return
    await state.update_data(title=title)
    teacher = await _ensure_teacher(
        message.from_user.id, message.from_user.full_name or ""
    )
    async with async_session_factory() as session:
        groups = await list_groups(session, teacher_id=teacher.id)

    await state.set_state(ExamCreation.waiting_for_group)
    if groups:
        await message.answer(
            "Guruhni tanlang yoki yangi guruh nomini kiriting:",
            reply_markup=exam_group_picker_keyboard(groups),
        )
    else:
        await message.answer(
            "Guruh nomini kiriting (masalan: <i>9-A</i>):",
            reply_markup=CANCEL_KEYBOARD,
        )


@router.callback_query(ExamCreation.waiting_for_group, F.data.startswith("exam_group_pick:"))
async def cb_exam_group_pick(callback: CallbackQuery, state: FSMContext) -> None:
    choice = callback.data.split(":", 1)[1]
    if choice == "new":
        await callback.message.answer(
            "Yangi guruh nomini kiriting (masalan: <i>9-A</i>):",
            reply_markup=CANCEL_KEYBOARD,
        )
        await callback.answer()
        return

    group_id = int(choice)
    async with async_session_factory() as session:
        group = await get_group(session, group_id=group_id)
    if not group:
        await callback.answer("❌ Guruh topilmadi.")
        return

    await state.update_data(
        group_id=group.id,
        group_name=group.name,
        roster_json=list(group.roster_json or []),
    )
    await state.set_state(ExamCreation.waiting_for_preset)
    await _safe_edit_or_send(
        callback,
        f"Guruh tanlandi: <b>{html.escape(group.name)}</b>\n\nSavol tuzilmasini tanlang:",
        reply_markup=exam_presets_keyboard(),
    )
    await callback.answer()


@router.message(ExamCreation.waiting_for_group)
async def process_group(message: Message, state: FSMContext) -> None:
    group_name = (message.text or "").strip()
    if group_name == "❌ Bekor qilish":
        await state.clear()
        await message.answer("Bekor qilindi.", reply_markup=MAIN_MENU_KEYBOARD)
        return
    if not group_name:
        await message.answer("Iltimos, guruh nomini kiriting:")
        return
    teacher = await _ensure_teacher(
        message.from_user.id, message.from_user.full_name or ""
    )
    async with async_session_factory() as session:
        existing = [
            g for g in await list_groups(session, teacher_id=teacher.id)
            if g.name.strip().lower() == group_name.lower()
        ]
        if existing:
            group = existing[0]
        else:
            group = await create_group(session, teacher_id=teacher.id, name=group_name)
            await session.commit()
    await state.update_data(
        group_id=group.id,
        group_name=group.name,
        roster_json=list(group.roster_json or []),
    )
    await state.set_state(ExamCreation.waiting_for_preset)
    await message.answer(
        "Savol tuzilmasini tanlang:",
        reply_markup=exam_presets_keyboard(),
    )


@router.callback_query(ExamCreation.waiting_for_preset, F.data.startswith("preset:"))
async def process_preset(callback: CallbackQuery, state: FSMContext) -> None:
    preset = callback.data.split(":", 1)[1]
    data = await state.get_data()

    if preset == "custom":
        await state.set_state(ExamCreation.waiting_custom_closed)
        await _safe_edit_or_send(
            callback,
            "Yopiq (A-D) savollar sonini kiriting:",
            reply_markup=None,
        )
    else:
        sections = _preset_sections(preset)
        data["sections_json"] = sections
        data["closed_count"] = sum(
            s["end"] - s["start"] + 1 for s in sections if s["type"] in ("mcq_4", "mcq_6")
        )
        data["open_count"] = sum(
            s["end"] - s["start"] + 1 for s in sections if s["type"] in ("open_single", "open_ab")
        )
        await state.update_data(**data)
        await state.set_state(ExamCreation.waiting_answer_key_method)
        await _safe_edit_or_send(
            callback,
            "Javob kalitini qanday kiritmoqchimisiz?",
            reply_markup=answer_key_method_keyboard(),
        )
    await callback.answer()


@router.message(ExamCreation.waiting_custom_closed)
async def process_custom_closed(message: Message, state: FSMContext) -> None:
    try:
        closed_count = int((message.text or "").strip())
        if closed_count < 0:
            raise ValueError
    except ValueError:
        await message.answer("Iltimos, 0 yoki musbat raqam kiriting:")
        return
    await state.update_data(custom_closed=closed_count)
    await state.set_state(ExamCreation.waiting_custom_af)
    await message.answer(
        "A-F savollar sonini kiriting (0 bo'lsa o'tkazib yuborishingiz mumkin):",
        reply_markup=CANCEL_KEYBOARD,
    )


@router.message(ExamCreation.waiting_custom_af)
async def process_custom_af(message: Message, state: FSMContext) -> None:
    try:
        af_count = int((message.text or "").strip())
        if af_count < 0:
            raise ValueError
    except ValueError:
        await message.answer("Iltimos, 0 yoki musbat raqam kiriting:")
        return
    await state.update_data(custom_af=af_count)
    await state.set_state(ExamCreation.waiting_custom_open)
    await message.answer(
        "Ochiq savollar sonini kiriting (0 bo'lsa o'tkazib yuborishingiz mumkin):",
        reply_markup=CANCEL_KEYBOARD,
    )


@router.message(ExamCreation.waiting_custom_open)
async def process_custom_open(message: Message, state: FSMContext) -> None:
    data = await state.get_data()
    try:
        open_count = int((message.text or "").strip())
        if open_count < 0:
            raise ValueError
    except ValueError:
        await message.answer("Iltimos, 0 yoki musbat raqam kiriting:")
        return

    sections: list[dict[str, Any]] = []
    closed = data.get("custom_closed", 0)
    af = data.get("custom_af", 0)
    if closed + af + open_count <= 0:
        await message.answer("Kamida 1 ta savol bo'lishi kerak. Ochiq savollar sonini kiriting:")
        return

    cursor = 1
    if closed > 0:
        sections.append({"type": "mcq_4", "start": cursor, "end": cursor + closed - 1})
        cursor += closed
    if af > 0:
        sections.append({"type": "mcq_6", "start": cursor, "end": cursor + af - 1})
        cursor += af
    if open_count > 0:
        sections.append({"type": "open_single", "start": cursor, "end": cursor + open_count - 1})

    data["sections_json"] = sections
    data["closed_count"] = closed + af
    data["open_count"] = open_count
    await state.update_data(**data)
    await state.set_state(ExamCreation.waiting_answer_key_method)
    await message.answer(
        "Javob kalitini qanday kiritmoqchimisiz?",
        reply_markup=answer_key_method_keyboard(),
    )


# ---------------------------------------------------------------------------
# Answer key entry
# ---------------------------------------------------------------------------


@router.callback_query(
    ExamCreation.waiting_answer_key_method, F.data == "akey:text"
)
async def akey_text(callback: CallbackQuery, state: FSMContext) -> None:
    await state.set_state(ExamCreation.waiting_answer_key_text)
    if callback.message is not None:
        if hasattr(callback.message, "edit_reply_markup"):
            try:
                await callback.message.edit_reply_markup(reply_markup=None)
            except Exception:  # noqa: BLE001
                pass
        await callback.message.answer(
            "Javob kalitini matn sifatida yuboring.\n"
            "Masalan: <i>1A 2B 3C ... 36a: 1/2, 36b: 2√2</i>\n"
            "Yoki har bir savol yangi qatorda bo'lishi mumkin.",
            reply_markup=CANCEL_KEYBOARD,
        )
    await callback.answer()


@router.callback_query(
    ExamCreation.waiting_answer_key_method, F.data == "akey:scan"
)
async def akey_scan(callback: CallbackQuery, state: FSMContext) -> None:
    await state.set_state(ExamCreation.waiting_answer_key_scan)
    if callback.message is not None:
        if hasattr(callback.message, "edit_reply_markup"):
            try:
                await callback.message.edit_reply_markup(reply_markup=None)
            except Exception:  # noqa: BLE001
                pass
        await callback.message.answer(
            "Kalit titul varaqning to'ldirilgan rasmini yuboring. "
            "Bot avtomatik javoblarni aniqlaydi.",
            reply_markup=CANCEL_KEYBOARD,
        )
    await callback.answer()


@router.message(ExamCreation.waiting_answer_key_text)
async def process_answer_key_text(message: Message, state: FSMContext) -> None:
    raw = (message.text or "").strip()
    if not raw:
        await message.answer("Iltimos, javob kalitini matn sifatida yuboring:")
        return
    data = await state.get_data()
    answer_key = _parse_answer_key_text(raw)

    await _finalize_exam(message, state, data, answer_key)


async def _finalize_exam(
    message: Message, state: FSMContext, data: dict[str, Any], answer_key: dict[str, Any]
) -> None:
    """Create the exam record, generate PDF + template_map, and show dashboard."""
    teacher = await _ensure_teacher(message.from_user.id, message.from_user.full_name or "")

    os.makedirs("uploads/pdfs", exist_ok=True)
    safe_title = _safe_filename(data["title"], fallback="exam")
    output_path = os.path.join("uploads", "pdfs", f"exam_{safe_title}_sheet.pdf")

    async with async_session_factory() as session:
        exam = await create_exam(
            session,
            teacher_id=teacher.id,
            title=data["title"],
            group_id=data.get("group_id"),
            group_name=data.get("group_name"),
            closed_count=data.get("closed_count", 0),
            open_count=data.get("open_count", 0),
            answer_key_json=answer_key,
            sections_json=data.get("sections_json", []),
            roster_json=data.get("roster_json") or None,
        )
        await session.commit()
        exam_id = exam.id

    # Generate PDF + template_map
    try:
        template_map = generate_exam_sheet(
            exam_id=exam_id,
            title=data["title"],
            group_name=data.get("group_name") or "",
            sections=data.get("sections_json", []),
            output_pdf_path=output_path,
        )
        async with async_session_factory() as session:
            exam = await get_exam(session, exam_id=exam_id)
            if exam:
                exam.template_map_json = template_map
                await session.commit()
    except Exception:
        # PDF generation failure should not block exam creation
        pass

    await state.clear()
    await state.update_data(active_exam_id=exam_id, scan_exam_id=exam_id)
    await message.answer(
        f"✅ Imtihon yaratildi: <b>{html.escape(data['title'])}</b>\n"
        f"Guruh: {html.escape(data.get('group_name') or '—')}",
        reply_markup=exam_dashboard_keyboard(exam_id, webapp_url=settings.WEBAPP_URL),
    )


@router.callback_query(F.data.startswith("dashboard:open:"))
async def cb_dashboard_open(callback: CallbackQuery, state: FSMContext) -> None:
    exam_id = int(callback.data.split(":")[2])
    await state.set_state(None)
    await state.update_data(active_exam_id=exam_id, scan_exam_id=exam_id)
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id)
        review_count = (
            len(await get_review_queue(session, exam_id=exam_id)) if exam else 0
        )
    if not exam:
        await callback.answer("Imtihon topilmadi.")
        return
    await _safe_edit_or_send(
        callback,
        f"📋 Imtihon: <b>{html.escape(exam.title)}</b>\n"
        f"Guruh: {html.escape(exam.group_name or '—')}",
        reply_markup=exam_dashboard_keyboard(
            exam_id,
            webapp_url=settings.WEBAPP_URL,
            review_count=review_count,
        ),
    )
    await callback.answer()


@router.callback_query(F.data.startswith("dashboard:pdf:"))
async def cb_dashboard_pdf(callback: CallbackQuery) -> None:
    exam_id = int(callback.data.split(":")[2])
    os.makedirs("uploads/pdfs", exist_ok=True)
    output_path = os.path.join("uploads", "pdfs", f"exam_{exam_id}_sheet.pdf")
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id)
    if not exam:
        await callback.answer("Imtihon topilmadi.")
        return
    try:
        template_map = generate_exam_sheet(
            exam_id=exam_id,
            title=exam.title,
            group_name=exam.group_name or "",
            sections=exam.sections_json or [],
            output_pdf_path=output_path,
        )
        async with async_session_factory() as session:
            db_exam = await get_exam(session, exam_id=exam_id)
            if db_exam:
                db_exam.template_map_json = template_map
                await session.commit()

        safe_pdf_name = f"{_safe_filename(exam.title, fallback=f'exam_{exam_id}')}.pdf"
        if callback.message is not None:
            await callback.message.answer_document(
                FSInputFile(output_path, filename=safe_pdf_name),
                caption="📄 Titul varaq PDF tayyor.",
            )
    except Exception as exc:  # noqa: BLE001
        if callback.message is not None:
            await callback.message.answer(
                f"PDF yaratishda xatolik: {html.escape(str(exc))}"
            )
    await callback.answer()


@router.callback_query(F.data.startswith("dashboard:scan:"))
async def cb_dashboard_scan(callback: CallbackQuery, state: FSMContext) -> None:
    exam_id = int(callback.data.split(":")[2])
    await state.set_state(None)
    await state.update_data(active_exam_id=exam_id, scan_exam_id=exam_id)
    await _safe_edit_or_send(
        callback,
        "📸 O'quvchilarning titul varaqlarini yuboring (bitta yoki guruh/album).",
        reply_markup=back_to_exam_keyboard(exam_id),
    )
    await callback.answer()


_ROSTER_HEADER_WORDS = {
    "ism",
    "ism-familiya",
    "ism familiya",
    "fio",
    "f.i.sh",
    "f.i.o",
    "familiya",
    "name",
    "student",
    "students",
    "o'quvchi",
    "o'quvchilar",
    "no",
    "№",
    "#",
}


def _compact_header(value: str) -> str:
    normalized = (
        (value or "")
        .lower()
        .replace("‘", "'")
        .replace("’", "'")
        .replace("ʻ", "'")
    )
    return re.sub(r"[\s.:#№-]+", "", normalized)


_ROSTER_HEADER_COMPACT = {_compact_header(word) for word in _ROSTER_HEADER_WORDS}


def _is_roster_header(value: str) -> bool:
    return _compact_header(value) in _ROSTER_HEADER_COMPACT


def _parse_roster_text(text: str) -> list[str]:
    """Parse pasted/uploaded student roster (newline/comma/semicolon separated).

    Leading list numbers (``1.``, ``2)``) and common header rows
    (``Ism-familiya``, ``FIO``, ``№``) are ignored.
    """
    names: list[str] = []
    seen: set[str] = set()
    for chunk in re.split(r"[\r\n,;]+", text or ""):
        cleaned = re.sub(r"^\s*\d+[\.\)\-:\s]+", "", chunk).strip()
        if not cleaned:
            continue
        if _is_roster_header(cleaned):
            continue
        if re.fullmatch(r"[\d\s.,/+\-]+", cleaned):
            continue
        if cleaned.lower() in seen:
            continue
        seen.add(cleaned.lower())
        names.append(cleaned)
    return names


def _roster_from_xlsx_bytes(raw: bytes) -> str:
    """Extract roster rows from a ``.xlsx``/``.xlsm`` workbook as plain text."""
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
    lines: list[str] = []
    try:
        for sheet in wb.worksheets:
            for row in sheet.iter_rows(values_only=True):
                cells = [
                    str(cell).strip()
                    for cell in row
                    if cell is not None and str(cell).strip()
                ]
                if cells:
                    lines.append(" ".join(cells))
    finally:
        wb.close()
    return "\n".join(lines)


def _extract_roster_text(filename: str | None, raw: bytes) -> str:
    """Decode a roster document: real ``.xlsx`` workbooks or plain text/CSV."""
    name = (filename or "").lower()
    if name.endswith((".xlsx", ".xlsm")):
        try:
            return _roster_from_xlsx_bytes(raw)
        except Exception as exc:  # noqa: BLE001 - corrupt workbook
            raise ValueError(f"Excel faylni o'qib bo'lmadi: {exc}") from exc
    return raw.decode("utf-8", errors="ignore")


@router.callback_query(F.data.startswith("dashboard:roster:"))
async def cb_dashboard_roster(callback: CallbackQuery, state: FSMContext) -> None:
    exam_id = int(callback.data.split(":")[2])
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id)
    if not exam:
        await callback.answer("Imtihon topilmadi.")
        return

    current_count = len(exam.roster_json or [])
    await state.set_state(ExamCreation.waiting_for_roster)
    await state.update_data(roster_exam_id=exam_id)
    await _safe_edit_or_send(
        callback,
        f"👥 <b>O'quvchilar ro'yxati</b> (hozir: {current_count} ta)\n\n"
        "O'quvchilar ism-familiyalarini har birini yangi qatorda yuboring "
        "yoki <code>.txt</code>/<code>.csv</code>/<code>.xlsx</code> fayl tashlang.\n"
        "Masalan:\n<i>Karimov Alisher\nValiyev Bobur</i>",
        reply_markup=back_to_exam_keyboard(exam_id),
    )
    await callback.answer()


@router.message(ExamCreation.waiting_for_roster)
async def process_roster_input(message: Message, state: FSMContext, bot: Any = None) -> None:
    data = await state.get_data()
    exam_id = data.get("roster_exam_id")
    if not exam_id:
        await state.clear()
        await message.answer("❌ Imtihon topilmadi.", reply_markup=MAIN_MENU_KEYBOARD)
        return
    bot = bot or getattr(message, "bot", None)

    raw_text = ""
    if message.document and bot is not None:
        file_info = await bot.get_file(message.document.file_id)
        file_bytes = await bot.download_file(file_info.file_path)
        try:
            raw_text = _extract_roster_text(
                message.document.file_name, file_bytes.read()
            )
        except ValueError as exc:
            await message.answer(f"❌ {html.escape(str(exc))}")
            return
    elif message.text:
        if message.text.strip() == "❌ Bekor qilish":
            await state.clear()
            await message.answer("Bekor qilindi.", reply_markup=MAIN_MENU_KEYBOARD)
            return
        raw_text = message.text

    roster = _parse_roster_text(raw_text)
    if not roster:
        await message.answer(
            "Ro'yxat bo'sh. Iltimos, kamida bitta ism-familiya kiriting:"
        )
        return

    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=int(exam_id))
        if not exam:
            await state.clear()
            await message.answer("❌ Imtihon topilmadi.", reply_markup=MAIN_MENU_KEYBOARD)
            return
        exam.roster_json = roster
        group_synced = False
        if exam.group_id:
            group = await update_group_roster(
                session, group_id=exam.group_id, roster=roster
            )
            group_synced = group is not None
        await session.commit()
        title = exam.title
        group_name = exam.group_name

    await state.clear()
    await state.update_data(active_exam_id=int(exam_id), scan_exam_id=int(exam_id))
    synced_line = (
        "\n👥 Guruh ro'yxati ham yangilandi." if group_synced else ""
    )
    await message.answer(
        f"✅ Ro'yxat saqlandi: <b>{len(roster)}</b> ta o'quvchi.\n"
        f"📋 Imtihon: {html.escape(title)}\n"
        f"Guruh: {html.escape(group_name or '—')}{synced_line}",
        reply_markup=exam_dashboard_keyboard(int(exam_id), webapp_url=settings.WEBAPP_URL),
    )


@router.callback_query(F.data.startswith("dashboard:rename:"))
async def cb_dashboard_rename(callback: CallbackQuery, state: FSMContext) -> None:
    exam_id = int(callback.data.split(":")[2])
    await state.set_state(ExamCreation.waiting_for_new_exam_title)
    await state.update_data(edit_exam_id=exam_id)
    if callback.message is not None:
        await callback.message.answer(
            "Imtihonning yangi nomini kiriting:", reply_markup=CANCEL_KEYBOARD
        )
    await callback.answer()


@router.message(ExamCreation.waiting_for_new_exam_title)
async def process_new_exam_title(message: Message, state: FSMContext) -> None:
    new_title = (message.text or "").strip()
    if new_title == "❌ Bekor qilish":
        await state.clear()
        await message.answer("Bekor qilindi.", reply_markup=MAIN_MENU_KEYBOARD)
        return
    if not new_title:
        await message.answer("Iltimos, imtihon nomini kiriting:")
        return

    data = await state.get_data()
    exam_id = int(data["edit_exam_id"])
    async with async_session_factory() as session:
        exam = await rename_exam(session, exam_id=exam_id, new_title=new_title)
        await session.commit()

    await state.clear()
    if not exam:
        await message.answer("❌ Imtihon topilmadi.", reply_markup=MAIN_MENU_KEYBOARD)
        return

    await message.answer(
        f"✅ Imtihon nomi yangilandi: <b>{html.escape(exam.title)}</b>\n"
        f"Guruh: {html.escape(exam.group_name or '—')}",
        reply_markup=exam_dashboard_keyboard(exam.id, webapp_url=settings.WEBAPP_URL),
    )


@router.callback_query(F.data.startswith("dashboard:editkey:"))
async def cb_dashboard_editkey(callback: CallbackQuery, state: FSMContext) -> None:
    exam_id = int(callback.data.split(":")[2])
    await state.set_state(ExamCreation.waiting_for_new_answer_key)
    await state.update_data(edit_exam_id=exam_id)
    if callback.message is not None:
        await callback.message.answer(
            "🔑 Yangi javob kalitini matn ko'rinishida yuboring.\n"
            "Masalan: <i>1A 2B 3C ... 36a: 1/2</i>\n"
            "Saqlangach qayta hisoblashni 1-tap bilan boshlashingiz mumkin.",
            reply_markup=CANCEL_KEYBOARD,
        )
    await callback.answer()


@router.message(ExamCreation.waiting_for_new_answer_key)
async def process_new_answer_key(message: Message, state: FSMContext) -> None:
    raw = (message.text or "").strip()
    if raw == "❌ Bekor qilish":
        await state.clear()
        await message.answer("Bekor qilindi.", reply_markup=MAIN_MENU_KEYBOARD)
        return

    new_key = _parse_answer_key_text(raw)
    if not new_key.get("closed") and not new_key.get("open"):
        await message.answer(
            "Javob kaliti topilmadi. Masalan: <i>1A 2B 3C</i> ko'rinishida yuboring:"
        )
        return

    data = await state.get_data()
    exam_id = int(data["edit_exam_id"])
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id)
        if not exam:
            await state.clear()
            await message.answer("❌ Imtihon topilmadi.", reply_markup=MAIN_MENU_KEYBOARD)
            return
        exam.answer_key_json = new_key
        submissions = await get_submissions_by_exam(session, exam_id=exam_id)
        await session.commit()
        title = exam.title
        group_name = exam.group_name
        submission_count = len(submissions)

    await state.set_state(None)
    await state.update_data(active_exam_id=exam_id, scan_exam_id=exam_id)
    hint = (
        f"\n\n🔄 Yangi kalit bo'yicha {submission_count} ta varaqni qayta "
        "hisoblash mumkin."
        if submission_count
        else "\n\nHali skanerlangan varaq yo'q."
    )
    await message.answer(
        f"✅ Kalit saqlandi: <b>{html.escape(title)}</b>\n"
        f"Guruh: {html.escape(group_name or '—')}{hint}",
        reply_markup=regrade_offer_keyboard(exam_id, submission_count),
    )


@router.callback_query(F.data.startswith("regrade:run:"))
async def cb_regrade_run(callback: CallbackQuery, state: FSMContext) -> None:
    """Optional 1-tap bulk re-grade after the answer key changed."""
    exam_id = int(callback.data.split(":")[2])
    await state.set_state(None)
    await state.update_data(active_exam_id=exam_id, scan_exam_id=exam_id)

    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id)
        if not exam:
            await callback.answer("❌ Imtihon topilmadi.")
            return
        updated_subs = await regrade_exam_submissions(
            session,
            exam_id=exam_id,
            new_answer_key=exam.answer_key_json or {},
        )
        await session.commit()
        refreshed = await get_submissions_by_exam(session, exam_id=exam_id)
        title = exam.title

    from app.services.export_service import format_regrade_summary

    text = format_regrade_summary(exam, refreshed, len(updated_subs))
    await _safe_edit_or_send(
        callback,
        text,
        reply_markup=exam_dashboard_keyboard(
            exam_id, webapp_url=settings.WEBAPP_URL
        ),
    )
    await callback.answer(f"✅ {title}: qayta hisoblandi")


@router.callback_query(F.data.startswith("dashboard:analytics:"))
async def cb_dashboard_analytics(callback: CallbackQuery, state: FSMContext) -> None:
    """Show class statistics + question-level item analysis for one exam."""
    exam_id = int(callback.data.split(":")[2])
    await state.set_state(None)
    await state.update_data(active_exam_id=exam_id, scan_exam_id=exam_id)

    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id)
        submissions = await get_submissions_by_exam(session, exam_id=exam_id)

    if not exam:
        await callback.answer("❌ Imtihon topilmadi.")
        return

    from app.services.export_service import format_exam_analytics

    await _safe_edit_or_send(
        callback,
        format_exam_analytics(exam, submissions),
        reply_markup=exam_analytics_keyboard(exam_id),
    )
    await callback.answer()


async def get_exam_submissions(session: Any, exam_id: int) -> list[Any]:
    from app.db.repository import get_submissions_by_exam

    return await get_submissions_by_exam(session, exam_id=exam_id)
