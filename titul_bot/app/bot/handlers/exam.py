"""Phase 4 — Telegram bot handlers: exam creation, answer key, dashboard.

All user-facing text is in Uzbek Latin. Handlers are written to be
importable without a live bot token (they only reference aiogram types
and the service/repository layer).
"""

from __future__ import annotations

import asyncio
import html
import io
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from aiogram import F, Router
from aiogram.exceptions import (
    TelegramAPIError,
    TelegramBadRequest,
    TelegramForbiddenError,
)
from aiogram.filters import CommandStart, Command, CommandObject
from aiogram.fsm.context import FSMContext
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    WebAppInfo,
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
    group_category_badge,
    group_category_picker_keyboard,
    group_schedule_skip_keyboard,
    group_detail_keyboard,
    exam_group_picker_keyboard,
    variants_menu_keyboard,
    pdf_variant_picker_keyboard,
    link_chat_picker_keyboard,
    group_not_linked_keyboard,
    confirm_student_delivery_keyboard,
    student_name_confirm_keyboard,
    admin_panel_keyboard,
    admin_allowed_users_keyboard,
)
from sqlalchemy import func, select
from sqlalchemy.engine import make_url

from app.bot.result_format import safe_caption, safe_message_text
from app.bot.states import AdminPanel, ExamCreation, GroupManagement, StudentOnboarding
from app.config import settings
from app.db.models import Exam, StudentGroup, Submission, normalize_variant
from app.services.answer_key_parser import (
    parse_answer_key_text as _parse_answer_key_text,
    parse_multi_variant_key_text as _parse_multi_variant_key_text,
)
from app.services.cleanup_service import (
    extract_telegram_file_id,
    get_storage_usage,
    safe_remove_file,
)
from app.db.session import async_session_factory
from app.db.repository import (
    create_teacher,
    get_teacher,
    create_exam,
    get_exam,
    get_exams_by_teacher,
    rename_exam,
    regrade_exam_submissions,
    set_exam_variant_key,
    create_group,
    get_group,
    list_groups,
    rename_group,
    update_group_classification,
    update_group_roster,
    delete_group,
    clone_exam,
    grant_allowed_user,
    revoke_allowed_user,
    list_allowed_users,
    get_bot_usage_stats,
    link_group_chat,
    link_exam_chat,
    resolve_exam_chat_id,
    upsert_student_link,
    list_students_by_group,
    get_linked_students_for_exam,
    get_exams_by_group,
    get_submissions_by_exam,
    get_review_queue,
    compute_student_progress_deltas,
    set_submission_telegram_file_id,
)
from app.services.rasch_service import compute_rasch_1pl, is_milliy_sertifikat_45
from app.services.roster_matcher import (
    _normalize_name,
    match_submission_to_student,
    top_roster_matches,
)
from app.services.sheet_generator import (
    generate_exam_sheet,
    generate_multi_variant_sheets,
    infer_sections_from_answer_key,
    parse_custom_question_spec,
)

logger = logging.getLogger(__name__)
router = Router(name="exam")
_STUDENT_DELIVERY_DELAY = 0.06  # seconds between direct student sends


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
    safe_text = safe_message_text(text)
    msg = callback.message
    if msg is not None and hasattr(msg, "edit_text"):
        try:
            await msg.edit_text(safe_text, reply_markup=reply_markup)
            return
        except Exception:  # noqa: BLE001 - fallback when message is inaccessible/unchanged
            pass
    if msg is not None and hasattr(msg, "answer"):
        await msg.answer(safe_text, reply_markup=reply_markup)


def mask_secret(value: str | None) -> str:
    """Mask API keys/tokens for safe diagnostics (never leaks secrets)."""
    raw = (value or "").strip()
    if not raw:
        return "sozlanmagan"
    if len(raw) <= 8:
        return "****"
    return f"{raw[:4]}…{raw[-3:]}"


async def build_health_report() -> str:
    """Build an admin-friendly system diagnostics summary (DB, OCR, storage)."""
    url = make_url(settings.DATABASE_URL)
    if url.drivername.startswith("sqlite"):
        db_backend = "SQLite (local)"
    elif "postgres" in url.drivername:
        host = (url.host or "").lower()
        db_backend = "PostgreSQL / Neon" if "neon" in host else "PostgreSQL"
    else:
        db_backend = url.drivername

    async with async_session_factory() as session:
        exam_count = int(
            (await session.execute(select(func.count(Exam.id)))).scalar() or 0
        )
        group_count = int(
            (await session.execute(select(func.count(StudentGroup.id)))).scalar() or 0
        )
        sub_count = int(
            (await session.execute(select(func.count(Submission.id)))).scalar() or 0
        )

    storage = await asyncio.to_thread(get_storage_usage, ("uploads", "exports"))
    per_dir = storage["per_dir"]
    up_info = per_dir.get("uploads", {"files": 0, "bytes": 0})
    ex_info = per_dir.get("exports", {"files": 0, "bytes": 0})
    up_mb = round(up_info["bytes"] / (1024.0 * 1024.0), 2)
    ex_mb = round(ex_info["bytes"] / (1024.0 * 1024.0), 2)

    has_fallback = bool(
        settings.OCR_FALLBACK_BASE_URL
        or settings.OCR_FALLBACK_MODEL
        or settings.OCR_FALLBACK_API_KEY
    )
    if has_fallback:
        fb_url = html.escape(settings.OCR_FALLBACK_BASE_URL or settings.OCR_API_BASE_URL)
        fb_model = html.escape(settings.OCR_FALLBACK_MODEL or settings.OCR_MODEL)
        fb_key = html.escape(mask_secret(settings.OCR_FALLBACK_API_KEY or settings.OCR_API_KEY))
        fallback_line = f"{fb_url} | model: <code>{fb_model}</code> | kalit: <code>{fb_key}</code>"
    else:
        fallback_line = "o'chirilgan"

    paid_fb_model = (settings.OCR_PAID_FALLBACK_MODEL or settings.OCR_MODEL).strip()
    auto_free_line = (
        f"yoqilgan | paid fallback: <code>{html.escape(paid_fb_model)}</code>"
        if settings.OCR_AUTO_FREE_ENABLED
        else "o'chirilgan"
    )
    if settings.OCR_AUTO_FREE_ENABLED:
        from app.services.free_model_router import get_free_model_router

        snap = get_free_model_router().get_status_snapshot()
        discovered = snap.get("discovered_count", 0)
        if discovered > 0:
            cooling = sum(
                1 for m in snap.get("top_models", []) if m.get("cooldown_remaining_sec", 0) > 0
            )
            auto_free_line += f" | bepul: <b>{discovered}</b> ta (cooldown: {cooling})"

    lines = [
        "🩺 <b>Tizim holati (/health)</b>",
        "",
        f"🗄 <b>Ma'lumotlar bazasi:</b> {html.escape(db_backend)}",
        f"📋 Faol imtihonlar: <b>{exam_count}</b> ta",
        f"👥 Guruhlar: <b>{group_count}</b> ta | 📄 Tekshirilgan ishlar: <b>{sub_count}</b> ta",
        "",
        f"👁 <b>Vision OCR rejimi:</b> <code>{html.escape(settings.OCR_MODE)}</code>",
        f"• Asosiy: {html.escape(settings.OCR_API_BASE_URL)} | "
        f"model: <code>{html.escape(settings.OCR_MODEL)}</code> | "
        f"kalit: <code>{html.escape(mask_secret(settings.OCR_API_KEY))}</code>",
        f"• Auto Free Router: {auto_free_line}",
        f"• Zaxira (fallback): {fallback_line}",
        "",
        f"💾 <b>Disk bandligi:</b> <b>{storage['mb']} MB</b> ({storage['files']} ta fayl)",
        f"• uploads/: {up_info['files']} ta fayl ({up_mb} MB)",
        f"• exports/: {ex_info['files']} ta fayl ({ex_mb} MB)",
    ]
    return safe_message_text("\n".join(lines))


@router.message(Command("health"))
async def cmd_health(message: Message) -> None:
    """Admin diagnostics: DB backend, exam counts, masked OCR endpoints & storage."""
    report = await build_health_report()
    await message.answer(report)


@router.message(Command("app"))
async def cmd_mini_app(message: Message) -> None:
    """Send a Telegram Mini App launcher button (Scanner + Full Results)."""
    clean_url = (settings.WEBAPP_URL or "").strip().rstrip("/")
    if not clean_url:
        await message.answer(
            "📱 Mini App hozircha sozlanmagan (<code>WEBAPP_URL</code> bo'sh)."
        )
        return
    kb = InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="📷 Skaner (Mini App)",
                    web_app=WebAppInfo(url=f"{clean_url}/scanner"),
                )
            ],
            [
                InlineKeyboardButton(
                    text="📊 Natijalar & Guruhlar",
                    web_app=WebAppInfo(url=f"{clean_url}/scanner?tab=results"),
                )
            ],
        ]
    )
    await message.answer(
        "📱 <b>Titul Varaq Mini App</b>\n"
        "Kamera skaneri, guruhlar, Rasch/100% natijalar, tahrirlash va Excel eksport:",
        reply_markup=kb,
    )


@router.message(Command("help"))
@router.message(F.text == "❓ Yordam")
async def cmd_help(message: Message, state: FSMContext) -> None:
    """Concise teacher help guide covering all core workflows."""
    await state.clear()
    text = (
        "❓ <b>Titul Varaq Bot — Tezkor qo'llanma</b>\n\n"
        "1️⃣ <b>📝 Yangi imtihon</b> — nom, guruh, tuzilma va <b>Variant 1 / Variant 2</b> "
        "kalitlarini kiriting (matn yoki kalit varaq skaneri bilan).\n"
        "2️⃣ <b>📄 Titul varaq (PDF)</b> — V1, V2 yoki birlashgan 2 sahifali PDF yuklab oling.\n"
        "3️⃣ <b>📸 Varaq skanerlash</b> — bitta rasm, albom yoki <b>ko'p sahifali PDF</b> yuboring "
        "(yakunda Batch Summary + Excel avtomatik keladi).\n"
        "4️⃣ <b>⚠️ Tekshirish kerak</b> — shubhali varaqlarni 1-tap ko'rib chiqing "
        "(Tasdiqlash, Ism, Tuzatish, V1 ↔ V2).\n"
        "5️⃣ <b>📤 Guruhga / O'quvchilarga yuborish</b> — PNG reyting posterini guruhga "
        "va shaxsiy natijalarni ulangan o'quvchilarga yuboring.\n\n"
        "Buyruqlar: <code>/start</code> · <code>/link_group</code> · "
        "<code>/health</code> · <code>/cancel</code>"
    )
    await message.answer(text, reply_markup=MAIN_MENU_KEYBOARD)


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


async def _actor_teacher_id(target: Message | CallbackQuery) -> int | None:
    """Return the ``Teacher.id`` for the Telegram user initiating ``target``."""
    user = getattr(target, "from_user", None)
    if user is None:
        return None
    teacher = await _ensure_teacher(int(user.id), getattr(user, "full_name", "") or "")
    return int(teacher.id)


def _preset_sections(preset: str) -> list[dict[str, Any]]:
    """Return sections_json for a built-in preset."""
    if preset in ("milliy_sertifikat", "milliy_sertifikat_45"):
        return [
            {"type": "mcq_4", "start": 1, "end": 32},
            {"type": "mcq_6", "start": 33, "end": 35},
            {"type": "open_ab", "start": 36, "end": 45},
        ]
    if preset == "dtm_30":
        return [{"type": "mcq_4", "start": 1, "end": 30}]
    if preset == "closed_35":
        return [{"type": "mcq_4", "start": 1, "end": 35}]
    return []


def _format_grading_mode_line(exam: Any) -> str:
    """Format the automatic grading mode indicator for an exam dashboard."""
    if is_milliy_sertifikat_45(exam):
        return "📐 Baholash: <b>UZBMB 1PL Rash (T-ball, A+..C)</b>"
    return "📐 Baholash: <b>100% foiz tizimi</b>"


def _format_variants_status(exam: Any) -> str:
    """Format configured variants summary line for Exam Dashboard."""
    vmap = exam.get_variants_map() if hasattr(exam, "get_variants_map") else {}
    shown = ["1", "2"]
    for v in sorted(vmap.keys(), key=int):
        if v not in shown:
            shown.append(v)
    parts = [f"V{v} {'✅' if v in vmap else '➖'}" for v in shown]
    return "Variantlar: " + " | ".join(parts)


# ---------------------------------------------------------------------------
# /start and main menu
# ---------------------------------------------------------------------------


@router.message(CommandStart())
async def cmd_start(
    message: Message, state: FSMContext, command: CommandObject | None = None
) -> None:
    # Check for student deep-link registration: /start join_<group_id>
    arg = ""
    if command is not None and command.args:
        arg = command.args.strip()
    elif message.text:
        parts = message.text.strip().split(maxsplit=1)
        if len(parts) > 1:
            arg = parts[1].strip()

    if arg.startswith("join_") and arg[5:].isdigit():
        group_id = int(arg[5:])
        async with async_session_factory() as session:
            group = await get_group(session, group_id=group_id)
        if not group:
            await message.answer(
                "❌ Guruh topilmadi. Iltimos, o'qituvchingizdan yangi ulanish havolasini so'rang."
            )
            return
        await state.clear()
        await state.set_state(StudentOnboarding.waiting_for_name)
        await state.update_data(join_group_id=group.id)
        await message.answer(
            f"Assalomu alaykum! <b>{html.escape(group.name)}</b> guruhiga ulanish uchun "
            "to'liq ism-familiyangizni kiriting (masalan: <i>Karimov Alisher</i>):",
            reply_markup=CANCEL_KEYBOARD,
        )
        return

    await _ensure_teacher(message.from_user.id, message.from_user.full_name or "")
    admin_hint = (
        "\n\n🛡 Admin panel (o'qituvchilarni qo'shish/boshqarish): /admin"
        if _is_owner_admin(getattr(message.from_user, "id", None))
        else ""
    )
    await message.answer(
        "Assalomu alaykum! Titul Varaq skaner botiga xush kelibsiz.\n"
        f"Quyidagilardan birini tanlang:{admin_hint}",
        reply_markup=MAIN_MENU_KEYBOARD,
    )


@router.message(StudentOnboarding.waiting_for_name)
async def process_student_onboarding_name(
    message: Message, state: FSMContext
) -> None:
    typed = (message.text or "").strip()
    if typed == "❌ Bekor qilish":
        await state.clear()
        await message.answer("Bekor qilindi.")
        return
    if not typed:
        await message.answer("Iltimos, to'liq ism-familiyangizni kiriting:")
        return

    data = await state.get_data()
    group_id = data.get("join_group_id")
    if not group_id:
        await state.clear()
        await message.answer("❌ Guruh topilmadi.")
        return

    async with async_session_factory() as session:
        group = await get_group(session, group_id=int(group_id))
        if not group:
            await state.clear()
            await message.answer("❌ Guruh topilmadi.")
            return
        roster = list(group.roster_json or [])
        norm_typed = _normalize_name(typed)
        exact = next((r for r in roster if _normalize_name(r) == norm_typed), None)

        if exact or not roster:
            chosen = exact or typed
            await upsert_student_link(
                session,
                group_id=group.id,
                full_name=chosen,
                telegram_user_id=message.from_user.id,
            )
            await session.commit()
            group_name = group.name
            await state.clear()
            await message.answer(
                f"✅ Siz <b>{html.escape(chosen)}</b> sifatida "
                f"<b>{html.escape(group_name)}</b> guruhiga ulandingiz!\n"
                "Imtihon natijalaringiz shaxsiy xabar orqali yuboriladi."
            )
            return

        suggestions = top_roster_matches(typed, roster, limit=3)

    await state.update_data(
        student_candidates=suggestions,
        student_raw_name=typed,
    )
    await message.answer(
        "Ro'yxatdan o'z ismingizni tasdiqlang yoki kiritgan ismingiz bilan ulaning:",
        reply_markup=student_name_confirm_keyboard(int(group_id), suggestions, typed),
    )


@router.callback_query(F.data.startswith("student:confirm:"))
async def cb_student_confirm_pick(callback: CallbackQuery, state: FSMContext) -> None:
    parts = callback.data.split(":")
    group_id = int(parts[2])
    idx = int(parts[3])
    data = await state.get_data()
    candidates = data.get("student_candidates") or []
    if idx < 0 or idx >= len(candidates):
        await callback.answer("Taklif eskirgan, ismingizni qayta yozing.")
        return
    chosen = str(candidates[idx])
    async with async_session_factory() as session:
        group = await get_group(session, group_id=group_id)
        if not group:
            await callback.answer("❌ Guruh topilmadi.")
            return
        await upsert_student_link(
            session,
            group_id=group_id,
            full_name=chosen,
            telegram_user_id=callback.from_user.id,
        )
        await session.commit()
        group_name = group.name
    await state.clear()
    await _safe_edit_or_send(
        callback,
        f"✅ Siz <b>{html.escape(chosen)}</b> sifatida "
        f"<b>{html.escape(group_name)}</b> guruhiga ulandingiz!\n"
        "Imtihon natijalaringiz shaxsiy xabar orqali yuboriladi.",
        reply_markup=None,
    )
    await callback.answer("✅ Ulandi")


@router.callback_query(F.data.startswith("student:confirm_raw:"))
async def cb_student_confirm_raw(callback: CallbackQuery, state: FSMContext) -> None:
    group_id = int(callback.data.split(":")[2])
    data = await state.get_data()
    raw_name = str(data.get("student_raw_name") or "").strip()
    if not raw_name:
        await callback.answer("Ism topilmadi, iltimos qayta yozing.")
        return
    async with async_session_factory() as session:
        group = await get_group(session, group_id=group_id)
        if not group:
            await callback.answer("❌ Guruh topilmadi.")
            return
        await upsert_student_link(
            session,
            group_id=group_id,
            full_name=raw_name,
            telegram_user_id=callback.from_user.id,
        )
        await session.commit()
        group_name = group.name
    await state.clear()
    await _safe_edit_or_send(
        callback,
        f"✅ Siz <b>{html.escape(raw_name)}</b> sifatida "
        f"<b>{html.escape(group_name)}</b> guruhiga ulandingiz!\n"
        "Imtihon natijalaringiz shaxsiy xabar orqali yuboriladi.",
        reply_markup=None,
    )
    await callback.answer("✅ Ulandi")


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
    buttons.append([InlineKeyboardButton(text="🏠 Bosh menyu", callback_data="menu:main")])
    kb = InlineKeyboardMarkup(inline_keyboard=buttons)
    text = safe_message_text("\n".join(lines))
    if edit and isinstance(target, CallbackQuery):
        await _safe_edit_or_send(target, text, reply_markup=kb)
    elif isinstance(target, CallbackQuery) and target.message is not None:
        await target.message.answer(text, reply_markup=kb)
    elif isinstance(target, Message):
        await target.answer(text, reply_markup=kb)


@router.message(F.text.in_({"📂 Imtihonlarim", "📂 Mening imtihonlarim"}))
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


async def _show_groups_list(
    target: Message | CallbackQuery,
    telegram_id: int,
    full_name: str,
    *,
    edit: bool = False,
    category: str = "Hammasi",
) -> None:
    teacher = await _ensure_teacher(telegram_id, full_name)
    active_cat = (category or "Hammasi").strip() or "Hammasi"
    async with async_session_factory() as session:
        groups = await list_groups(
            session,
            teacher_id=teacher.id,
            category=None if active_cat.lower() == "hammasi" else active_cat,
        )

    cat_line = f" (Toifa: <b>{html.escape(active_cat)}</b>)" if active_cat.lower() != "hammasi" else ""
    if groups:
        text = (
            f"👥 <b>Sizning guruhlaringiz</b>{cat_line}:\n"
            "Toifa bo'yicha filtrlang, guruhni tanlang yoki yangi guruh yarating."
        )
    else:
        if active_cat.lower() != "hammasi":
            text = (
                f"👥 <b>{html.escape(active_cat)}</b> toifasida guruhlar topilmadi.\n"
                "Boshqa toifani tanlang yoki <b>➕ Yangi guruh</b> bosing."
            )
        else:
            text = "👥 Sizda hali saqlangan guruhlar yo'q. <b>➕ Yangi guruh</b> tugmasini bosing."

    kb = groups_list_keyboard(groups, active_category=active_cat)
    if edit and isinstance(target, CallbackQuery):
        await _safe_edit_or_send(target, text, reply_markup=kb)
    elif isinstance(target, CallbackQuery) and target.message is not None:
        await target.message.answer(text, reply_markup=kb)
    elif isinstance(target, Message):
        await target.answer(text, reply_markup=kb)


async def _show_group_detail(
    target: Message | CallbackQuery,
    group_id: int,
    *,
    edit: bool = False,
    teacher_id: int | None = None,
) -> None:
    if teacher_id is None:
        teacher_id = await _actor_teacher_id(target)
    async with async_session_factory() as session:
        group = await get_group(session, group_id=group_id, teacher_id=teacher_id)
        if not group:
            msg = "❌ Guruh topilmadi."
            if isinstance(target, CallbackQuery):
                await target.answer(msg)
            else:
                await target.answer(msg, reply_markup=MAIN_MENU_KEYBOARD)
            return
        linked_exams = await get_exams_by_group(session, group_id=group_id)
        linked_students = await list_students_by_group(session, group_id=group_id)

    roster_count = len(group.roster_json or [])
    linked_count = sum(1 for s in linked_students if s.telegram_user_id is not None)
    tg_status = "✅ Ulangan" if group.telegram_chat_id is not None else "➖ Ulanmagan"
    cat_badge = group_category_badge(getattr(group, "category", None))
    sched = (getattr(group, "schedule_note", None) or "").strip()
    sched_line = f"\n🗓 Jadval: <b>{html.escape(sched)}</b>" if sched else ""
    text = (
        f"👥 <b>Guruh: {html.escape(group.name)}</b>\n"
        f"🏷 Toifa: <b>{html.escape(cat_badge)}</b>{sched_line}\n"
        f"👤 O'quvchilar soni: <b>{roster_count}</b> ta\n"
        f"📲 Botga ulangan o'quvchilar: <b>{linked_count}</b> ta\n"
        f"📢 Telegram guruh: {tg_status}\n"
        f"📋 Bog'langan imtihonlar: <b>{len(linked_exams)}</b> ta"
    )
    kb = group_detail_keyboard(group.id)
    if edit and isinstance(target, CallbackQuery):
        await _safe_edit_or_send(target, text, reply_markup=kb)
    elif isinstance(target, CallbackQuery) and target.message is not None:
        await target.message.answer(text, reply_markup=kb)
    elif isinstance(target, Message):
        await target.answer(text, reply_markup=kb)


@router.message(F.text.in_({"👥 Guruhlar", "👥 Mening guruhlarim"}))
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


@router.callback_query(F.data.startswith("group:filter:"))
async def cb_group_filter(callback: CallbackQuery, state: FSMContext) -> None:
    await state.clear()
    category = callback.data.split(":", 2)[2]
    await _show_groups_list(
        callback,
        callback.from_user.id,
        callback.from_user.full_name or "",
        edit=True,
        category=category,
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
    await message.answer(
        f"🏷 <b>{html.escape(name)}</b> uchun guruh toifasini tanlang (ixtiyoriy):",
        reply_markup=group_category_picker_keyboard(group_id, allow_skip=True),
    )


@router.callback_query(F.data.startswith("group:classify:"))
async def cb_group_classify(callback: CallbackQuery, state: FSMContext) -> None:
    group_id = int(callback.data.split(":")[2])
    teacher_id = await _actor_teacher_id(callback)
    await state.clear()
    async with async_session_factory() as session:
        group = await get_group(session, group_id=group_id, teacher_id=teacher_id)
    if not group:
        await callback.answer("❌ Guruh topilmadi.")
        return
    await _safe_edit_or_send(
        callback,
        f"🏷 <b>{html.escape(group.name)}</b> uchun toifani tanlang:",
        reply_markup=group_category_picker_keyboard(group_id, allow_skip=True),
    )
    await callback.answer()


@router.callback_query(F.data.startswith("group:setcat:"))
async def cb_group_set_category(callback: CallbackQuery, state: FSMContext) -> None:
    parts = callback.data.split(":", 3)
    group_id = int(parts[2])
    category = parts[3] if len(parts) > 3 else "Boshqa"
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        group = await update_group_classification(
            session, group_id=group_id, teacher_id=teacher_id, category=category
        )
        await session.commit()
    if not group:
        await callback.answer("❌ Guruh topilmadi.")
        return

    await state.set_state(GroupManagement.waiting_for_group_schedule)
    await state.update_data(manage_group_id=group_id)
    badge = group_category_badge(group.category)
    await _safe_edit_or_send(
        callback,
        f"✅ Toifa saqlandi: <b>{html.escape(badge)}</b>\n\n"
        "🗓 Dars jadvali izohini kiriting (ixtiyoriy, masalan: <i>Dush-Chor-Jum 14:00</i>) "
        "yoki <b>O'tkazib yuborish</b> tugmasini bosing:",
        reply_markup=group_schedule_skip_keyboard(group_id),
    )
    await callback.answer("✅ Toifa saqlandi")


@router.callback_query(F.data.startswith("group:sched_skip:"))
async def cb_group_schedule_skip(callback: CallbackQuery, state: FSMContext) -> None:
    group_id = int(callback.data.split(":")[2])
    await state.clear()
    await _show_group_detail(callback, group_id, edit=True)
    await callback.answer()


@router.message(GroupManagement.waiting_for_group_schedule)
async def process_group_schedule(message: Message, state: FSMContext) -> None:
    note = (message.text or "").strip()
    if note == "❌ Bekor qilish":
        await state.clear()
        await message.answer("Bekor qilindi.", reply_markup=MAIN_MENU_KEYBOARD)
        return
    data = await state.get_data()
    group_id = int(data.get("manage_group_id") or 0)
    if not group_id:
        await state.clear()
        await message.answer("❌ Guruh topilmadi.", reply_markup=MAIN_MENU_KEYBOARD)
        return

    teacher_id = await _actor_teacher_id(message)
    async with async_session_factory() as session:
        group = await update_group_classification(
            session, group_id=group_id, teacher_id=teacher_id, schedule_note=note
        )
        await session.commit()

    await state.clear()
    if not group:
        await message.answer("❌ Guruh topilmadi.", reply_markup=MAIN_MENU_KEYBOARD)
        return
    await message.answer(
        f"✅ Dars jadvali saqlandi: <b>{html.escape(note)}</b>",
        reply_markup=MAIN_MENU_KEYBOARD,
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
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        group = await get_group(session, group_id=group_id, teacher_id=teacher_id)
    if not group:
        await callback.answer("❌ Guruh topilmadi.")
        return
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
    teacher_id = await _actor_teacher_id(message)
    async with async_session_factory() as session:
        group = await rename_group(
            session, group_id=group_id, new_name=new_name, teacher_id=teacher_id
        )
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
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        group = await get_group(session, group_id=group_id, teacher_id=teacher_id)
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

    teacher_id = await _actor_teacher_id(message)
    async with async_session_factory() as session:
        group = await update_group_roster(
            session, group_id=group_id, roster=roster, teacher_id=teacher_id
        )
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
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        group = await get_group(session, group_id=group_id, teacher_id=teacher_id)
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
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        deleted = await delete_group(session, group_id=group_id, teacher_id=teacher_id)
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


@router.message(F.text.in_({"📝 Yangi imtihon", "➕ Yangi imtihon"}))
async def new_exam(message: Message, state: FSMContext) -> None:
    await state.clear()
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
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        group = await get_group(session, group_id=group_id, teacher_id=teacher_id)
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
    elif preset == "custom_count":
        await state.set_state(ExamCreation.waiting_custom_spec)
        await _safe_edit_or_send(
            callback,
            "✏️ <b>Savollar sonini kiriting:</b>\n"
            "• Faqat yopiq (A-D): <code>15</code>, <code>20</code>, <code>25</code>, <code>35</code>, <code>40</code>\n"
            "• Yopiq + ochiq: <code>25+5</code> (25 ta A-D va 5 ta ochiq)",
            reply_markup=None,
        )
    elif preset == "auto_key":
        await state.set_state(ExamCreation.waiting_auto_key_text)
        await _safe_edit_or_send(
            callback,
            "⚡ <b>Kalitdan avto-yaratish</b>\n\n"
            "Javob kalitini yuboring — savollar soni va turi avtomatik aniqlanadi:\n"
            "Masalan: <i>1:A 2:B 3:C ... 35:D</i>\n"
            "Yoki 2 variant:\n<i>V1: 1A 2B ...\nV2: 1C 2D ...</i>",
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


@router.message(ExamCreation.waiting_custom_spec)
async def process_custom_spec(message: Message, state: FSMContext) -> None:
    raw = (message.text or "").strip()
    if raw == "❌ Bekor qilish":
        await state.clear()
        await message.answer("Bekor qilindi.", reply_markup=MAIN_MENU_KEYBOARD)
        return
    try:
        sections, closed_count, open_count = parse_custom_question_spec(raw)
    except ValueError as exc:
        await message.answer(f"⚠️ {html.escape(str(exc))}")
        return

    data = await state.get_data()
    data["sections_json"] = sections
    data["closed_count"] = closed_count
    data["open_count"] = open_count
    await state.update_data(**data)
    await state.set_state(ExamCreation.waiting_answer_key_method)
    summary = (
        f"{closed_count} ta yopiq + {open_count} ta ochiq"
        if open_count > 0
        else f"{closed_count} ta yopiq (A-D)"
    )
    await message.answer(
        f"✅ Tuzilma tanlandi: <b>{summary}</b>\n\nJavob kalitini qanday kiritmoqchimisiz?",
        reply_markup=answer_key_method_keyboard(),
    )


@router.message(ExamCreation.waiting_auto_key_text)
async def process_auto_key_text(message: Message, state: FSMContext) -> None:
    raw = (message.text or "").strip()
    if raw == "❌ Bekor qilish":
        await state.clear()
        await message.answer("Bekor qilindi.", reply_markup=MAIN_MENU_KEYBOARD)
        return
    if not raw:
        await message.answer("Iltimos, javob kalitini matn ko'rinishida yuboring:")
        return

    multi = _parse_multi_variant_key_text(raw)
    if multi:
        answer_key = multi.get("1") or next(iter(multi.values()))
        variants_json: dict[str, dict[str, Any]] | None = multi
    else:
        answer_key = _parse_answer_key_text(raw)
        variants_json = None

    sections, closed_count, open_count = infer_sections_from_answer_key(answer_key)
    if not sections:
        await message.answer(
            "⚠️ Javob kaliti aniqlanmadi. Masalan: <i>1:A 2:B 3:C ... 35:D</i> ko'rinishida yuboring:"
        )
        return

    data = await state.get_data()
    data["sections_json"] = sections
    data["closed_count"] = closed_count
    data["open_count"] = open_count
    await _finalize_exam(message, state, data, answer_key, variants_json=variants_json)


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
    await state.update_data(edit_exam_id=None, edit_variant=None)
    await state.set_state(ExamCreation.waiting_answer_key_text)
    if callback.message is not None:
        if hasattr(callback.message, "edit_reply_markup"):
            try:
                await callback.message.edit_reply_markup(reply_markup=None)
            except Exception:  # noqa: BLE001
                pass
        await callback.message.answer(
            "Javob kalitini matn sifatida yuboring (Variant 1 yoki V1 va V2 birgalikda).\n"
            "Masalan: <i>1A 2B 3C ... 36a: 1/2, 36b: 2√2</i>\n"
            "Ikki variant uchun:\n"
            "<i>V1: 1A 2B 3C\nV2: 1C 2D 3A</i>",
            reply_markup=CANCEL_KEYBOARD,
        )
    await callback.answer()


@router.callback_query(
    ExamCreation.waiting_answer_key_method, F.data == "akey:scan"
)
async def akey_scan(callback: CallbackQuery, state: FSMContext) -> None:
    await state.update_data(edit_exam_id=None, edit_variant=None)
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
    multi = _parse_multi_variant_key_text(raw)
    if multi:
        answer_key = multi.get("1") or next(iter(multi.values()))
        await _finalize_exam(message, state, data, answer_key, variants_json=multi)
    else:
        answer_key = _parse_answer_key_text(raw)
        await _finalize_exam(message, state, data, answer_key)


async def _finalize_exam(
    message: Message,
    state: FSMContext,
    data: dict[str, Any],
    answer_key: dict[str, Any],
    *,
    variants_json: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Create the exam record, generate PDF + template_map, and show dashboard."""
    teacher = await _ensure_teacher(message.from_user.id, message.from_user.full_name or "")

    safe_title = _safe_filename(data["title"], fallback="exam")

    async with async_session_factory() as session:
        linked_chat = None
        if data.get("group_id"):
            grp = await get_group(
                session, group_id=int(data["group_id"]), teacher_id=teacher.id
            )
            if grp and grp.telegram_chat_id is not None:
                linked_chat = grp.telegram_chat_id
        exam = await create_exam(
            session,
            teacher_id=teacher.id,
            title=data["title"],
            group_id=data.get("group_id"),
            group_name=data.get("group_name"),
            closed_count=data.get("closed_count", 0),
            open_count=data.get("open_count", 0),
            answer_key_json=answer_key,
            variants_json=variants_json,
            sections_json=data.get("sections_json", []),
            roster_json=data.get("roster_json") or None,
            telegram_chat_id=linked_chat,
        )
        await session.commit()
        exam_id = exam.id
        variants_line = _format_variants_status(exam)
        grading_line = _format_grading_mode_line(exam)
        available_variants = exam.available_variants
        tg_status = "✅ Ulangan" if linked_chat is not None else "➖ Ulanmagan"

    # Compute template_map inside a temp dir so no PDF lingers on disk
    try:
        with tempfile.TemporaryDirectory(prefix="titul_pdf_") as tmpdir:
            output_path = os.path.join(tmpdir, f"exam_{safe_title}_sheet.pdf")
            template_map = generate_exam_sheet(
                exam_id=exam_id,
                title=data["title"],
                group_name=data.get("group_name") or "",
                sections=data.get("sections_json", []),
                output_pdf_path=output_path,
                variant="1",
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
        f"Guruh: {html.escape(data.get('group_name') or '—')}\n"
        f"{grading_line}\n"
        f"{variants_line}\n"
        f"📢 Telegram guruh: {tg_status}",
        reply_markup=exam_dashboard_keyboard(
            exam_id,
            webapp_url=settings.WEBAPP_URL,
            variants=available_variants,
        ),
    )


@router.callback_query(F.data.startswith("dashboard:open:"))
async def cb_dashboard_open(callback: CallbackQuery, state: FSMContext) -> None:
    exam_id = int(callback.data.split(":")[2])
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
        review_count = (
            len(await get_review_queue(session, exam_id=exam_id)) if exam else 0
        )
        linked_chat = (
            await resolve_exam_chat_id(session, exam_id=exam_id) if exam else None
        )
    if not exam:
        await callback.answer("Imtihon topilmadi.")
        return
    await state.set_state(None)
    await state.update_data(active_exam_id=exam_id, scan_exam_id=exam_id)
    tg_status = "✅ Ulangan" if linked_chat is not None else "➖ Ulanmagan"
    await _safe_edit_or_send(
        callback,
        f"📋 Imtihon: <b>{html.escape(exam.title)}</b>\n"
        f"Guruh: {html.escape(exam.group_name or '—')}\n"
        f"{_format_grading_mode_line(exam)}\n"
        f"{_format_variants_status(exam)}\n"
        f"📢 Telegram guruh: {tg_status}",
        reply_markup=exam_dashboard_keyboard(
            exam_id,
            webapp_url=settings.WEBAPP_URL,
            review_count=review_count,
            variants=exam.available_variants,
        ),
    )
    await callback.answer()


async def _send_exam_pdf(
    callback: CallbackQuery, exam: Any, target: str = "1"
) -> None:
    """Generate and send single-variant or combined multi-page PDF without leaving files on disk."""
    exam_id = int(exam.id)
    safe_base = _safe_filename(exam.title, fallback=f"exam_{exam_id}")

    with tempfile.TemporaryDirectory(prefix="titul_pdf_") as tmpdir:
        if target == "all":
            variants_to_print = list(exam.available_variants)
            for v in ("1", "2"):
                if v not in variants_to_print:
                    variants_to_print.append(v)
            variants_to_print = sorted(set(variants_to_print), key=int)
            tag = "_".join(f"V{v}" for v in variants_to_print)
            output_path = os.path.join(tmpdir, f"exam_{exam_id}_{tag}.pdf")
            template_map = generate_multi_variant_sheets(
                exam_id=exam_id,
                title=exam.title,
                group_name=exam.group_name or "",
                sections=exam.sections_json or [],
                output_pdf_path=output_path,
                variants=variants_to_print,
            )
            safe_pdf_name = f"{safe_base}_{tag}.pdf"
            combo = " + ".join(f"V{v}" for v in variants_to_print)
            caption = f"📚 Titul varaq PDF ({combo}, {len(variants_to_print)} sahifa) tayyor."
        else:
            v_norm = normalize_variant(target)
            output_path = os.path.join(tmpdir, f"exam_{exam_id}_V{v_norm}.pdf")
            template_map = generate_exam_sheet(
                exam_id=exam_id,
                title=exam.title,
                group_name=exam.group_name or "",
                sections=exam.sections_json or [],
                output_pdf_path=output_path,
                variant=v_norm,
            )
            safe_pdf_name = (
                f"{safe_base}_V{v_norm}.pdf"
                if exam.has_multiple_variants or v_norm != "1"
                else f"{safe_base}.pdf"
            )
            caption = f"📄 Variant {v_norm} titul varaq PDF tayyor."

        pdf_bytes = Path(output_path).read_bytes()

    async with async_session_factory() as session:
        db_exam = await get_exam(session, exam_id=exam_id)
        if db_exam:
            db_exam.template_map_json = template_map
            await session.commit()

    if callback.message is not None:
        await callback.message.answer_document(
            BufferedInputFile(pdf_bytes, filename=safe_pdf_name),
            caption=caption,
        )


@router.callback_query(F.data.startswith("dashboard:pdf:"))
async def cb_dashboard_pdf(callback: CallbackQuery) -> None:
    exam_id = int(callback.data.split(":")[2])
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
    if not exam:
        await callback.answer("Imtihon topilmadi.")
        return

    if exam.has_multiple_variants:
        await _safe_edit_or_send(
            callback,
            f"📄 <b>PDF tanlang: {html.escape(exam.title)}</b>\n"
            f"{_format_variants_status(exam)}\n\n"
            "Qaysi variant titul varag'ini yaratmoqchisiz?",
            reply_markup=pdf_variant_picker_keyboard(exam_id, exam.available_variants),
        )
        await callback.answer()
        return

    try:
        await _send_exam_pdf(callback, exam, target="1")
    except Exception as exc:  # noqa: BLE001
        if callback.message is not None:
            await callback.message.answer(
                f"PDF yaratishda xatolik: {html.escape(str(exc))}"
            )
    await callback.answer()


@router.callback_query(F.data.startswith("pdf:menu:"))
async def cb_pdf_menu(callback: CallbackQuery) -> None:
    exam_id = int(callback.data.split(":")[2])
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
    if not exam:
        await callback.answer("Imtihon topilmadi.")
        return
    await _safe_edit_or_send(
        callback,
        f"📄 <b>PDF tanlang: {html.escape(exam.title)}</b>\n"
        f"{_format_variants_status(exam)}\n\n"
        "Variant 1, Variant 2 yoki ikkalasini bitta PDF qilib yuklab oling:",
        reply_markup=pdf_variant_picker_keyboard(exam_id, exam.available_variants),
    )
    await callback.answer()


@router.callback_query(F.data.startswith("dashboard:pdfv:"))
async def cb_dashboard_pdf_variant(callback: CallbackQuery) -> None:
    parts = callback.data.split(":")
    exam_id = int(parts[2])
    target = parts[3] if len(parts) > 3 else "1"
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
    if not exam:
        await callback.answer("Imtihon topilmadi.")
        return
    try:
        await _send_exam_pdf(callback, exam, target=target)
    except Exception as exc:  # noqa: BLE001
        if callback.message is not None:
            await callback.message.answer(
                f"PDF yaratishda xatolik: {html.escape(str(exc))}"
            )
    await callback.answer()


@router.callback_query(F.data.startswith("dashboard:variants:"))
async def cb_dashboard_variants(callback: CallbackQuery, state: FSMContext) -> None:
    exam_id = int(callback.data.split(":")[2])
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
    if not exam:
        await callback.answer("Imtihon topilmadi.")
        return
    await state.set_state(None)
    await state.update_data(active_exam_id=exam_id, scan_exam_id=exam_id)
    vmap = exam.get_variants_map()
    await _safe_edit_or_send(
        callback,
        f"🔀 <b>Variantlar: {html.escape(exam.title)}</b>\n"
        f"{_format_variants_status(exam)}\n\n"
        "Qo'shish yoki tahrirlash uchun variantni tanlang:",
        reply_markup=variants_menu_keyboard(exam_id, vmap),
    )
    await callback.answer()


async def _prompt_variant_text_input(
    callback: CallbackQuery,
    state: FSMContext,
    exam_id: int,
    variant: str,
    exam_title: str | None = None,
) -> None:
    """Immediately ask the teacher to paste/type the Variant X answer key text."""
    await state.set_state(ExamCreation.waiting_for_new_answer_key)
    await state.update_data(
        edit_exam_id=exam_id,
        edit_variant=variant,
        active_exam_id=exam_id,
        scan_exam_id=exam_id,
    )
    title_suffix = f" — <b>{html.escape(exam_title)}</b>" if exam_title else ""
    if callback.message is not None:
        await callback.message.answer(
            f"🔑 <b>Variant {variant} javob kaliti</b>{title_suffix}\n\n"
            "Javob kalitini matn ko'rinishida yuboring.\n"
            "Masalan: <i>1A 2B 3C ... 36a: 1/2, 38b: [1; 3)</i>",
            reply_markup=CANCEL_KEYBOARD,
        )


@router.callback_query(F.data.startswith("variant:edit:"))
async def cb_variant_edit(callback: CallbackQuery, state: FSMContext) -> None:
    parts = callback.data.split(":")
    exam_id = int(parts[2])
    variant = normalize_variant(parts[3] if len(parts) > 3 else "1")
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
    if not exam:
        await callback.answer("Imtihon topilmadi.")
        return
    await _prompt_variant_text_input(
        callback, state, exam_id, variant, exam_title=exam.title
    )
    await callback.answer()


@router.callback_query(F.data.startswith("variant:text:"))
async def cb_variant_text(callback: CallbackQuery, state: FSMContext) -> None:
    parts = callback.data.split(":")
    exam_id = int(parts[2])
    variant = normalize_variant(parts[3] if len(parts) > 3 else "1")
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
    if not exam:
        await callback.answer("Imtihon topilmadi.")
        return
    await _prompt_variant_text_input(
        callback, state, exam_id, variant, exam_title=exam.title
    )
    await callback.answer()


@router.callback_query(F.data.startswith("dashboard:scan:"))
async def cb_dashboard_scan(callback: CallbackQuery, state: FSMContext) -> None:
    exam_id = int(callback.data.split(":")[2])
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
    if not exam:
        await callback.answer("Imtihon topilmadi.")
        return
    await state.set_state(None)
    await state.update_data(active_exam_id=exam_id, scan_exam_id=exam_id)
    await _safe_edit_or_send(
        callback,
        "📸 O'quvchilarning titul varaqlarini yuboring "
        "(bitta rasm, albom yoki ko'p sahifali PDF).",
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
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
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

    teacher_id = await _actor_teacher_id(message)
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=int(exam_id), teacher_id=teacher_id)
        if not exam:
            await state.clear()
            await message.answer("❌ Imtihon topilmadi.", reply_markup=MAIN_MENU_KEYBOARD)
            return
        exam.roster_json = roster
        group_synced = False
        if exam.group_id:
            group = await update_group_roster(
                session, group_id=exam.group_id, roster=roster, teacher_id=teacher_id
            )
            group_synced = group is not None
        await session.commit()
        title = exam.title
        group_name = exam.group_name
        available_variants = exam.available_variants
        variants_line = _format_variants_status(exam)

    await state.clear()
    await state.update_data(active_exam_id=int(exam_id), scan_exam_id=int(exam_id))
    synced_line = (
        "\n👥 Guruh ro'yxati ham yangilandi." if group_synced else ""
    )
    await message.answer(
        f"✅ Ro'yxat saqlandi: <b>{len(roster)}</b> ta o'quvchi.\n"
        f"📋 Imtihon: {html.escape(title)}\n"
        f"Guruh: {html.escape(group_name or '—')}\n"
        f"{variants_line}{synced_line}",
        reply_markup=exam_dashboard_keyboard(
            int(exam_id),
            webapp_url=settings.WEBAPP_URL,
            variants=available_variants,
        ),
    )


@router.callback_query(F.data.startswith("dashboard:rename:"))
async def cb_dashboard_rename(callback: CallbackQuery, state: FSMContext) -> None:
    exam_id = int(callback.data.split(":")[2])
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
    if not exam:
        await callback.answer("Imtihon topilmadi.")
        return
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
    teacher_id = await _actor_teacher_id(message)
    async with async_session_factory() as session:
        exam = await rename_exam(
            session, exam_id=exam_id, new_title=new_title, teacher_id=teacher_id
        )
        await session.commit()

    await state.clear()
    if not exam:
        await message.answer("❌ Imtihon topilmadi.", reply_markup=MAIN_MENU_KEYBOARD)
        return

    await message.answer(
        f"✅ Imtihon nomi yangilandi: <b>{html.escape(exam.title)}</b>\n"
        f"Guruh: {html.escape(exam.group_name or '—')}\n"
        f"{_format_variants_status(exam)}",
        reply_markup=exam_dashboard_keyboard(
            exam.id,
            webapp_url=settings.WEBAPP_URL,
            variants=exam.available_variants,
        ),
    )


@router.callback_query(F.data.startswith("dashboard:editkey:"))
async def cb_dashboard_editkey(callback: CallbackQuery, state: FSMContext) -> None:
    exam_id = int(callback.data.split(":")[2])
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
    if not exam:
        await callback.answer("Imtihon topilmadi.")
        return
    await state.set_state(ExamCreation.waiting_for_new_answer_key)
    await state.update_data(edit_exam_id=exam_id, edit_variant="1")
    if callback.message is not None:
        await callback.message.answer(
            "🔑 <b>Variant 1</b> yangi javob kalitini matn ko'rinishida yuboring.\n"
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

    data = await state.get_data()
    exam_id = int(data["edit_exam_id"])
    edit_variant = normalize_variant(data.get("edit_variant", "1"))
    teacher_id = await _actor_teacher_id(message)
    multi = _parse_multi_variant_key_text(raw)

    if multi:
        async with async_session_factory() as session:
            exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
            if not exam:
                await state.clear()
                await message.answer("❌ Imtihon topilmadi.", reply_markup=MAIN_MENU_KEYBOARD)
                return
            for v_key, v_answers in multi.items():
                exam = await set_exam_variant_key(
                    session,
                    exam_id=exam_id,
                    variant=v_key,
                    answer_key=v_answers,
                    teacher_id=teacher_id,
                )
            submissions = await get_submissions_by_exam(session, exam_id=exam_id)
            await session.commit()
            title = exam.title
            group_name = exam.group_name
            variants_line = _format_variants_status(exam)
            submission_count = len(submissions)
        saved_label = "✅ Kalit saqlandi"
    else:
        new_key = _parse_answer_key_text(raw)
        if not new_key.get("closed") and not new_key.get("open"):
            await message.answer(
                "Javob kaliti topilmadi. Masalan: <i>1A 2B 3C</i> ko'rinishida yuboring:"
            )
            return

        async with async_session_factory() as session:
            exam = await set_exam_variant_key(
                session,
                exam_id=exam_id,
                variant=edit_variant,
                answer_key=new_key,
                teacher_id=teacher_id,
            )
            if not exam:
                await state.clear()
                await message.answer("❌ Imtihon topilmadi.", reply_markup=MAIN_MENU_KEYBOARD)
                return
            submissions = await get_submissions_by_exam(session, exam_id=exam_id)
            await session.commit()
            title = exam.title
            group_name = exam.group_name
            variants_line = _format_variants_status(exam)
            submission_count = len(submissions)
        saved_label = f"✅ Kalit saqlandi (Variant {edit_variant})"

    await state.set_state(None)
    await state.set_data({"active_exam_id": exam_id, "scan_exam_id": exam_id})
    hint = (
        f"\n\n🔄 Yangi kalit bo'yicha {submission_count} ta varaqni qayta "
        "hisoblash mumkin."
        if submission_count
        else "\n\nHali skanerlangan varaq yo'q."
    )
    await message.answer(
        f"{saved_label}: <b>{html.escape(title)}</b>\n"
        f"Guruh: {html.escape(group_name or '—')}\n"
        f"{variants_line}{hint}",
        reply_markup=regrade_offer_keyboard(exam_id, submission_count),
    )


@router.callback_query(F.data.startswith("regrade:run:"))
async def cb_regrade_run(callback: CallbackQuery, state: FSMContext) -> None:
    """Optional 1-tap bulk re-grade after the answer key changed."""
    exam_id = int(callback.data.split(":")[2])
    teacher_id = await _actor_teacher_id(callback)

    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
        if not exam:
            await callback.answer("❌ Imtihon topilmadi.")
            return
        updated_subs = await regrade_exam_submissions(
            session,
            exam_id=exam_id,
            teacher_id=teacher_id,
        )
        await session.commit()
        refreshed = await get_submissions_by_exam(session, exam_id=exam_id)
        title = exam.title
        available_variants = exam.available_variants

    await state.set_state(None)
    await state.update_data(active_exam_id=exam_id, scan_exam_id=exam_id)

    from app.services.export_service import format_regrade_summary

    text = format_regrade_summary(exam, refreshed, len(updated_subs))
    await _safe_edit_or_send(
        callback,
        text,
        reply_markup=exam_dashboard_keyboard(
            exam_id,
            webapp_url=settings.WEBAPP_URL,
            variants=available_variants,
        ),
    )
    await callback.answer(f"✅ {title}: qayta hisoblandi")


@router.callback_query(F.data.startswith("dashboard:analytics:"))
async def cb_dashboard_analytics(callback: CallbackQuery, state: FSMContext) -> None:
    """Show class statistics + question-level item analysis for one exam."""
    exam_id = int(callback.data.split(":")[2])
    teacher_id = await _actor_teacher_id(callback)

    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
        submissions = (
            await get_submissions_by_exam(session, exam_id=exam_id) if exam else []
        )

    if not exam:
        await callback.answer("❌ Imtihon topilmadi.")
        return

    await state.set_state(None)
    await state.update_data(active_exam_id=exam_id, scan_exam_id=exam_id)

    from app.services.export_service import (
        format_exam_analytics,
        render_analytics_png,
    )

    await _safe_edit_or_send(
        callback,
        format_exam_analytics(exam, submissions),
        reply_markup=exam_analytics_keyboard(exam_id),
    )
    if submissions and callback.message is not None:
        try:
            chart_png = await asyncio.to_thread(
                render_analytics_png, exam, submissions
            )
            safe_name = _safe_filename(exam.title, fallback=f"exam_{exam_id}")
            await callback.message.answer_photo(
                BufferedInputFile(chart_png, filename=f"{safe_name}_tahlil.png"),
                caption=safe_caption(
                    f"📊 <b>Vizual tahlil: {html.escape(exam.title)}</b>\n"
                    "Yuqorida: ball taqsimoti • Pastda: savollar bo'yicha aniqlik (%)"
                ),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Visual analytics PNG render failed for exam %s: %s", exam_id, exc)
    await callback.answer()


async def get_exam_submissions(session: Any, exam_id: int) -> list[Any]:
    from app.db.repository import get_submissions_by_exam

    return await get_submissions_by_exam(session, exam_id=exam_id)


# ---------------------------------------------------------------------------
# Phase 3 — Telegram Group/Channel Linking, Leaderboard & Student Delivery
# ---------------------------------------------------------------------------


def _extract_forwarded_chat_id(message: Message) -> int | None:
    """Extract source chat ID from a forwarded group/channel message (Aiogram 3)."""
    fwd_chat = getattr(message, "forward_from_chat", None)
    if fwd_chat is not None and getattr(fwd_chat, "id", None) is not None:
        return int(fwd_chat.id)
    origin = getattr(message, "forward_origin", None)
    if origin is not None:
        chat = getattr(origin, "chat", None) or getattr(origin, "sender_chat", None)
        if chat is not None and getattr(chat, "id", None) is not None:
            return int(chat.id)
    return None


@router.message(Command("link_group"))
async def cmd_link_group(message: Message, state: FSMContext) -> None:
    """Link the current Telegram group/supergroup to a teacher's StudentGroup/Exam."""
    chat_type = getattr(message.chat, "type", "private")
    if chat_type == "private":
        await message.answer(
            "🔗 <b>Telegram guruh yoki kanalni ulashning 3 usuli:</b>\n\n"
            "1️⃣ Botni guruhingizga qo'shing va guruh ichida <code>/link_group</code> yozing\n"
            "2️⃣ Guruh/imtihon menyusidan <b>🔗 Telegram guruh ulash</b> ni bosib "
            "guruhdan xabar <b>forward</b> qiling\n"
            "3️⃣ Yoki kanal <code>@username</code> / <code>-100...</code> ID sini yuboring."
        )
        return

    if message.from_user is None:
        return

    chat_id = int(message.chat.id)
    teacher = await _ensure_teacher(
        message.from_user.id, message.from_user.full_name or ""
    )
    async with async_session_factory() as session:
        groups = await list_groups(session, teacher_id=teacher.id)
        if len(groups) == 1:
            grp = await link_group_chat(
                session, group_id=groups[0].id, telegram_chat_id=chat_id
            )
            await session.commit()
            await message.answer(
                f"✅ Bu Telegram guruh <b>{html.escape(grp.name)}</b> guruhiga ulandi!"
            )
            return
        if len(groups) > 1:
            await message.answer(
                "🔗 Ushbu Telegram guruhni qaysi o'quvchi guruhiga ulaymiz?",
                reply_markup=link_chat_picker_keyboard(groups, chat_id),
            )
            return
        exams = await get_exams_by_teacher(session, teacher_id=teacher.id)
        if exams:
            ex = await link_exam_chat(
                session, exam_id=exams[0].id, telegram_chat_id=chat_id
            )
            await session.commit()
            await message.answer(
                f"✅ Bu Telegram guruh <b>{html.escape(ex.title)}</b> imtihoniga ulandi!"
            )
            return

    await message.answer(
        "⚠️ Sizda hali yaratilgan guruh yoki imtihon yo'q. "
        "Avval botga shaxsiy xabarda guruh yoki imtihon yarating."
    )


@router.callback_query(F.data.startswith("linkchat:group:"))
async def cb_linkchat_group_pick(callback: CallbackQuery) -> None:
    parts = callback.data.split(":")
    group_id = int(parts[2])
    chat_id = int(parts[3])
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        grp = await link_group_chat(
            session,
            group_id=group_id,
            telegram_chat_id=chat_id,
            teacher_id=teacher_id,
        )
        await session.commit()
    if not grp:
        await callback.answer("❌ Guruh topilmadi.")
        return
    await _safe_edit_or_send(
        callback,
        f"✅ Telegram guruh <b>{html.escape(grp.name)}</b> guruhiga ulandi!",
        reply_markup=None,
    )
    await callback.answer("✅ Ulandi")


async def _prompt_chat_link(
    callback: CallbackQuery,
    state: FSMContext,
    *,
    target_type: str,
    target_id: int,
    label: str,
) -> None:
    await state.set_state(GroupManagement.waiting_for_chat_link)
    await state.update_data(
        link_target_type=target_type,
        link_target_id=target_id,
    )
    if callback.message is not None:
        await callback.message.answer(
            f"🔗 <b>{html.escape(label)}</b> uchun Telegram guruh/kanal ulash:\n\n"
            "• Guruh yoki kanaldan istalgan xabarni shu yerga <b>forward</b> qiling,\n"
            "• Yoki <code>@kanal_username</code> / <code>-100...</code> chat ID yuboring,\n"
            "• Yoki botni guruhga qo'shib ichida <code>/link_group</code> yozing.",
            reply_markup=CANCEL_KEYBOARD,
        )
    await callback.answer()


@router.callback_query(F.data.startswith("group:linkchat:"))
async def cb_group_linkchat(callback: CallbackQuery, state: FSMContext) -> None:
    group_id = int(callback.data.split(":")[2])
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        group = await get_group(session, group_id=group_id, teacher_id=teacher_id)
    if not group:
        await callback.answer("❌ Guruh topilmadi.")
        return
    await _prompt_chat_link(
        callback,
        state,
        target_type="group",
        target_id=group_id,
        label=f"Guruh: {group.name}",
    )


@router.callback_query(F.data.startswith("exam:linkchat:"))
async def cb_exam_linkchat(callback: CallbackQuery, state: FSMContext) -> None:
    exam_id = int(callback.data.split(":")[2])
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
    if not exam:
        await callback.answer("❌ Imtihon topilmadi.")
        return
    await _prompt_chat_link(
        callback,
        state,
        target_type="exam",
        target_id=exam_id,
        label=f"Imtihon: {exam.title}",
    )


@router.message(GroupManagement.waiting_for_chat_link)
async def process_chat_link_input(
    message: Message, state: FSMContext, bot: Any = None
) -> None:
    text = (message.text or "").strip()
    if text == "❌ Bekor qilish":
        await state.clear()
        await message.answer("Bekor qilindi.", reply_markup=MAIN_MENU_KEYBOARD)
        return

    bot = bot or getattr(message, "bot", None)
    resolved_chat_id: int | None = _extract_forwarded_chat_id(message)

    if resolved_chat_id is None and text:
        if re.fullmatch(r"-?\d{5,20}", text):
            resolved_chat_id = int(text)
        elif text.startswith("@") and len(text) >= 4 and bot is not None:
            try:
                chat_info = await bot.get_chat(text)
                resolved_chat_id = int(chat_info.id)
            except (TelegramAPIError, Exception) as exc:  # noqa: BLE001
                logger.warning("Failed to resolve chat %s: %s", text, exc)
                await message.answer(
                    f"❌ <code>{html.escape(text)}</code> topilmadi. "
                    "Bot kanalga/guruhga qo'shilganini tekshiring yoki xabar forward qiling:"
                )
                return

    if resolved_chat_id is None:
        await message.answer(
            "Iltimos, guruh/kanaldan xabar <b>forward</b> qiling yoki "
            "<code>@username</code> / <code>-100...</code> chat ID yuboring:"
        )
        return

    data = await state.get_data()
    target_type = data.get("link_target_type", "exam")
    target_id = int(data["link_target_id"])
    teacher_id = await _actor_teacher_id(message)

    async with async_session_factory() as session:
        if target_type == "group":
            grp = await link_group_chat(
                session,
                group_id=target_id,
                telegram_chat_id=resolved_chat_id,
                teacher_id=teacher_id,
            )
            await session.commit()
            if not grp:
                await state.clear()
                await message.answer("❌ Guruh topilmadi.", reply_markup=MAIN_MENU_KEYBOARD)
                return
            await state.clear()
            await message.answer(
                f"✅ Telegram guruh ulandi (ID: <code>{resolved_chat_id}</code>)!",
                reply_markup=MAIN_MENU_KEYBOARD,
            )
            await _show_group_detail(message, target_id, teacher_id=teacher_id)
            return

        exam = await link_exam_chat(
            session,
            exam_id=target_id,
            telegram_chat_id=resolved_chat_id,
            teacher_id=teacher_id,
        )
        await session.commit()
        if not exam:
            await state.clear()
            await message.answer("❌ Imtihon topilmadi.", reply_markup=MAIN_MENU_KEYBOARD)
            return
        variants_line = _format_variants_status(exam)
        available_variants = exam.available_variants
        title = exam.title
        group_name = exam.group_name

    await state.clear()
    await state.update_data(active_exam_id=target_id, scan_exam_id=target_id)
    await message.answer(
        f"✅ Telegram guruh ulandi (ID: <code>{resolved_chat_id}</code>)!\n\n"
        f"📋 Imtihon: <b>{html.escape(title)}</b>\n"
        f"Guruh: {html.escape(group_name or '—')}\n"
        f"{variants_line}\n"
        "📢 Telegram guruh: ✅ Ulangan",
        reply_markup=exam_dashboard_keyboard(
            target_id,
            webapp_url=settings.WEBAPP_URL,
            variants=available_variants,
        ),
    )


@router.callback_query(F.data.startswith("group:invite:"))
async def cb_group_invite_link(callback: CallbackQuery, bot: Any = None) -> None:
    """Share deep link so students can link their Telegram accounts to this group."""
    group_id = int(callback.data.split(":")[2])
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        group = await get_group(session, group_id=group_id, teacher_id=teacher_id)
        students = await list_students_by_group(session, group_id=group_id) if group else []
    if not group:
        await callback.answer("❌ Guruh topilmadi.")
        return

    bot = bot or getattr(callback, "bot", None)
    bot_username = "titul_bot"
    if bot is not None:
        try:
            me = await bot.get_me()
            if getattr(me, "username", None):
                bot_username = me.username
        except Exception:  # noqa: BLE001
            pass

    deep_link = f"https://t.me/{bot_username}?start=join_{group.id}"
    linked_count = sum(1 for s in students if s.telegram_user_id is not None)
    if callback.message is not None:
        await callback.message.answer(
            f"📲 <b>{html.escape(group.name)} — O'quvchilarni ulash havolasi</b>\n\n"
            f"Ulangan o'quvchilar: <b>{linked_count}</b> ta\n\n"
            f"Quyidagi havolani o'quvchilarga yuboring (bosib ismini tasdiqlaydi):\n"
            f"<code>{html.escape(deep_link)}</code>"
        )
    await callback.answer()


@router.callback_query(F.data.startswith("publish:group:"))
async def cb_publish_to_group(callback: CallbackQuery, bot: Any = None) -> None:
    """1-tap publish visual PNG leaderboard + Uzbek caption to the linked group."""
    exam_id = int(callback.data.split(":")[2])
    bot = bot or getattr(callback, "bot", None)
    teacher_id = await _actor_teacher_id(callback)

    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
        if not exam:
            await callback.answer("❌ Imtihon topilmadi.")
            return
        submissions = await get_submissions_by_exam(session, exam_id=exam_id)
        chat_id = await resolve_exam_chat_id(session, exam_id=exam_id)
        progress_deltas = await compute_student_progress_deltas(
            session, exam_id=exam_id
        )

    if not submissions:
        await callback.answer("⚠️ Hali tekshirilgan varaqlar yo'q.", show_alert=True)
        return

    if chat_id is None:
        await _safe_edit_or_send(
            callback,
            "⚠️ <b>Telegram guruh ulanmagan.</b>\n\n"
            "Avval guruhni ulang yoki <b>📋 Guruh uchun nusxa</b> tugmasi orqali "
            "poster + natijani shaxsiy chatga olib qo'lda uzating:",
            reply_markup=group_not_linked_keyboard(exam_id),
        )
        await callback.answer()
        return

    from app.services.export_service import (
        format_group_leaderboard_caption,
        render_leaderboard_png,
    )

    png_bytes = await asyncio.to_thread(
        render_leaderboard_png,
        exam,
        submissions,
        progress_deltas=progress_deltas,
    )
    caption = format_group_leaderboard_caption(
        exam, submissions, progress_deltas=progress_deltas
    )
    safe_name = _safe_filename(exam.title, fallback=f"exam_{exam_id}")
    photo = BufferedInputFile(png_bytes, filename=f"{safe_name}_reyting.png")

    try:
        await bot.send_photo(chat_id=chat_id, photo=photo, caption=caption)
    except (TelegramForbiddenError, TelegramBadRequest, TelegramAPIError) as exc:
        logger.warning("Group leaderboard publish failed (chat=%s): %s", chat_id, exc)
        if callback.message is not None:
            await callback.message.answer(
                "⚠️ <b>Guruhga yuborib bo'lmadi.</b>\n"
                "Bot guruh/kanalda admin ekanligini va xabar yuborish huquqiga ega "
                "ekanligini tekshiring.\n\n"
                "Yoki <b>📋 Guruh uchun nusxa</b> tugmasidan foydalaning:",
                reply_markup=group_not_linked_keyboard(exam_id),
            )
        await callback.answer("⚠️ Yuborishda xatolik")
        return

    if callback.message is not None:
        await callback.message.answer(
            f"✅ <b>{html.escape(exam.title)}</b> natijalari (PNG reyting + jadval) "
            "Telegram guruhga yuborildi!"
        )
    await callback.answer("✅ Guruhga yuborildi")


@router.callback_query(F.data.startswith("publish:copy:"))
async def cb_publish_copy_to_chat(callback: CallbackQuery) -> None:
    """Send the visual PNG leaderboard + caption directly to the teacher's private chat."""
    exam_id = int(callback.data.split(":")[2])
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
        if not exam:
            await callback.answer("❌ Imtihon topilmadi.")
            return
        submissions = await get_submissions_by_exam(session, exam_id=exam_id)
        progress_deltas = await compute_student_progress_deltas(
            session, exam_id=exam_id
        )

    if not submissions:
        await callback.answer("⚠️ Hali tekshirilgan varaqlar yo'q.", show_alert=True)
        return

    from app.services.export_service import (
        format_group_leaderboard_caption,
        render_leaderboard_png,
    )

    png_bytes = await asyncio.to_thread(
        render_leaderboard_png,
        exam,
        submissions,
        progress_deltas=progress_deltas,
    )
    caption = format_group_leaderboard_caption(
        exam, submissions, progress_deltas=progress_deltas
    )
    safe_name = _safe_filename(exam.title, fallback=f"exam_{exam_id}")

    if callback.message is not None:
        await callback.message.answer_photo(
            BufferedInputFile(png_bytes, filename=f"{safe_name}_reyting.png"),
            caption=caption,
        )
    await callback.answer("📋 Nusxa yuborildi")


@router.callback_query(F.data.startswith("publish:students:"))
async def cb_publish_students_confirm(callback: CallbackQuery) -> None:
    """Show linked-student count confirmation before direct personal delivery."""
    exam_id = int(callback.data.split(":")[2])
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
        if not exam:
            await callback.answer("❌ Imtihon topilmadi.")
            return
        submissions = await get_submissions_by_exam(session, exam_id=exam_id)
        linked_students = await get_linked_students_for_exam(session, exam_id=exam_id)

    if not submissions:
        await callback.answer("⚠️ Hali tekshirilgan varaqlar yo'q.", show_alert=True)
        return

    matched = sum(
        1
        for sub in submissions
        if match_submission_to_student(sub.student_name, linked_students) is not None
    )
    unlinked = len(submissions) - matched
    await _safe_edit_or_send(
        callback,
        f"📤 <b>O'quvchilarga shaxsiy natija yuborish</b>\n"
        f"📋 Imtihon: <b>{html.escape(exam.title)}</b>\n\n"
        f"📲 <b>{matched}</b> ta o'quvchi ulangan\n"
        f"⚠️ <b>{unlinked}</b> ta o'quvchi hali ulanmagan (jami {len(submissions)} ta ish).\n\n"
        "Har bir ulangan o'quvchiga uning tekshirilgan varag'i, balli va o'rni yuboriladi.",
        reply_markup=confirm_student_delivery_keyboard(
            exam_id, matched, group_id=exam.group_id
        ),
    )
    await callback.answer()


@router.callback_query(F.data.startswith("publish:students_go:"))
async def cb_publish_students_execute(
    callback: CallbackQuery, bot: Any = None
) -> None:
    """Throttled personal result delivery to each linked student."""
    exam_id = int(callback.data.split(":")[2])
    bot = bot or getattr(callback, "bot", None)
    teacher_id = await _actor_teacher_id(callback)

    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
        if not exam:
            await callback.answer("❌ Imtihon topilmadi.")
            return
        submissions = await get_submissions_by_exam(session, exam_id=exam_id)
        linked_students = await get_linked_students_for_exam(session, exam_id=exam_id)

    if not submissions:
        await callback.answer("⚠️ Hali tekshirilgan varaqlar yo'q.", show_alert=True)
        return

    from app.services.export_service import (
        _rank_submissions_for_leaderboard,
        format_student_personal_result,
    )

    ranked = _rank_submissions_for_leaderboard(exam, submissions)
    rasch_per_sub: dict[Any, dict[str, Any]] = {}
    if is_milliy_sertifikat_45(exam):
        answer_key = getattr(exam, "answer_key_json", None) or {}
        variants_map = (
            exam.get_variants_map() if hasattr(exam, "get_variants_map") else None
        )
        rasch_res = compute_rasch_1pl(
            submissions, answer_key, variants_map=variants_map
        )
        rasch_per_sub = rasch_res.get("per_submission", {})

    total_students = len(ranked)
    sent = 0
    unlinked = 0
    blocked = 0

    for rank, sub in enumerate(ranked, start=1):
        student = match_submission_to_student(sub.student_name, linked_students)
        if student is None or student.telegram_user_id is None:
            unlinked += 1
            continue

        caption = format_student_personal_result(
            exam,
            sub,
            rank=rank,
            total_students=total_students,
            rasch_explanation=rasch_per_sub.get(getattr(sub, "id", None)),
        )
        img_path = sub.annotated_image_path or ""
        cached_file_id = (getattr(sub, "telegram_file_id", None) or "").strip() or None
        try:
            if cached_file_id:
                await bot.send_document(
                    chat_id=int(student.telegram_user_id),
                    document=cached_file_id,
                    caption=caption,
                )
            elif img_path and os.path.exists(img_path):
                img_bytes = Path(img_path).read_bytes()
                sent_msg = await bot.send_document(
                    chat_id=int(student.telegram_user_id),
                    document=BufferedInputFile(
                        img_bytes,
                        filename=sub.renamed_filename or os.path.basename(img_path),
                    ),
                    caption=caption,
                )
                new_fid = extract_telegram_file_id(sent_msg)
                if new_fid:
                    async with async_session_factory() as session:
                        await set_submission_telegram_file_id(
                            session,
                            submission_id=int(sub.id),
                            telegram_file_id=new_fid,
                        )
                        await session.commit()
                safe_remove_file(img_path, getattr(sub, "raw_image_path", None))
            else:
                await bot.send_message(
                    chat_id=int(student.telegram_user_id),
                    text=caption,
                )
            sent += 1
        except TelegramForbiddenError:
            blocked += 1
        except TelegramAPIError as exc:
            logger.warning(
                "Failed sending personal result to student %s (%s): %s",
                student.id,
                student.telegram_user_id,
                exc,
            )
            blocked += 1

        if _STUDENT_DELIVERY_DELAY > 0:
            await asyncio.sleep(_STUDENT_DELIVERY_DELAY)

    report = (
        f"📤 <b>Shaxsiy natijalar yuborildi</b> ({html.escape(exam.title)})\n\n"
        f"✅ Yuborildi: {sent} ta | ⚠️ Ulanmagan: {unlinked} ta | 🚫 Bloklagan: {blocked} ta"
    )
    await _safe_edit_or_send(
        callback,
        report,
        reply_markup=back_to_exam_keyboard(exam_id),
    )
    await callback.answer(f"✅ {sent} ta yuborildi")


# ---------------------------------------------------------------------------
# 1-Tap Exam Clone (📋 Nusxalash)
# ---------------------------------------------------------------------------


@router.callback_query(F.data.startswith("dashboard:clone:"))
async def cb_dashboard_clone(callback: CallbackQuery, state: FSMContext) -> None:
    """Clone an exam's layout, grading mode, and linked group and prompt for a new key."""
    source_exam_id = int(callback.data.split(":")[2])
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        cloned = await clone_exam(
            session, source_exam_id=source_exam_id, teacher_id=teacher_id
        )
        if not cloned:
            await callback.answer("❌ Imtihon topilmadi.")
            return
        await session.commit()
        cloned_id = cloned.id
        cloned_title = cloned.title
        cloned_group = cloned.group_name or "—"
        cloned_sections = list(cloned.sections_json or [])
        grading_line = _format_grading_mode_line(cloned)

    # Pre-generate matching A4 template_map in a temp dir so uploads/pdfs stays clean
    try:
        safe_title = _safe_filename(cloned_title, fallback=f"exam_{cloned_id}")
        with tempfile.TemporaryDirectory(prefix="titul_pdf_") as tmpdir:
            out_pdf = os.path.join(tmpdir, f"exam_{cloned_id}_{safe_title}.pdf")
            template_map = generate_exam_sheet(
                exam_id=cloned_id,
                title=cloned_title,
                group_name=cloned_group if cloned_group != "—" else "",
                sections=cloned_sections,
                output_pdf_path=out_pdf,
                variant="1",
            )
        async with async_session_factory() as session:
            db_ex = await get_exam(session, exam_id=cloned_id)
            if db_ex:
                db_ex.template_map_json = template_map
                await session.commit()
    except Exception:  # noqa: BLE001
        pass

    await state.set_state(ExamCreation.waiting_for_new_answer_key)
    await state.update_data(
        edit_exam_id=cloned_id,
        edit_variant="1",
        active_exam_id=cloned_id,
        scan_exam_id=cloned_id,
    )
    if callback.message is not None:
        await callback.message.answer(
            f"📋 <b>Imtihon nusxalandi:</b> {html.escape(cloned_title)}\n"
            f"Guruh: {html.escape(cloned_group)}\n"
            f"{grading_line}\n\n"
            "🔑 Yangi imtihon uchun <b>javob kalitini</b> matn ko'rinishida yuboring:\n"
            "Masalan: <i>1A 2B 3C ...</i> (yoki <i>V1: ... \\n V2: ...</i>)",
            reply_markup=CANCEL_KEYBOARD,
        )
    await callback.answer("📋 Nusxalandi")


# ---------------------------------------------------------------------------
# Owner-Controlled Whitelist: /admin Panel (Strict Closed Access)
# ---------------------------------------------------------------------------


def _is_owner_admin(user_id: int | None) -> bool:
    return user_id is not None and int(user_id) in settings.admin_ids_set


async def _format_admin_panel_text() -> str:
    async with async_session_factory() as session:
        stats = await get_bot_usage_stats(session)
    return (
        "🛡 <b>Admin boshqaruv paneli</b>\n\n"
        f"👨‍🏫 O'qituvchilar: <b>{stats['teachers']}</b> ta\n"
        f"✅ Ruxsat etilganlar (whitelist): <b>{stats['allowed_users']}</b> ta\n"
        f"👥 Guruhlar: <b>{stats['groups']}</b> ta\n"
        f"📋 Imtihonlar: <b>{stats['exams']}</b> ta\n"
        f"📄 Tekshirilgan ishlar: <b>{stats['submissions']}</b> ta"
    )


@router.message(Command("admin"))
async def cmd_admin_panel(message: Message, state: FSMContext) -> None:
    """Owner-only ``/admin`` control panel."""
    if not _is_owner_admin(getattr(message.from_user, "id", None)):
        await message.answer("⛔ Bu buyruq faqat adminlar uchun.")
        return
    await state.clear()
    text = await _format_admin_panel_text()
    await message.answer(text, reply_markup=admin_panel_keyboard())


@router.callback_query(F.data == "admin:panel")
async def cb_admin_panel(callback: CallbackQuery, state: FSMContext) -> None:
    if not _is_owner_admin(getattr(callback.from_user, "id", None)):
        await callback.answer("⛔ Faqat adminlar uchun.", show_alert=True)
        return
    await state.clear()
    text = await _format_admin_panel_text()
    await _safe_edit_or_send(callback, text, reply_markup=admin_panel_keyboard())
    await callback.answer()


@router.callback_query(F.data == "admin:add")
async def cb_admin_add_user(callback: CallbackQuery, state: FSMContext) -> None:
    if not _is_owner_admin(getattr(callback.from_user, "id", None)):
        await callback.answer("⛔ Faqat adminlar uchun.", show_alert=True)
        return
    await state.set_state(AdminPanel.waiting_for_grant_target)
    if callback.message is not None:
        await callback.message.answer(
            "➕ Ruxsat beriladigan o'qituvchining Telegram <b>ID</b> sini "
            "(masalan: <code>123456789</code>) yoki <b>@username</b> ini yuboring:",
            reply_markup=CANCEL_KEYBOARD,
        )
    await callback.answer()


@router.message(AdminPanel.waiting_for_grant_target)
async def process_admin_grant_target(
    message: Message, state: FSMContext, bot: Any = None
) -> None:
    if not _is_owner_admin(getattr(message.from_user, "id", None)):
        await state.clear()
        await message.answer("⛔ Faqat adminlar uchun.")
        return

    raw = (message.text or "").strip()
    if raw == "❌ Bekor qilish":
        await state.clear()
        await message.answer("Bekor qilindi.", reply_markup=MAIN_MENU_KEYBOARD)
        return

    target_id: int | None = None
    target_username: str | None = None
    target_full_name: str | None = None
    first_token, *rest_tokens = raw.split(maxsplit=1)
    if first_token.lstrip("-").isdigit():
        target_id = int(first_token)
        if rest_tokens:
            target_full_name = rest_tokens[0].strip() or None
    elif first_token.startswith("@") and len(first_token) >= 3:
        target_username = first_token.lstrip("@").strip()
        if rest_tokens:
            target_full_name = rest_tokens[0].strip() or None
    else:
        await message.answer(
            "⚠️ Noto'g'ri format. Raqamli Telegram ID (<code>123456789</code>) "
            "yoki <code>@username</code> yuboring:"
        )
        return

    async with async_session_factory() as session:
        allowed = await grant_allowed_user(
            session,
            telegram_user_id=target_id,
            username=target_username,
            full_name=target_full_name,
            role="teacher",
        )
        if target_id is not None:
            existing_teacher = await get_teacher(session, telegram_id=target_id)
            if existing_teacher is None:
                await create_teacher(
                    session,
                    telegram_id=target_id,
                    full_name=target_full_name or f"Ustoz {target_id}",
                )
        await session.commit()

    await state.clear()
    label = (
        f"<code>{allowed.telegram_user_id}</code>"
        if allowed.telegram_user_id is not None
        else f"@{html.escape(str(allowed.username or ''))}"
    )
    await message.answer(
        f"✅ Ruxsat berildi: {label}",
        reply_markup=admin_panel_keyboard(),
    )

    bot = bot or getattr(message, "bot", None)
    if bot is not None and allowed.telegram_user_id is not None:
        try:
            await bot.send_message(
                chat_id=int(allowed.telegram_user_id),
                text=(
                    "🎉 Sizga botdan foydalanish uchun ruxsat berildi!\n"
                    "Boshlash uchun /start bosing."
                ),
                reply_markup=MAIN_MENU_KEYBOARD,
            )
        except Exception:  # noqa: BLE001
            pass


@router.callback_query(F.data == "admin:list")
async def cb_admin_list_users(callback: CallbackQuery) -> None:
    if not _is_owner_admin(getattr(callback.from_user, "id", None)):
        await callback.answer("⛔ Faqat adminlar uchun.", show_alert=True)
        return
    async with async_session_factory() as session:
        users = await list_allowed_users(session, active_only=True)

    if not users:
        text = "📋 <b>Ruxsat etilgan foydalanuvchilar</b>\n\nHali hech kim qo'shilmagan."
    else:
        lines = [f"📋 <b>Ruxsat etilgan foydalanuvchilar ({len(users)} ta):</b>", ""]
        for idx, u in enumerate(users, start=1):
            parts = []
            if u.full_name:
                parts.append(html.escape(u.full_name))
            if u.username:
                parts.append(f"@{html.escape(u.username)}")
            if u.telegram_user_id is not None:
                parts.append(f"<code>{u.telegram_user_id}</code>")
            lines.append(f"{idx}. {' · '.join(parts)} ({html.escape(u.role)})")
        text = "\n".join(lines)

    await _safe_edit_or_send(
        callback, text, reply_markup=admin_allowed_users_keyboard(users)
    )
    await callback.answer()


@router.callback_query(F.data.startswith("admin:revoke:"))
async def cb_admin_revoke_user(callback: CallbackQuery) -> None:
    if not _is_owner_admin(getattr(callback.from_user, "id", None)):
        await callback.answer("⛔ Faqat adminlar uchun.", show_alert=True)
        return
    row_id = int(callback.data.split(":")[2])
    async with async_session_factory() as session:
        revoked = await revoke_allowed_user(session, allowed_user_id=row_id)
        await session.commit()
        remaining = await list_allowed_users(session, active_only=True)

    if not revoked:
        await callback.answer("❌ Foydalanuvchi topilmadi.")
        return

    lines = [
        f"🚫 <b>O'chirildi:</b> {html.escape(revoked.full_name or revoked.username or str(revoked.telegram_user_id))}",
        "",
        f"📋 Qolgan ruxsat etilganlar: <b>{len(remaining)}</b> ta",
    ]
    await _safe_edit_or_send(
        callback,
        "\n".join(lines),
        reply_markup=admin_allowed_users_keyboard(remaining),
    )
    await callback.answer("🚫 O'chirildi")
