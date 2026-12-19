"""Phase 4 — Telegram bot handlers: group results export.

Handles Excel (.xlsx) and ZIP archive export of exam results.
"""

from __future__ import annotations

import asyncio
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from aiogram import F, Router
from aiogram.fsm.context import FSMContext
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
)

from app.bot.result_format import safe_message_text
from app.bot.states import ExportResults
from app.db.session import async_session_factory
from app.db.repository import (
    compute_student_progress_deltas,
    create_teacher,
    get_exam,
    get_submissions_by_exam,
    get_teacher,
)
from app.services.cleanup_service import safe_remove_file
from app.services.export_service import (
    export_exam_excel,
    export_exam_zip_async,
    format_exam_results,
)
from app.services.pdf_report_service import generate_exam_pdf_report

router = Router(name="export")


def _safe_export_name(title: str, fallback: str = "exam") -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", (title or "").strip()).strip("_")
    return cleaned or fallback


async def _ensure_actor_teacher_id(callback: CallbackQuery) -> int | None:
    user = getattr(callback, "from_user", None)
    if user is None:
        return None
    async with async_session_factory() as session:
        teacher = await get_teacher(session, telegram_id=int(user.id))
        if teacher is None:
            teacher = await create_teacher(
                session,
                telegram_id=int(user.id),
                full_name=getattr(user, "full_name", "") or "",
            )
            await session.commit()
        return int(teacher.id)


@router.callback_query(F.data.startswith("dashboard:results:"))
async def cb_exam_results(callback: CallbackQuery, state: FSMContext) -> None:
    exam_id = int(callback.data.split(":")[2])
    teacher_id = await _ensure_actor_teacher_id(callback)
    await state.set_state(ExportResults.choosing_exam)
    await state.update_data(export_exam_id=exam_id)

    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
        submissions = (
            await get_submissions_by_exam(session, exam_id=exam_id) if exam else []
        )

    if not exam:
        await callback.answer("❌ Imtihon topilmadi.")
        return

    text = safe_message_text(format_exam_results(exam, submissions))
    kb = InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="📊 Excel yuklab olish",
                    callback_data=f"export:xlsx:{exam_id}",
                ),
                InlineKeyboardButton(
                    text="📄 PDF hisobot",
                    callback_data=f"export:pdf:{exam_id}",
                ),
            ],
            [
                InlineKeyboardButton(
                    text="📦 Rasmlar (.zip)",
                    callback_data=f"export:zip:{exam_id}",
                ),
            ],
            [
                InlineKeyboardButton(
                    text="⬅️ Orqaga",
                    callback_data=f"dashboard:open:{exam_id}",
                ),
                InlineKeyboardButton(
                    text="🏠 Bosh menyu",
                    callback_data="menu:main",
                ),
            ],
        ]
    )
    msg = callback.message
    if msg is not None and hasattr(msg, "edit_text"):
        try:
            await msg.edit_text(text, reply_markup=kb)
        except Exception:  # noqa: BLE001
            if hasattr(msg, "answer"):
                await msg.answer(text, reply_markup=kb)
    elif msg is not None and hasattr(msg, "answer"):
        await msg.answer(text, reply_markup=kb)
    await callback.answer()


@router.callback_query(F.data.startswith("export:xlsx:"))
async def cb_export_xlsx(callback: CallbackQuery) -> None:
    exam_id = int(callback.data.split(":")[2])
    teacher_id = await _ensure_actor_teacher_id(callback)
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
        submissions = (
            await get_submissions_by_exam(session, exam_id=exam_id) if exam else []
        )
        progress_deltas = (
            await compute_student_progress_deltas(session, exam_id=exam_id)
            if exam
            else {}
        )

    if not exam:
        await callback.answer("❌ Imtihon topilmadi.")
        return

    safe_title = _safe_export_name(exam.title, fallback=f"exam_{exam_id}")
    with tempfile.TemporaryDirectory(prefix="titul_xlsx_") as tmpdir:
        output_path = os.path.join(tmpdir, f"exam_{exam_id}_results.xlsx")
        try:
            await asyncio.to_thread(
                export_exam_excel,
                exam,
                submissions,
                output_path,
                progress_deltas=progress_deltas,
            )
            xlsx_bytes = Path(output_path).read_bytes()
        finally:
            safe_remove_file(output_path)

    if callback.message is not None:
        await callback.message.answer_document(
            BufferedInputFile(xlsx_bytes, filename=f"{safe_title}_natijalar.xlsx"),
            caption="📥 Excel natija jadvali tayyor.",
        )
    await callback.answer()


@router.callback_query(F.data.startswith("export:pdf:"))
async def cb_export_pdf(callback: CallbackQuery) -> None:
    """Generate and deliver a clean 2-page (auto-paginated) Uzbek PDF report."""
    exam_id = int(callback.data.split(":")[2])
    teacher_id = await _ensure_actor_teacher_id(callback)
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
        teacher = await get_teacher(session, teacher_id=teacher_id) if teacher_id else None
        submissions = (
            await get_submissions_by_exam(session, exam_id=exam_id) if exam else []
        )

    if not exam:
        await callback.answer("❌ Imtihon topilmadi.")
        return

    safe_title = _safe_export_name(exam.title, fallback=f"exam_{exam_id}")
    teacher_name = getattr(teacher, "full_name", None) or None
    with tempfile.TemporaryDirectory(prefix="titul_pdf_report_") as tmpdir:
        output_path = os.path.join(tmpdir, f"exam_{exam_id}_report.pdf")
        try:
            await asyncio.to_thread(
                generate_exam_pdf_report,
                exam,
                submissions,
                output_path,
                teacher_name=teacher_name,
            )
            pdf_bytes = Path(output_path).read_bytes()
        finally:
            safe_remove_file(output_path)

    if callback.message is not None:
        await callback.message.answer_document(
            BufferedInputFile(pdf_bytes, filename=f"{safe_title}_hisobot.pdf"),
            caption=f"📄 {exam.title} — PDF hisobot ({len(submissions)} ta o'quvchi).",
        )
    await callback.answer()


@router.callback_query(F.data.startswith("export:zip:"))
async def cb_export_zip(callback: CallbackQuery, bot: Any = None) -> None:
    exam_id = int(callback.data.split(":")[2])
    teacher_id = await _ensure_actor_teacher_id(callback)
    bot = bot or getattr(callback, "bot", None)
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
        submissions = (
            await get_submissions_by_exam(session, exam_id=exam_id) if exam else []
        )

    if not exam:
        await callback.answer("❌ Imtihon topilmadi.")
        return

    has_sources = any(
        (s.annotated_image_path and os.path.exists(s.annotated_image_path))
        or bool((getattr(s, "telegram_file_id", None) or "").strip())
        for s in submissions
    )
    if not has_sources:
        if callback.message is not None:
            await callback.message.answer(
                "📦 Arxivlash uchun skanerlangan rasm topilmadi."
            )
        await callback.answer()
        return

    safe_title = _safe_export_name(exam.title, fallback=f"exam_{exam_id}")
    with tempfile.TemporaryDirectory(prefix="titul_zip_") as tmpdir:
        output_path = os.path.join(tmpdir, f"exam_{exam_id}_images.zip")
        try:
            _, added = await export_exam_zip_async(
                exam, submissions, output_path, bot=bot
            )
            if added == 0:
                if callback.message is not None:
                    await callback.message.answer(
                        "📦 Arxivlash uchun skanerlangan rasm topilmadi."
                    )
                await callback.answer()
                return
            zip_bytes = Path(output_path).read_bytes()
        finally:
            safe_remove_file(output_path)

    if callback.message is not None:
        await callback.message.answer_document(
            BufferedInputFile(zip_bytes, filename=f"{safe_title}_rasmlar.zip"),
            caption="📦 Barcha annotated rasmlar arxivda.",
        )
    await callback.answer()
