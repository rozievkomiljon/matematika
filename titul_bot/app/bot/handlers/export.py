"""Phase 4 — Telegram bot handlers: group results export.

Handles Excel (.xlsx) and ZIP archive export of exam results.
"""

from __future__ import annotations

import asyncio
import os
import re
from typing import Any

from aiogram import F, Router
from aiogram.fsm.context import FSMContext
from aiogram.types import (
    CallbackQuery,
    FSInputFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
)

from app.bot.result_format import safe_message_text
from app.bot.states import ExportResults
from app.db.session import async_session_factory
from app.db.repository import (
    compute_student_progress_deltas,
    get_exam,
    get_submissions_by_exam,
)
from app.services.export_service import (
    format_exam_results,
    export_exam_excel,
    export_exam_zip,
)

router = Router(name="export")


def _safe_export_name(title: str, fallback: str = "exam") -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", (title or "").strip()).strip("_")
    return cleaned or fallback


@router.callback_query(F.data.startswith("dashboard:results:"))
async def cb_exam_results(callback: CallbackQuery, state: FSMContext) -> None:
    exam_id = int(callback.data.split(":")[2])
    await state.set_state(ExportResults.choosing_exam)
    await state.update_data(export_exam_id=exam_id)

    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id)
        submissions = await get_submissions_by_exam(session, exam_id=exam_id)

    if not exam:
        await callback.answer("❌ Imtihon topilmadi.")
        return

    text = safe_message_text(format_exam_results(exam, submissions))
    kb = InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="📥 Excel (.xlsx)",
                    callback_data=f"export:xlsx:{exam_id}",
                ),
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
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id)
        submissions = await get_submissions_by_exam(session, exam_id=exam_id)
        progress_deltas = await compute_student_progress_deltas(
            session, exam_id=exam_id
        )

    if not exam:
        await callback.answer("❌ Imtihon topilmadi.")
        return

    os.makedirs("exports", exist_ok=True)
    output_path = f"exports/exam_{exam_id}_results.xlsx"
    await asyncio.to_thread(
        export_exam_excel,
        exam,
        submissions,
        output_path,
        progress_deltas=progress_deltas,
    )

    safe_title = _safe_export_name(exam.title, fallback=f"exam_{exam_id}")
    if callback.message is not None:
        await callback.message.answer_document(
            FSInputFile(output_path, filename=f"{safe_title}_natijalar.xlsx"),
            caption="📥 Excel natija jadvali tayyor.",
        )
    await callback.answer()


@router.callback_query(F.data.startswith("export:zip:"))
async def cb_export_zip(callback: CallbackQuery) -> None:
    exam_id = int(callback.data.split(":")[2])
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id)
        submissions = await get_submissions_by_exam(session, exam_id=exam_id)

    if not exam:
        await callback.answer("❌ Imtihon topilmadi.")
        return

    has_files = any(
        s.annotated_image_path and os.path.exists(s.annotated_image_path)
        for s in submissions
    )
    if not has_files:
        if callback.message is not None:
            await callback.message.answer(
                "📦 Arxivlash uchun skanerlangan rasm topilmadi."
            )
        await callback.answer()
        return

    os.makedirs("exports", exist_ok=True)
    output_path = f"exports/exam_{exam_id}_images.zip"
    await asyncio.to_thread(export_exam_zip, exam, submissions, output_path)

    safe_title = _safe_export_name(exam.title, fallback=f"exam_{exam_id}")
    if callback.message is not None:
        await callback.message.answer_document(
            FSInputFile(output_path, filename=f"{safe_title}_rasmlar.zip"),
            caption="📦 Barcha annotated rasmlar arxivda.",
        )
    await callback.answer()
