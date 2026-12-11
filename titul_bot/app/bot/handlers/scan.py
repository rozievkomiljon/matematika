"""Phase 4 — Telegram bot handlers: answer-sheet scanning.

Handles single photos and media groups (albums up to 10 photos), runs the full
OMR pipeline, saves submissions, and returns annotated documents with
auto-renamed filenames. Also handles rename/score-edit/delete callbacks.
"""

from __future__ import annotations

import asyncio
import html
import os
import tempfile
from typing import Any

from aiogram import F, Router
from aiogram.fsm.context import FSMContext
from aiogram.types import (
    CallbackQuery,
    Message,
    FSInputFile,
)

from app.bot.keyboards import (
    submission_actions_keyboard,
    back_to_exam_keyboard,
    rename_suggestions_keyboard,
    score_override_keyboard,
)
from app.bot.states import ExamCreation, ScanSubmission
from app.db.session import async_session_factory
from app.db.repository import (
    get_exam,
    get_group,
    create_submission,
    update_submission_name_or_score,
    get_submission,
    delete_submission,
    override_submission_question,
)
from app.services.sheet_generator import generate_exam_sheet, render_synthetic_sheet  # type: ignore
from app.services.omr_engine import (
    warp_sheet,
    warp_document_fallback,
    normalize_illumination,
    decode_qr,
    classify_closed_questions,
    crop_handwriting_regions,
    annotate_and_save,
    SheetDetectionError,
)
from app.services.ocr_service import get_ocr_provider, full_sheet_to_grader_inputs
from app.services.math_grader import grade_submission
from app.services.roster_matcher import match_student_name, top_roster_matches

router = Router(name="scan")


# ---------------------------------------------------------------------------
# Media group buffering
# ---------------------------------------------------------------------------

_MEDIA_GROUP_BUFFER: dict[str, list[Message]] = {}
_MEDIA_GROUP_TIMERS: dict[str, Any] = {}
_MEDIA_GROUP_FLUSH_DELAY = 1.5  # seconds
_ALBUM_CONCURRENCY = 3


async def _flush_media_group(media_group_id: str, bot: Any) -> None:
    """Process a buffered media group concurrently (bounded by Semaphore(3))."""
    messages = _MEDIA_GROUP_BUFFER.pop(media_group_id, [])
    _MEDIA_GROUP_TIMERS.pop(media_group_id, None)
    if not messages:
        return

    sem = asyncio.Semaphore(_ALBUM_CONCURRENCY)

    async def _process_bounded(msg: Message) -> None:
        async with sem:
            await _process_single_photo(msg, bot, state=None)  # type: ignore[arg-type]

    await asyncio.gather(*(_process_bounded(msg) for msg in messages))


# ---------------------------------------------------------------------------
# Single photo processing
# ---------------------------------------------------------------------------


async def _process_single_photo(
    message: Message, bot: Any, state: FSMContext | None, exam_id_override: int | None = None
) -> None:
    """Download a photo, run the OMR pipeline, save + send the result."""
    # Determine which exam this belongs to
    exam_id = exam_id_override
    if exam_id is None and state is not None:
        data = await state.get_data()
        exam_id = data.get("scan_exam_id")

    if exam_id is None:
        await message.answer(
            "⚠️ Imtihon tanlanmagan. Iltimos, avval imtihonni tanlang yoki "
            "QR kodli varaq yuboring."
        )
        return

    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id)
    if not exam:
        await message.answer("❌ Imtihon topilmadi.")
        return

    # Download the photo
    photo = message.photo[-1]  # largest size
    file_info = await bot.get_file(photo.file_id)
    file_bytes = await bot.download_file(file_info.file_path)
    image_bytes = file_bytes.read()

    # Decode to OpenCV image
    import numpy as np
    import cv2

    nparr = np.frombuffer(image_bytes, np.uint8)
    image_bgr = await asyncio.to_thread(cv2.imdecode, nparr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        await message.answer("❌ Rasmni o'qib bolmadi.")
        return

    provider = get_ocr_provider()
    detected_exam_id = exam_id
    answer_key = exam.answer_key_json or {}
    template_map: dict[str, Any] = {}

    # 1. Try canonical ArUco warp first; fall back to full-sheet Vision OCR on external sheets
    try:
        warped = await asyncio.to_thread(warp_sheet, image_bgr)
        aruco_ok = True
    except SheetDetectionError:
        aruco_ok = False
        warped = await asyncio.to_thread(warp_document_fallback, image_bgr)

    if aruco_ok:
        # 2. Decode QR (fallback to exam_id)
        qr = await asyncio.to_thread(decode_qr, warped)
        if qr and qr.get("exam_id"):
            detected_exam_id = int(qr["exam_id"])

        # 3. Get template map + roster
        async with async_session_factory() as session:
            exam = await get_exam(session, exam_id=detected_exam_id)
            group = (
                await get_group(session, group_id=exam.group_id)
                if exam and exam.group_id
                else None
            )
        if not exam or not exam.template_map_json:
            await message.answer(
                "❌ Bu imtihon uchun shablon (template_map) topilmadi. "
                "Iltimos, avval PDF generatsiya qiling."
            )
            return
        template_map = exam.template_map_json
        answer_key = exam.answer_key_json or {}
        effective_roster = exam.roster_json or (group.roster_json if group else None)

        # 4. Classify closed questions
        closed_result = await asyncio.to_thread(
            classify_closed_questions, warped, template_map
        )

        # 5. Crop handwriting regions (with ink pre-filter for empty open boxes)
        name_png, open_grid_png, non_blank_labels, blank_labels = await asyncio.to_thread(
            crop_handwriting_regions, warped, template_map, return_details=True
        )

        # 6. OCR (name + non-blank open answers)
        ocr_result = await provider.extract_name_and_open_answers(
            name_png, open_grid_png, non_blank_labels
        )
        open_answers_map = ocr_result.setdefault("open_answers", {})
        for lbl in blank_labels:
            open_answers_map.setdefault(
                lbl, {"value": "", "confidence": 0.0, "status": "blank"}
            )
    else:
        # Non-ArUco external (BMB / Abiturient) sheet fallback pipeline
        async with async_session_factory() as session:
            group = (
                await get_group(session, group_id=exam.group_id)
                if exam.group_id
                else None
            )
        effective_roster = exam.roster_json or (group.roster_json if group else None)
        ok, buf = await asyncio.to_thread(
            cv2.imencode, ".jpg", warped, [int(cv2.IMWRITE_JPEG_QUALITY), 90]
        )
        warped_bytes = buf.tobytes() if ok else image_bytes
        full_result = await provider.extract_full_sheet(
            warped_bytes, exam.sections_json or [], answer_key
        )
        closed_result, ocr_result = full_sheet_to_grader_inputs(full_result)

    raw_ocr_name = ocr_result.get("student_name") or "Noma'lum"
    student_name = match_student_name(raw_ocr_name, effective_roster)

    # 7. Grade
    grading_result = grade_submission(closed_result, ocr_result, answer_key)

    # 8. Annotate and save
    output_dir = "uploads/annotated"
    os.makedirs(output_dir, exist_ok=True)
    saved_path, renamed_filename = await asyncio.to_thread(
        annotate_and_save,
        warped,
        template_map,
        {**grading_result, "answer_key": answer_key},
        student_name,
        output_dir,
    )

    # 9. Save submission to DB
    per_question = grading_result.get("per_question", {})
    closed_key = (answer_key.get("closed") or {}) if isinstance(answer_key, dict) else {}
    open_key = (answer_key.get("open") or {}) if isinstance(answer_key, dict) else {}
    async with async_session_factory() as session:
        submission = await create_submission(
            session,
            exam_id=detected_exam_id,
            student_name=student_name,
            raw_ocr_name=raw_ocr_name,
            score=float(grading_result["score"]),
            total=float(grading_result["total"]),
            answers_json={
                "closed": {
                    q: per_question[q].get("student_answer")
                    for q in closed_key
                    if q in per_question
                },
                "open": {
                    q: per_question[q].get("student_answer")
                    for q in open_key
                    if q in per_question
                },
                "wrong": grading_result.get("wrong_questions", []),
            },
            low_confidence_json={},
            anomalies_json=grading_result.get("anomalies", []),
            raw_image_path="",
            annotated_image_path=saved_path,
            renamed_filename=renamed_filename,
        )
        await session.commit()
        submission_id = submission.id

    # 10. Send annotated image as Document (preserves filename)
    score = float(grading_result["score"])
    total = float(grading_result["total"])
    pct = float(grading_result["percentage"])
    name = student_name

    wrong_q = grading_result.get("wrong_questions", [])
    anomalies = grading_result.get("anomalies", [])

    caption_lines = [
        f"👤 Ism: {html.escape(name)}",
        f"🎯 Ball: {int(score) if score.is_integer() else score}/"
        f"{int(total) if total.is_integer() else total} ({pct}%)",
    ]
    if wrong_q:
        caption_lines.append(
            f"❌ Xato savollar: {', '.join(html.escape(str(q)) for q in wrong_q)}"
        )
    if anomalies:
        anomaly_msgs = []
        for a in anomalies:
            q = html.escape(str(a.get("question", "?")))
            atype = html.escape(str(a.get("type", "")))
            if atype == "double_mark":
                anomaly_msgs.append(f"⚠️ {q}-savol: 2 ta belgilangan")
            elif atype == "blank":
                anomaly_msgs.append(f"⚪ {q}-savol: bo'sh")
            elif atype == "low_confidence":
                anomaly_msgs.append(f"❓ {q}: tekshirish kerak")
            else:
                anomaly_msgs.append(f"⚠️ {q}: {atype}")
        caption_lines.append("Anomalies: " + "; ".join(anomaly_msgs))

    await message.answer_document(
        FSInputFile(saved_path, filename=renamed_filename),
        caption="\n".join(caption_lines),
        reply_markup=submission_actions_keyboard(submission_id),
    )


# ---------------------------------------------------------------------------
# Message handlers (photo + media group + master key scan)
# ---------------------------------------------------------------------------


async def _process_master_key_bytes(
    message: Message, state: FSMContext, image_bytes: bytes
) -> None:
    """Detect closed answers on a master answer-key sheet and prompt confirmation."""
    import numpy as np
    import cv2

    nparr = np.frombuffer(image_bytes, np.uint8)
    image_bgr = await asyncio.to_thread(cv2.imdecode, nparr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        await message.answer("❌ Rasmni o'qib bo'lmadi.")
        return

    try:
        warped = await asyncio.to_thread(warp_sheet, image_bgr)
    except SheetDetectionError as exc:
        await message.answer(html.escape(str(exc)))
        return

    data = await state.get_data()
    sections = data.get("sections_json") or []
    template_map: dict[str, Any] = {}
    if sections:
        tmpdir = tempfile.mkdtemp()
        pdf_path = os.path.join(tmpdir, "master_key_ref.pdf")
        template_map = await asyncio.to_thread(
            generate_exam_sheet,
            0,
            data.get("title") or "Master",
            data.get("group_name") or "",
            sections,
            pdf_path,
        )
    else:
        qr = await asyncio.to_thread(decode_qr, warped)
        if qr and qr.get("exam_id"):
            async with async_session_factory() as session:
                ex = await get_exam(session, exam_id=int(qr["exam_id"]))
                if ex and ex.template_map_json:
                    template_map = ex.template_map_json

    closed_result = await asyncio.to_thread(
        classify_closed_questions, warped, template_map
    )
    detected_tokens = [
        f"{q}{ans['selected']}"
        for q, ans in (closed_result.get("answers") or {}).items()
        if ans.get("selected")
    ]
    preview = " ".join(detected_tokens)
    await state.update_data(answer_key_scan_result=closed_result)
    await state.set_state(ExamCreation.waiting_answer_key_text)
    if preview:
        await message.answer(
            "📋 Kalit varaqdan quyidagilar aniqlandi:\n"
            f"<code>{html.escape(preview)}</code>\n\n"
            "Tasdiqlash uchun shu matnni (yoki ochiq javoblar bilan to'ldirilgan kalitni) yuboring:"
        )
    else:
        await message.answer(
            "📋 Kalit varaq qabul qilindi. "
            "Iltimos, javoblarni matn orqali tasdiqlang yoki to'ldiring:"
        )


@router.message(F.photo)
async def handle_photo(message: Message, state: FSMContext, bot: Any = None) -> None:
    bot = bot or getattr(message, "bot", None)
    current_state = await state.get_state()
    if current_state == ExamCreation.waiting_answer_key_scan.state and bot is not None:
        photo = message.photo[-1]
        file_info = await bot.get_file(photo.file_id)
        file_bytes = await bot.download_file(file_info.file_path)
        await _process_master_key_bytes(message, state, file_bytes.read())
        return

    media_group_id = message.media_group_id
    if media_group_id:
        # Buffer album photos
        if media_group_id not in _MEDIA_GROUP_BUFFER:
            _MEDIA_GROUP_BUFFER[media_group_id] = []
            loop = asyncio.get_running_loop()
            _MEDIA_GROUP_TIMERS[media_group_id] = loop.call_later(
                _MEDIA_GROUP_FLUSH_DELAY,
                lambda mgid=media_group_id: asyncio.create_task(
                    _flush_media_group(mgid, bot)
                ),
            )
        _MEDIA_GROUP_BUFFER[media_group_id].append(message)
    else:
        await _process_single_photo(message, bot, state)


@router.message(F.document)
async def handle_document(message: Message, state: FSMContext, bot: Any = None) -> None:
    # Teacher sending a master answer-key sheet (scan mode)
    bot = bot or getattr(message, "bot", None)
    current_state = await state.get_state()
    if current_state != ExamCreation.waiting_answer_key_scan.state or bot is None:
        return

    document = message.document
    file_info = await bot.get_file(document.file_id)
    file_bytes = await bot.download_file(file_info.file_path)
    await _process_master_key_bytes(message, state, file_bytes.read())


# ---------------------------------------------------------------------------
# Submission actions: rename / score / delete
# ---------------------------------------------------------------------------


async def _apply_submission_rename(
    message: Message, submission_id: int, new_name: str
) -> None:
    """Apply a student rename, re-render the annotated JPG, and send the updated Document."""
    async with async_session_factory() as session:
        submission = await update_submission_name_or_score(
            session, submission_id=submission_id, student_name=new_name
        )
        if not submission:
            await message.answer("❌ Ish topilmadi.")
            return
        exam = await get_exam(session, exam_id=submission.exam_id)
        await session.commit()
        await session.refresh(submission)

    if not exam:
        await message.answer("❌ Imtihon topilmadi.")
        return

    output_dir = os.path.dirname(submission.annotated_image_path) or "uploads/annotated"
    saved_path, renamed_filename = await asyncio.to_thread(
        annotate_and_save,
        __import__("cv2").imread(submission.annotated_image_path)
        if os.path.exists(submission.annotated_image_path)
        else __import__("numpy").zeros((1754, 1240, 3), dtype=__import__("numpy").uint8),
        exam.template_map_json or {},
        {
            "score": float(submission.score),
            "total": float(submission.total),
            "percentage": float(submission.percentage),
            "answers": {},
            "anomalies": submission.anomalies_json or [],
        },
        new_name,
        output_dir,
    )

    async with async_session_factory() as session:
        db_sub = await get_submission(session, submission_id=submission_id)
        if db_sub:
            db_sub.renamed_filename = renamed_filename
            db_sub.annotated_image_path = saved_path
            await session.commit()

    await message.answer_document(
        FSInputFile(saved_path, filename=renamed_filename),
        caption=f"✅ Ism yangilandi: {html.escape(new_name)}",
        reply_markup=submission_actions_keyboard(submission_id),
    )


@router.callback_query(F.data.startswith("sub:rename:"))
async def cb_sub_rename(callback: CallbackQuery, state: FSMContext) -> None:
    submission_id = int(callback.data.split(":")[2])
    async with async_session_factory() as session:
        submission = await get_submission(session, submission_id=submission_id)
        if not submission:
            await callback.answer("❌ Ish topilmadi.")
            return
        exam = await get_exam(session, exam_id=submission.exam_id)
        group = (
            await get_group(session, group_id=exam.group_id)
            if exam and exam.group_id
            else None
        )
        roster = (exam.roster_json if exam else None) or (
            group.roster_json if group else None
        )
        ref_name = submission.raw_ocr_name or submission.student_name

    suggestions = top_roster_matches(ref_name, roster, limit=4)
    await state.set_state(ScanSubmission.waiting_for_new_name)
    await state.update_data(
        edit_submission_id=submission_id,
        rename_suggestions=suggestions,
    )
    if suggestions:
        await callback.message.answer(
            "Ro'yxatdan eng yaqin ismlardan birini tanlang yoki yangi ism-familiyani yozing:",
            reply_markup=rename_suggestions_keyboard(submission_id, suggestions),
        )
    else:
        await callback.message.answer("Yangi ism-familiyani yuboring:")
    await callback.answer()


@router.callback_query(F.data.startswith("sub:pickname:"))
async def cb_sub_pickname(callback: CallbackQuery, state: FSMContext) -> None:
    parts = callback.data.split(":")
    submission_id = int(parts[2])
    idx = int(parts[3])
    data = await state.get_data()
    suggestions = data.get("rename_suggestions") or []
    if idx < 0 or idx >= len(suggestions):
        await callback.answer("Taklif eskirgan, iltimos ismni yozing.")
        return
    chosen_name = suggestions[idx]
    await state.clear()
    await _apply_submission_rename(callback.message, submission_id, chosen_name)
    await callback.answer("✅ Ism tanlandi")


@router.message(ScanSubmission.waiting_for_new_name)
async def process_new_name(message: Message, state: FSMContext) -> None:
    data = await state.get_data()
    submission_id = data.get("edit_submission_id")
    new_name = (message.text or "").strip()
    if not new_name or not submission_id:
        await message.answer("Iltimos, ism-familiyani kiriting:")
        return
    await state.clear()
    await _apply_submission_rename(message, int(submission_id), new_name)


@router.callback_query(F.data.startswith("sub:cancel_edit:"))
async def cb_sub_cancel_edit(callback: CallbackQuery, state: FSMContext) -> None:
    await state.clear()
    await callback.message.edit_text("Bekor qilindi.")
    await callback.answer()


@router.callback_query(F.data.startswith("sub:score:"))
async def cb_sub_score(callback: CallbackQuery, state: FSMContext) -> None:
    submission_id = int(callback.data.split(":")[2])
    async with async_session_factory() as session:
        submission = await get_submission(session, submission_id=submission_id)
    if not submission:
        await callback.answer("❌ Ish topilmadi.")
        return

    wrong_qs = [
        str(q) for q in ((submission.answers_json or {}).get("wrong") or [])
    ]
    anomaly_qs: list[str] = []
    if isinstance(submission.anomalies_json, list):
        for a in submission.anomalies_json:
            if isinstance(a, dict) and a.get("question") is not None:
                anomaly_qs.append(str(a["question"]))

    quick_qs: list[str] = []
    for q in wrong_qs + anomaly_qs:
        if q not in quick_qs:
            quick_qs.append(q)

    await state.set_state(ScanSubmission.waiting_for_new_score)
    await state.update_data(edit_submission_id=submission_id)

    if quick_qs:
        await callback.message.answer(
            "Savolni bir bosishda to'g'ri deb belgilang yoki yangi umumiy ballni yuboring (raqam):",
            reply_markup=score_override_keyboard(submission_id, quick_qs),
        )
    else:
        await callback.message.answer("Yangi ballni yuboring (raqam):")
    await callback.answer()


@router.callback_query(F.data.startswith("sub:fixq:"))
async def cb_sub_fix_question(callback: CallbackQuery, state: FSMContext) -> None:
    parts = callback.data.split(":", 3)
    submission_id = int(parts[2])
    question = parts[3]

    async with async_session_factory() as session:
        submission = await override_submission_question(
            session, submission_id=submission_id, question=question
        )
        await session.commit()

    await state.clear()
    if not submission:
        await callback.answer("❌ Ish topilmadi.")
        return

    score = float(submission.score)
    total = float(submission.total)
    pct = float(submission.percentage)
    if callback.message is not None:
        await callback.message.answer_document(
            FSInputFile(
                submission.annotated_image_path,
                filename=submission.renamed_filename,
            ),
            caption=(
                f"✅ {html.escape(str(question))}-savol to'g'ri deb belgilandi (+1)\n"
                f"👤 Ism: {html.escape(submission.student_name)}\n"
                f"🎯 Ball: {score:g}/{total:g} ({pct}%)"
            ),
            reply_markup=submission_actions_keyboard(submission_id),
        )
    await callback.answer("✅ Yangilandi")


@router.message(ScanSubmission.waiting_for_new_score)
async def process_new_score(message: Message, state: FSMContext) -> None:
    data = await state.get_data()
    submission_id = data.get("edit_submission_id")
    if not message.text or not submission_id:
        await message.answer("Iltimos, raqam kiriting:")
        return
    try:
        new_score = float(message.text.strip())
    except ValueError:
        await message.answer("Iltimos, raqam kiriting:")
        return

    async with async_session_factory() as session:
        submission = await update_submission_name_or_score(
            session, submission_id=int(submission_id), score=new_score
        )
        await session.commit()
    if not submission:
        await message.answer("❌ Ish topilmadi.")
        await state.clear()
        return

    total = float(submission.total)
    pct = float(submission.percentage)

    output_dir = os.path.dirname(submission.annotated_image_path) or "uploads/annotated"
    os.makedirs(output_dir, exist_ok=True)
    template_map = (await _get_template_map(submission.exam_id)) or {}
    saved_path, renamed_filename = await asyncio.to_thread(
        annotate_and_save,
        __import__("cv2").imread(submission.annotated_image_path)
        if submission.annotated_image_path and os.path.exists(submission.annotated_image_path)
        else __import__("numpy").zeros((1754, 1240, 3), dtype=__import__("numpy").uint8),
        template_map,
        {
            "score": float(submission.score),
            "total": total,
            "percentage": pct,
            "answers": {},
            "anomalies": submission.anomalies_json or [],
        },
        submission.student_name,
        output_dir,
    )

    async with async_session_factory() as session:
        db_sub = await get_submission(session, submission_id=int(submission_id))
        if db_sub:
            db_sub.renamed_filename = renamed_filename
            db_sub.annotated_image_path = saved_path
            await session.commit()

    await message.answer_document(
        FSInputFile(saved_path, filename=renamed_filename),
        caption=(
            f"✅ Ball yangilandi: {new_score:g}/"
            f"{int(total) if total.is_integer() else total} ({pct}%)"
        ),
        reply_markup=submission_actions_keyboard(int(submission_id)),
    )
    await state.clear()


async def _get_template_map(exam_id: int) -> dict[str, Any] | None:
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id)
    return exam.template_map_json if exam else None


@router.callback_query(F.data.startswith("sub:delete:"))
async def cb_sub_delete(callback: CallbackQuery) -> None:
    submission_id = int(callback.data.split(":")[2])
    async with async_session_factory() as session:
        submission = await get_submission(session, submission_id=submission_id)
        if not submission:
            await callback.answer("❌ Ish topilmadi.")
            return
        path = submission.annotated_image_path
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:  # noqa: BLE001
                pass
        await delete_submission(session, submission_id=submission_id)
        await session.commit()
    if callback.message is not None and hasattr(callback.message, "edit_text"):
        try:
            await callback.message.edit_text("🗑 Ish o'chirildi.")
        except Exception:  # noqa: BLE001
            if hasattr(callback.message, "answer"):
                await callback.message.answer("🗑 Ish o'chirildi.")
    await callback.answer()
