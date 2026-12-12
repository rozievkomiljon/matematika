"""Phase 4 — Telegram bot handlers: answer-sheet scanning.

Handles single photos and media groups (albums up to 10 photos), runs the full
OMR pipeline, saves submissions, and returns annotated documents with
auto-renamed filenames. Also handles rename/score-edit/delete callbacks.
"""

from __future__ import annotations

import asyncio
import html
import logging
import os
import re
import shutil
import tempfile
from typing import Any

import aiohttp
import cv2
import numpy as np
from aiogram import F, Router
from aiogram.fsm.context import FSMContext
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardMarkup,
    Message,
    FSInputFile,
)

from app.bot.keyboards import (
    submission_actions_keyboard,
    back_to_exam_keyboard,
    rename_suggestions_keyboard,
    score_override_keyboard,
    fix_questions_keyboard,
    question_actions_keyboard,
    delete_confirm_keyboard,
    batch_summary_keyboard,
    review_nav_keyboard,
)
from app.bot.result_format import (
    build_batch_summary,
    build_question_detail,
    build_result_caption,
)
from app.bot.states import ExamCreation, ScanSubmission
from app.db.session import async_session_factory
from app.db.repository import (
    get_exam,
    get_exams_by_teacher,
    get_group,
    get_teacher,
    create_submission,
    update_submission_name_or_score,
    get_submission,
    delete_submission,
    override_submission_question,
    get_review_queue,
    update_submission_question,
)
from app.services.sheet_generator import generate_exam_sheet, render_synthetic_sheet  # type: ignore
from app.services.omr_engine import (
    warp_sheet,
    warp_document_fallback,
    normalize_illumination,
    decode_qr,
    classify_closed_questions,
    crop_handwriting_regions,
    crop_uncertain_rows,
    annotate_and_save,
    read_image,
    SheetDetectionError,
)
from app.services.ocr_service import get_ocr_provider, full_sheet_to_grader_inputs
from app.services.math_grader import grade_submission
from app.services.roster_matcher import match_student_name, top_roster_matches

logger = logging.getLogger(__name__)
router = Router(name="scan")

_NETWORK_DOWNLOAD_ERROR_MSG = (
    "⚠️ Telegramdan rasmni yuklab olishda tarmoq uzildi, qayta yuboring."
)

_SHEET_PHOTO_HINT_MSG = (
    "⚠️ Varaq aniq o'qilmadi. Iltimos, yorug'lik yaxshi bo'lgan joyda, "
    "varaqni tekis, to'liq kadrda va titramasdan qayta rasmga oling."
)
_GENERIC_SCAN_ERROR_MSG = (
    "⚠️ Varaqni tekshirib bo'lmadi. Iltimos, aniqroq rasm yuboring "
    "yoki keyinroq qayta urining."
)


def _decode_image_bytes_sync(image_bytes: bytes | None) -> np.ndarray | None:
    """Decode JPEG/PNG bytes, returning ``None`` instead of raising ``cv2.error``."""
    if not image_bytes:
        return None
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        if nparr.size == 0:
            return None
        return cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except (cv2.error, ValueError, TypeError) as exc:
        logger.warning("Image decode failed: %s", exc)
        return None


def _warp_with_fallback_sync(
    image_bgr: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """ArUco warp with external-sheet fallback; never leaks raw ``cv2.error``."""
    try:
        return warp_sheet(image_bgr), True
    except SheetDetectionError:
        try:
            return warp_document_fallback(image_bgr), False
        except (SheetDetectionError, cv2.error) as exc:
            raise SheetDetectionError(_SHEET_PHOTO_HINT_MSG) from exc


def _load_annotation_base(path: str | None) -> np.ndarray:
    """Load an annotated JPG (Windows/Unicode-safe) or a blank A4 canvas."""
    if path and os.path.exists(path):
        img = read_image(path)
        if img is not None:
            return img
    return np.zeros((1754, 1240, 3), dtype=np.uint8)


async def _safe_answer(message: Any, text: str) -> None:
    """Best-effort user notification; never raises into the polling loop."""
    try:
        await message.answer(text)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not notify user about scan failure: %s", exc)



async def _download_file_with_retry(
    bot: Any, file_path: str, retries: int = 3
) -> bytes:
    """Download a Telegram file with retry/backoff on transient network timeouts."""
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            file_bytes = await bot.download_file(file_path, timeout=60)
            return file_bytes.read()
        except (TimeoutError, asyncio.TimeoutError, aiohttp.ClientError) as exc:
            last_exc = exc
            logger.warning(
                "Telegram file download failed (attempt %d/%d, path=%s): %s",
                attempt + 1,
                retries,
                file_path,
                exc,
            )
            if attempt + 1 < retries:
                await asyncio.sleep(1.0)
    assert last_exc is not None
    raise last_exc


async def _download_telegram_file(bot: Any, file_id: str, retries: int = 3) -> bytes:
    """Resolve ``file_path`` via ``bot.get_file`` and download bytes with retry."""
    last_exc: Exception | None = None
    file_info = None
    for attempt in range(retries):
        try:
            file_info = await bot.get_file(file_id)
            break
        except (TimeoutError, asyncio.TimeoutError, aiohttp.ClientError) as exc:
            last_exc = exc
            if attempt + 1 < retries:
                await asyncio.sleep(1.0)
    if file_info is None:
        assert last_exc is not None
        raise last_exc
    if not file_info.file_path:
        raise TimeoutError("Telegram file_path empty")
    return await _download_file_with_retry(bot, file_info.file_path, retries=retries)


# ---------------------------------------------------------------------------
# Media group buffering
# ---------------------------------------------------------------------------

_MEDIA_GROUP_BUFFER: dict[str, list[Message]] = {}
_MEDIA_GROUP_TIMERS: dict[str, Any] = {}
_MEDIA_GROUP_EXAM_IDS: dict[str, int | None] = {}
_MEDIA_GROUP_FLUSH_DELAY = 1.5  # seconds
_ALBUM_CONCURRENCY = 3


async def _flush_media_group(media_group_id: str, bot: Any) -> None:
    """Process a buffered media group with live progress + a summary card."""
    messages = _MEDIA_GROUP_BUFFER.pop(media_group_id, [])
    _MEDIA_GROUP_TIMERS.pop(media_group_id, None)
    exam_id_override = _MEDIA_GROUP_EXAM_IDS.pop(media_group_id, None)
    if not messages:
        return

    total = len(messages)
    status_chat: int | None = None
    status_id: int | None = None
    try:
        status = await messages[0].answer(f"⏳ Tekshirilmoqda: 0/{total}...")
        status_chat = status.chat.id
        status_id = status.message_id
    except Exception:  # noqa: BLE001
        pass

    sem = asyncio.Semaphore(_ALBUM_CONCURRENCY)
    progress_lock = asyncio.Lock()
    done = 0
    results: list[dict[str, Any]] = []

    async def _edit_status(
        text: str, reply_markup: InlineKeyboardMarkup | None = None
    ) -> bool:
        """Edit the live status message through the bot (bound, safe to await)."""
        if status_chat is None or status_id is None:
            return False
        try:
            await bot.edit_message_text(
                chat_id=status_chat,
                message_id=status_id,
                text=text,
                reply_markup=reply_markup,
            )
            return True
        except Exception:  # noqa: BLE001
            return False

    async def _update_progress() -> None:
        if status_id is None:
            return
        await _edit_status(f"⏳ Tekshirilmoqda: {done}/{total}...")

    async def _process_bounded(msg: Message) -> None:
        nonlocal done
        async with sem:
            try:
                result = await _process_single_photo(
                    msg, bot, state=None, exam_id_override=exam_id_override
                )  # type: ignore[arg-type]
                if result:
                    results.append(result)
            except (TimeoutError, asyncio.TimeoutError, aiohttp.ClientError):
                await _safe_answer(msg, _NETWORK_DOWNLOAD_ERROR_MSG)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Album sheet processing failed safely: %s", exc)
                await _safe_answer(msg, _GENERIC_SCAN_ERROR_MSG)
            finally:
                async with progress_lock:
                    done += 1
                    await _update_progress()

    await asyncio.gather(*(_process_bounded(msg) for msg in messages))

    summary_text, flagged = build_batch_summary(results)
    summary_markup = None
    if results:
        exam_id = results[0].get("exam_id") or exam_id_override
        if exam_id is not None:
            summary_markup = batch_summary_keyboard(int(exam_id), flagged)

    if await _edit_status(summary_text, summary_markup):
        return
    try:
        await messages[0].answer(summary_text, reply_markup=summary_markup)
    except Exception:  # noqa: BLE001
        logger.warning("Could not send album summary for %s", media_group_id)


async def _finish_submission_edit(
    state: FSMContext, fallback_exam_id: int | None = None
) -> None:
    """Clear edit-only FSM state/data while preserving ``active_exam_id`` / ``scan_exam_id``."""
    data = await state.get_data()
    active_id = data.get("active_exam_id") or data.get("scan_exam_id") or fallback_exam_id
    await state.set_state(None)
    cleaned = {
        k: v
        for k, v in data.items()
        if k
        not in (
            "edit_submission_id",
            "edit_question",
            "rename_suggestions",
        )
    }
    if active_id is not None:
        cleaned["active_exam_id"] = int(active_id)
        cleaned["scan_exam_id"] = int(active_id)
    await state.set_data(cleaned)


# ---------------------------------------------------------------------------
# Single photo processing
# ---------------------------------------------------------------------------


async def _process_single_photo_impl(
    message: Message, bot: Any, state: FSMContext | None, exam_id_override: int | None = None
) -> dict[str, Any] | None:
    """Download a photo, run the OMR pipeline, save + send the result.

    Returns a compact summary dict (used by the album batch summary) or
    ``None`` when the sheet could not be processed.
    """
    # Determine which exam this belongs to
    exam_id = exam_id_override
    if exam_id is None and state is not None:
        data = await state.get_data()
        exam_id = data.get("active_exam_id") or data.get("scan_exam_id")

    if exam_id is None and message.from_user is not None:
        async with async_session_factory() as session:
            teacher = await get_teacher(session, telegram_id=message.from_user.id)
            if teacher:
                teacher_exams = await get_exams_by_teacher(
                    session, teacher_id=teacher.id
                )
                if teacher_exams:
                    exam_id = teacher_exams[0].id

    if exam_id is None:
        await message.answer(
            "⚠️ Imtihon tanlanmagan. Iltimos, avval imtihon yarating yoki "
            "'📂 Mening imtihonlarim' dan imtihonni tanlang."
        )
        return

    if state is not None:
        await state.update_data(active_exam_id=int(exam_id), scan_exam_id=int(exam_id))

    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id)
    if not exam:
        await message.answer("❌ Imtihon topilmadi.")
        return

    # Download the photo with retry/backoff
    photo = message.photo[-1]  # largest size
    try:
        image_bytes = await _download_telegram_file(bot, photo.file_id)
    except (TimeoutError, asyncio.TimeoutError, aiohttp.ClientError):
        await message.answer(_NETWORK_DOWNLOAD_ERROR_MSG)
        return

    # Decode to OpenCV image (blurry/dark/corrupt bytes -> friendly hint)
    image_bgr = await asyncio.to_thread(_decode_image_bytes_sync, image_bytes)
    if image_bgr is None:
        await _safe_answer(message, _SHEET_PHOTO_HINT_MSG)
        return

    provider = get_ocr_provider()
    detected_exam_id = exam_id
    answer_key = exam.answer_key_json or {}
    template_map: dict[str, Any] = {}

    # 1. Try canonical ArUco warp first; fall back to full-sheet Vision OCR on external sheets
    warped, aruco_ok = await asyncio.to_thread(_warp_with_fallback_sync, image_bgr)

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

        # 4. Classify closed questions with confidence routing
        closed_result = await asyncio.to_thread(
            classify_closed_questions, warped, template_map
        )

        # 5. Check for uncertain questions - route to Vision OCR fallback
        uncertain_questions = [
            q for q, ans in closed_result.get("answers", {}).items()
            if ans.get("state") == "uncertain"
        ]
        if uncertain_questions:
            # Crop uncertain answer rows and send them to Vision OCR for verification
            uncertain_crops = await asyncio.to_thread(
                crop_uncertain_rows, warped, template_map, uncertain_questions
            )
            if uncertain_crops and hasattr(provider, "_vision_json_multi"):
                try:
                    uncertain_ocr = await provider._vision_json_multi(
                        images_b64=[c["image_b64"] for c in uncertain_crops],
                        prompt=(
                            "Each image shows one row of answer bubbles from a math exam sheet "
                            "(options A-D or A-F). Identify the single clearly marked bubble. "
                            "Return ONLY strict JSON: "
                            '{"answers": {"<question>": {"selected": "A"|"B"|"C"|"D"|"E"|"F"|null, '
                            '"confidence": 0.0-1.0}}}. '
                            "Images in order correspond to questions: "
                            f"{[c['question'] for c in uncertain_crops]}. "
                            "Use null when no bubble is clearly marked."
                        ),
                        fallback={"answers": {}},
                        max_tokens=2048,
                    )
                    # Merge uncertain OCR results back into closed_result
                    uncertain_answers = uncertain_ocr.get("answers", {})
                    for q, ocr_ans in uncertain_answers.items():
                        qs = str(q)
                        if qs not in closed_result.get("answers", {}):
                            continue
                        selected = ocr_ans.get("selected") if isinstance(ocr_ans, dict) else None
                        try:
                            confidence = (
                                float(ocr_ans.get("confidence", 0.0) or 0.0)
                                if isinstance(ocr_ans, dict)
                                else 0.0
                            )
                        except (TypeError, ValueError):
                            confidence = 0.0
                        if selected and confidence > 0.7:
                            closed_result["answers"][qs]["selected"] = str(selected).strip().upper()
                            closed_result["answers"][qs]["state"] = "filled"
                            closed_result["answers"][qs]["confidence"] = confidence
                            # Remove from anomalies only when resolved.
                            closed_result["anomalies"] = [
                                a for a in closed_result.get("anomalies", [])
                                if str(a.get("question")) != qs
                            ]
                except Exception as exc:
                    logger.warning("Uncertain bubble OCR failed: %s", exc)

        # 5. Crop handwriting regions (with ink pre-filter for empty open boxes)
        name_png, open_grid_png, non_blank_labels, blank_labels = await asyncio.to_thread(
            crop_handwriting_regions, warped, template_map, return_details=True
        )

        # 6. OCR: name from the header crop, open answers from tight region
        #    crops when the provider supports batching; otherwise use the grid.
        supports_batched = (
            hasattr(provider, "extract_open_answers_batched")
            and open_grid_png is not None
        )
        try:
            ocr_result = await provider.extract_name_and_open_answers(
                name_png,
                None if supports_batched else open_grid_png,
                [] if supports_batched else non_blank_labels,
            )
            if supports_batched:
                try:
                    batched_result = await provider.extract_open_answers_batched(
                        open_grid_png, non_blank_labels, max_batch_size=4
                    )
                    ocr_result.setdefault("open_answers", {}).update(
                        batched_result.get("open_answers", {})
                    )
                except Exception as exc:
                    logger.warning(
                        "Batched region OCR failed, falling back to grid OCR: %s", exc
                    )
                    grid_result = await provider.extract_name_and_open_answers(
                        name_png, open_grid_png, non_blank_labels
                    )
                    ocr_result["open_answers"] = grid_result.get(
                        "open_answers", {}
                    )
        except RuntimeError as exc:
            await message.answer(f"❌ {html.escape(str(exc))}")
            return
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
        try:
            full_result = await provider.extract_full_sheet(
                warped_bytes, exam.sections_json or [], answer_key
            )
        except RuntimeError as exc:
            await message.answer(f"❌ {html.escape(str(exc))}")
            return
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

    caption = build_result_caption(
        name,
        score,
        total,
        pct,
        wrong_questions=wrong_q,
        anomalies=anomalies,
        per_question=grading_result.get("per_question"),
    )
    flagged_count = len(
        {str(q) for q in wrong_q}
        | {
            str(a.get("question"))
            for a in anomalies
            if isinstance(a, dict) and a.get("question") is not None
        }
    )

    await message.answer_document(
        FSInputFile(saved_path, filename=renamed_filename),
        caption=caption,
        reply_markup=submission_actions_keyboard(submission_id, flagged_count),
    )

    return {
        "submission_id": submission_id,
        "exam_id": detected_exam_id,
        "student_name": name,
        "score": score,
        "total": total,
        "percentage": pct,
        "wrong": list(wrong_q),
        "anomalies": list(anomalies),
        "flagged": flagged_count,
    }


async def _process_single_photo(
    message: Message, bot: Any, state: FSMContext | None, exam_id_override: int | None = None
) -> dict[str, Any] | None:
    """Hardening wrapper: OMR/OCR failures never crash the polling loop.

    Blurry, rotated, dark or otherwise unreadable photos produce a short
    Uzbek hint; unexpected pipeline errors are logged and answered generically.
    """
    try:
        return await _process_single_photo_impl(
            message, bot, state, exam_id_override=exam_id_override
        )
    except SheetDetectionError as exc:
        logger.warning("Sheet detection failed for photo scan: %s", exc)
        await _safe_answer(
            message,
            f"{html.escape(str(exc))}\n{_SHEET_PHOTO_HINT_MSG}"
            if _SHEET_PHOTO_HINT_MSG not in str(exc)
            else html.escape(str(exc)),
        )
        return None
    except (TimeoutError, asyncio.TimeoutError, aiohttp.ClientError) as exc:
        logger.warning("Photo download/network failure during scan: %s", exc)
        await _safe_answer(message, _NETWORK_DOWNLOAD_ERROR_MSG)
        return None
    except (cv2.error, RuntimeError, ValueError, TypeError, OSError) as exc:
        logger.exception("Photo scan pipeline failed safely: %s", exc)
        await _safe_answer(message, _GENERIC_SCAN_ERROR_MSG)
        return None


# ---------------------------------------------------------------------------
# Message handlers (photo + media group + master key scan)
# ---------------------------------------------------------------------------


async def _process_master_key_bytes(
    message: Message,
    state: FSMContext,
    image_bytes: bytes | None = None,
    *,
    bot: Any = None,
    file_id: str | None = None,
) -> None:
    """Detect closed answers on a master answer-key sheet and prompt confirmation."""
    if image_bytes is None and bot is not None and file_id is not None:
        try:
            image_bytes = await _download_telegram_file(bot, file_id)
        except (TimeoutError, asyncio.TimeoutError, aiohttp.ClientError):
            await message.answer(_NETWORK_DOWNLOAD_ERROR_MSG)
            return
    if image_bytes is None:
        await message.answer("❌ Rasmni o'qib bo'lmadi.")
        return

    image_bgr = await asyncio.to_thread(_decode_image_bytes_sync, image_bytes)
    if image_bgr is None:
        await _safe_answer(message, _SHEET_PHOTO_HINT_MSG)
        return

    try:
        warped = await asyncio.to_thread(warp_sheet, image_bgr)
    except (SheetDetectionError, cv2.error) as exc:
        detail = str(exc) or _SHEET_PHOTO_HINT_MSG
        await _safe_answer(message, f"⚠️ {html.escape(detail)}")
        return

    data = await state.get_data()
    sections = data.get("sections_json") or []
    template_map: dict[str, Any] = {}
    if sections:
        tmpdir = tempfile.mkdtemp(prefix="titul_master_key_")
        try:
            pdf_path = os.path.join(tmpdir, "master_key_ref.pdf")
            template_map = await asyncio.to_thread(
                generate_exam_sheet,
                0,
                data.get("title") or "Master",
                data.get("group_name") or "",
                sections,
                pdf_path,
            )
        except Exception as exc:  # noqa: BLE001 - reference PDF is best-effort
            logger.warning("Master-key reference sheet generation failed: %s", exc)
            template_map = {}
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
    else:
        qr = await asyncio.to_thread(decode_qr, warped)
        if qr and qr.get("exam_id"):
            async with async_session_factory() as session:
                ex = await get_exam(session, exam_id=int(qr["exam_id"]))
                if ex and ex.template_map_json:
                    template_map = ex.template_map_json

    try:
        closed_result = await asyncio.to_thread(
            classify_closed_questions, warped, template_map
        )
    except (SheetDetectionError, cv2.error, RuntimeError, ValueError) as exc:
        logger.warning("Master-key classification failed safely: %s", exc)
        await _safe_answer(message, _SHEET_PHOTO_HINT_MSG)
        return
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
    try:
        current_state = await state.get_state()
    except Exception as exc:  # noqa: BLE001
        logger.exception("FSM state read failed in handle_photo: %s", exc)
        current_state = None
    if current_state == ExamCreation.waiting_answer_key_scan.state and bot is not None:
        photo = message.photo[-1]
        try:
            await _process_master_key_bytes(message, state, bot=bot, file_id=photo.file_id)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Master-key photo processing failed safely: %s", exc)
            await _safe_answer(message, _GENERIC_SCAN_ERROR_MSG)
        return

    media_group_id = message.media_group_id
    if media_group_id:
        # Buffer album photos and preserve the active exam_id
        if media_group_id not in _MEDIA_GROUP_BUFFER:
            _MEDIA_GROUP_BUFFER[media_group_id] = []
            data = await state.get_data()
            _MEDIA_GROUP_EXAM_IDS[media_group_id] = (
                data.get("active_exam_id") or data.get("scan_exam_id")
            )
            loop = asyncio.get_running_loop()
            _MEDIA_GROUP_TIMERS[media_group_id] = loop.call_later(
                _MEDIA_GROUP_FLUSH_DELAY,
                lambda mgid=media_group_id: asyncio.create_task(
                    _flush_media_group(mgid, bot)
                ),
            )
        _MEDIA_GROUP_BUFFER[media_group_id].append(message)
    else:
        # _process_single_photo already converts pipeline failures into a
        # friendly message; this guard keeps polling alive on anything else.
        try:
            await _process_single_photo(message, bot, state)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Single photo handling failed safely: %s", exc)
            await _safe_answer(message, _GENERIC_SCAN_ERROR_MSG)


@router.message(F.document)
async def handle_document(message: Message, state: FSMContext, bot: Any = None) -> None:
    # Teacher sending a master answer-key sheet (scan mode)
    bot = bot or getattr(message, "bot", None)
    try:
        current_state = await state.get_state()
    except Exception as exc:  # noqa: BLE001
        logger.exception("FSM state read failed in handle_document: %s", exc)
        return
    if current_state != ExamCreation.waiting_answer_key_scan.state or bot is None:
        return

    document = message.document
    try:
        await _process_master_key_bytes(message, state, bot=bot, file_id=document.file_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Master-key document processing failed safely: %s", exc)
        await _safe_answer(message, _GENERIC_SCAN_ERROR_MSG)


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
        _load_annotation_base(submission.annotated_image_path),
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
        caption=build_result_caption(
            new_name,
            float(submission.score),
            float(submission.total),
            float(submission.percentage),
            wrong_questions=(submission.answers_json or {}).get("wrong"),
            anomalies=submission.anomalies_json or [],
        ),
        reply_markup=submission_actions_keyboard(
            submission_id,
            _flagged_count(submission),
        ),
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

    suggestions = top_roster_matches(ref_name, roster, limit=3)
    await state.set_state(ScanSubmission.waiting_for_new_name)
    await state.update_data(
        edit_submission_id=submission_id,
        rename_suggestions=suggestions,
        active_exam_id=submission.exam_id,
        scan_exam_id=submission.exam_id,
    )
    if suggestions:
        await callback.message.answer(
            "Eng yaqin ismlardan birini tanlang yoki "
            "<b>✍️ Qo'lda yozish</b> orqali kiriting:",
            reply_markup=rename_suggestions_keyboard(submission_id, suggestions),
        )
    else:
        await callback.message.answer("Yangi ism-familiyani yuboring:")
    await callback.answer()


@router.callback_query(F.data.startswith("sub:manrename:"))
async def cb_sub_manual_rename(callback: CallbackQuery, state: FSMContext) -> None:
    """Switch from fuzzy suggestions to free-text name entry (1 tap)."""
    submission_id = int(callback.data.split(":")[2])
    data = await state.get_data()
    active_id = data.get("active_exam_id") or data.get("scan_exam_id")
    await state.set_state(ScanSubmission.waiting_for_new_name)
    await state.update_data(edit_submission_id=submission_id)
    if active_id is not None:
        await state.update_data(
            active_exam_id=int(active_id), scan_exam_id=int(active_id)
        )
    if callback.message is not None:
        await callback.message.answer("Yangi ism-familiyani yozing:")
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
    await _apply_submission_rename(callback.message, submission_id, chosen_name)
    async with async_session_factory() as session:
        sub = await get_submission(session, submission_id=submission_id)
    await _finish_submission_edit(state, fallback_exam_id=sub.exam_id if sub else None)
    await callback.answer("✅ Ism tanlandi")


@router.message(ScanSubmission.waiting_for_new_name)
async def process_new_name(message: Message, state: FSMContext) -> None:
    data = await state.get_data()
    submission_id = data.get("edit_submission_id")
    new_name = (message.text or "").strip()
    if not new_name or not submission_id:
        await message.answer("Iltimos, ism-familiyani kiriting:")
        return
    await _apply_submission_rename(message, int(submission_id), new_name)
    async with async_session_factory() as session:
        sub = await get_submission(session, submission_id=int(submission_id))
    await _finish_submission_edit(state, fallback_exam_id=sub.exam_id if sub else None)


@router.callback_query(F.data.startswith("sub:cancel_edit:"))
async def cb_sub_cancel_edit(callback: CallbackQuery, state: FSMContext) -> None:
    await _finish_submission_edit(state)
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
    await state.update_data(
        edit_submission_id=submission_id,
        active_exam_id=submission.exam_id,
        scan_exam_id=submission.exam_id,
    )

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

    await _finish_submission_edit(
        state, fallback_exam_id=submission.exam_id if submission else None
    )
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


# ---------------------------------------------------------------------------
# Compact quick-fix interface: paginated questions, toggle, typed answer
# ---------------------------------------------------------------------------


def _split_answer_key(answer_key: dict | None) -> tuple[dict, dict]:
    """Return ``(closed_key, open_key)`` supporting flat and nested keys."""
    key = answer_key or {}
    if not isinstance(key, dict):
        return {}, {}
    if "closed" in key or "open" in key:
        return dict(key.get("closed") or {}), dict(key.get("open") or {})
    closed: dict[str, str] = {}
    open_: dict[str, str] = {}
    for k, v in key.items():
        ks, vs = str(k).strip(), str(v).strip()
        if re.match(r"^\d+$", ks) and re.match(r"^[A-Fa-f]$", vs):
            closed[ks] = vs.upper()
        else:
            open_[ks] = vs
    return closed, open_


def _submission_wrong_set(submission: Any) -> set[str]:
    wrong = (submission.answers_json or {}).get("wrong") or []
    return {str(q) for q in wrong}


def _submission_anomaly_map(submission: Any) -> dict[str, str]:
    result: dict[str, str] = {}
    if isinstance(submission.anomalies_json, list):
        for anomaly in submission.anomalies_json:
            if isinstance(anomaly, dict) and anomaly.get("question") is not None:
                result[str(anomaly["question"])] = str(
                    anomaly.get("type") or "uncertain"
                )
    return result


def _flagged_count(submission: Any) -> int:
    """Number of distinct questions needing teacher attention."""
    wrong = _submission_wrong_set(submission)
    anomalies = set(_submission_anomaly_map(submission))
    return len(wrong | anomalies)


def _build_fix_items(submission: Any, answer_key: dict | None) -> list[dict]:
    """Order questions: wrong -> flagged -> open-ended -> remaining correct."""
    closed_key, open_key = _split_answer_key(answer_key)
    wrong = _submission_wrong_set(submission)
    anomalies = _submission_anomaly_map(submission)

    items: list[dict] = []
    seen: set[str] = set()

    def _add(q: str, status: str) -> None:
        qs = str(q)
        if qs in seen:
            return
        seen.add(qs)
        items.append({"q": qs, "status": status})

    for q in wrong:
        _add(q, "wrong")
    for q in anomalies:
        _add(q, "review")
    for q in open_key:
        _add(str(q), "open")
    for q in closed_key:
        _add(str(q), "correct")
    # Fallback when the exam has no answer key at all.
    if not items:
        saved = submission.answers_json or {}
        for q in (saved.get("closed") or {}):
            _add(str(q), "wrong" if str(q) in wrong else "correct")
        for q in (saved.get("open") or {}):
            _add(str(q), "open")
    return items


async def _get_submission_or_answer(
    callback: CallbackQuery, submission_id: int
) -> Any | None:
    async with async_session_factory() as session:
        submission = await get_submission(session, submission_id=submission_id)
    if not submission:
        await callback.answer("❌ Ish topilmadi.")
    return submission


async def _edit_or_send(
    callback: CallbackQuery, text: str, markup: InlineKeyboardMarkup | None = None
) -> None:
    message = callback.message
    if message is None:
        return
    try:
        await message.edit_text(text, reply_markup=markup)
    except Exception:  # noqa: BLE001
        try:
            await message.answer(text, reply_markup=markup)
        except Exception:  # noqa: BLE001
            pass


async def _refresh_submission_card(
    message: Message | None, submission: Any, prefix: str = ""
) -> None:
    """Send a refreshed annotated card with the compact caption + actions."""
    if message is None:
        return
    caption = build_result_caption(
        submission.student_name,
        float(submission.score),
        float(submission.total),
        float(submission.percentage),
        wrong_questions=(submission.answers_json or {}).get("wrong"),
        anomalies=submission.anomalies_json or [],
    )
    if prefix:
        caption = f"{prefix}\n{caption}"
    markup = submission_actions_keyboard(
        int(submission.id), _flagged_count(submission)
    )
    path = submission.annotated_image_path
    if path and os.path.exists(path):
        await message.answer_document(
            FSInputFile(path, filename=submission.renamed_filename),
            caption=caption,
            reply_markup=markup,
        )
    else:
        await message.answer(caption, reply_markup=markup)


@router.callback_query(F.data.startswith("sub:fixmenu:"))
async def cb_sub_fix_menu(callback: CallbackQuery, state: FSMContext) -> None:
    """Show the compact paginated question grid for quick fixes."""
    parts = callback.data.split(":")
    submission_id = int(parts[2])
    page = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0

    async with async_session_factory() as session:
        submission = await get_submission(session, submission_id=submission_id)
        exam = (
            await get_exam(session, exam_id=submission.exam_id)
            if submission
            else None
        )
    if not submission:
        await callback.answer("❌ Ish topilmadi.")
        return

    await state.set_state(None)
    await state.update_data(
        active_exam_id=submission.exam_id, scan_exam_id=submission.exam_id
    )

    items = _build_fix_items(submission, exam.answer_key_json if exam else {})
    keyboard = fix_questions_keyboard(submission_id, items, page=page)
    await _edit_or_send(
        callback,
        f"🛠 <b>Tuzatish</b> — {html.escape(submission.student_name)}\n"
        "Savolni tanlang: ❌ xato · ⚠️ shubhali · 📝 ochiq · ✅ to'g'ri",
        keyboard,
    )
    await callback.answer()


@router.callback_query(F.data.startswith("sub:q:"))
async def cb_sub_question(callback: CallbackQuery, state: FSMContext) -> None:
    """Open one question's detail card with toggle / new-answer actions."""
    parts = callback.data.split(":", 3)
    submission_id = int(parts[2])
    question = parts[3]

    async with async_session_factory() as session:
        submission = await get_submission(session, submission_id=submission_id)
        exam = (
            await get_exam(session, exam_id=submission.exam_id)
            if submission
            else None
        )
    if not submission:
        await callback.answer("❌ Ish topilmadi.")
        return

    closed_key, open_key = _split_answer_key(exam.answer_key_json if exam else {})
    is_open = question in open_key
    key_answer = open_key.get(question) if is_open else closed_key.get(question)

    saved = submission.answers_json or {}
    student_answer = (saved.get("open") or {}).get(question) if is_open else (
        saved.get("closed") or {}
    ).get(question)
    is_correct = question not in _submission_wrong_set(submission)

    await state.set_state(None)
    await state.update_data(
        active_exam_id=submission.exam_id, scan_exam_id=submission.exam_id
    )
    await _edit_or_send(
        callback,
        build_question_detail(
            question,
            key_answer,
            student_answer,
            is_correct,
            is_open=is_open,
        ),
        question_actions_keyboard(
            submission_id, question, is_correct=is_correct
        ),
    )
    await callback.answer()


@router.callback_query(F.data.startswith("sub:toggle:"))
async def cb_sub_toggle(callback: CallbackQuery, state: FSMContext) -> None:
    """Toggle a question ✅ correct / ❌ wrong, re-grade and refresh the card."""
    parts = callback.data.split(":", 3)
    submission_id = int(parts[2])
    question = parts[3]

    async with async_session_factory() as session:
        submission = await get_submission(session, submission_id=submission_id)
        if not submission:
            await callback.answer("❌ Ish topilmadi.")
            return
        currently_correct = question not in _submission_wrong_set(submission)
        updated = await update_submission_question(
            session,
            submission_id=submission_id,
            question=question,
            correct=not currently_correct,
        )
        await session.commit()

    if not updated:
        await callback.answer("❌ Ish topilmadi.")
        return

    await state.set_state(None)
    await state.update_data(
        active_exam_id=updated.exam_id, scan_exam_id=updated.exam_id
    )

    closed_key, open_key = _split_answer_key(
        (await _exam_answer_key(updated.exam_id)) or {}
    )
    is_open = question in open_key
    key_answer = open_key.get(question) if is_open else closed_key.get(question)
    new_correct = question not in _submission_wrong_set(updated)
    await _edit_or_send(
        callback,
        build_question_detail(
            question, key_answer, None, new_correct, is_open=is_open
        ),
        question_actions_keyboard(
            submission_id, question, is_correct=new_correct
        ),
    )
    await _refresh_submission_card(
        callback.message,
        updated,
        prefix="✅ Yangilandi" if new_correct else "❌ Xato deb belgilandi",
    )
    await callback.answer("✅ Yangilandi" if new_correct else "❌ Belgi o'zgartirildi")


async def _exam_answer_key(exam_id: int) -> dict | None:
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id)
    return exam.answer_key_json if exam else None


@router.callback_query(F.data.startswith("sub:ans:"))
async def cb_sub_answer(callback: CallbackQuery, state: FSMContext) -> None:
    """Prompt the teacher to type a new answer for one question."""
    parts = callback.data.split(":", 3)
    submission_id = int(parts[2])
    question = parts[3]

    submission = await _get_submission_or_answer(callback, submission_id)
    if not submission:
        return

    await state.set_state(ScanSubmission.waiting_for_new_answer)
    await state.update_data(
        edit_submission_id=submission_id,
        edit_question=question,
        active_exam_id=submission.exam_id,
        scan_exam_id=submission.exam_id,
    )
    if callback.message is not None:
        await callback.message.answer(
            f"✍️ <b>{html.escape(question)}-savol</b> uchun yangi javobni yozing "
            "(masalan <code>A</code> yoki <code>1/2</code>):"
        )
    await callback.answer()


@router.message(ScanSubmission.waiting_for_new_answer)
async def process_new_answer(message: Message, state: FSMContext) -> None:
    data = await state.get_data()
    submission_id = data.get("edit_submission_id")
    question = data.get("edit_question")
    answer = (message.text or "").strip()
    if not submission_id or not question or not answer:
        await message.answer("Iltimos, javobni kiriting:")
        return

    async with async_session_factory() as session:
        submission = await update_submission_question(
            session,
            submission_id=int(submission_id),
            question=str(question),
            answer=answer,
        )
        await session.commit()
    if not submission:
        await message.answer("❌ Ish topilmadi.")
        await _finish_submission_edit(state)
        return

    await _refresh_submission_card(
        message, submission, prefix=f"✍️ {question}-savol yangilandi"
    )
    await _finish_submission_edit(state, fallback_exam_id=submission.exam_id)


# ---------------------------------------------------------------------------
# Delete confirmation
# ---------------------------------------------------------------------------


async def _ask_delete(callback: CallbackQuery) -> None:
    submission_id = int(callback.data.split(":")[2])
    async with async_session_factory() as session:
        submission = await get_submission(session, submission_id=submission_id)
    if not submission:
        await callback.answer("❌ Ish topilmadi.")
        return
    await _edit_or_send(
        callback,
        f"🗑 <b>{html.escape(submission.student_name)}</b> ishini o'chirasizmi?\n"
        "Bu amalni ortga qaytarib bo'lmaydi.",
        delete_confirm_keyboard(submission_id),
    )
    await callback.answer()


@router.callback_query(F.data.startswith("sub:delask:"))
async def cb_sub_delete_ask(callback: CallbackQuery) -> None:
    await _ask_delete(callback)


# Legacy callback alias (old keyboards pointed straight at sub:delete).
@router.callback_query(F.data.startswith("sub:delete:"))
async def cb_sub_delete_legacy(callback: CallbackQuery) -> None:
    await _ask_delete(callback)


@router.callback_query(F.data.startswith("sub:delok:"))
async def cb_sub_delete_confirm(callback: CallbackQuery) -> None:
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
    await _edit_or_send(callback, "🗑 Ish o'chirildi.")
    await callback.answer("🗑 O'chirildi")


# ---------------------------------------------------------------------------
# Review queue: cycle through Noma'lum / low-confidence submissions
# ---------------------------------------------------------------------------


async def _send_review_card(
    message: Message | None, exam_id: int, index: int
) -> None:
    if message is None:
        return
    async with async_session_factory() as session:
        queue = await get_review_queue(session, exam_id=exam_id)
    if not queue:
        await message.answer("✅ Tekshirish kerak bo'lgan ish yo'q.")
        return

    index = max(0, min(index, len(queue) - 1))
    submission = queue[index]
    caption = (
        f"⚠️ <b>Tekshirish kerak</b> ({index + 1}/{len(queue)})\n"
        + build_result_caption(
            submission.student_name,
            float(submission.score),
            float(submission.total),
            float(submission.percentage),
            wrong_questions=(submission.answers_json or {}).get("wrong"),
            anomalies=submission.anomalies_json or [],
        )
    )
    markup = review_nav_keyboard(
        exam_id, index, len(queue), int(submission.id)
    )
    path = submission.annotated_image_path
    if path and os.path.exists(path):
        await message.answer_document(
            FSInputFile(path, filename=submission.renamed_filename),
            caption=caption,
            reply_markup=markup,
        )
    else:
        await message.answer(caption, reply_markup=markup)


@router.callback_query(F.data.startswith("review:start:"))
async def cb_review_start(callback: CallbackQuery, state: FSMContext) -> None:
    exam_id = int(callback.data.split(":")[2])
    await state.set_state(None)
    await state.update_data(active_exam_id=exam_id, scan_exam_id=exam_id)
    await _send_review_card(callback.message, exam_id, 0)
    await callback.answer()


@router.callback_query(F.data.startswith("review:go:"))
async def cb_review_go(callback: CallbackQuery, state: FSMContext) -> None:
    parts = callback.data.split(":")
    exam_id = int(parts[2])
    index = int(parts[3]) if len(parts) > 3 and parts[3].lstrip("-").isdigit() else 0
    await state.set_state(None)
    await state.update_data(active_exam_id=exam_id, scan_exam_id=exam_id)
    await _send_review_card(callback.message, exam_id, index)
    await callback.answer()


@router.callback_query(F.data.startswith("review:done:"))
async def cb_review_done(callback: CallbackQuery, state: FSMContext) -> None:
    exam_id = int(callback.data.split(":")[2])
    await state.set_state(None)
    await state.update_data(active_exam_id=exam_id, scan_exam_id=exam_id)
    await _edit_or_send(callback, "✅ Tekshiruv yakunlandi.")
    await callback.answer("✅ Tugatildi")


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
        await _finish_submission_edit(state)
        return

    total = float(submission.total)
    pct = float(submission.percentage)

    output_dir = os.path.dirname(submission.annotated_image_path) or "uploads/annotated"
    os.makedirs(output_dir, exist_ok=True)
    template_map = (await _get_template_map(submission.exam_id)) or {}
    saved_path, renamed_filename = await asyncio.to_thread(
        annotate_and_save,
        _load_annotation_base(submission.annotated_image_path),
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
    await _finish_submission_edit(state, fallback_exam_id=submission.exam_id)


async def _get_template_map(exam_id: int) -> dict[str, Any] | None:
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id)
    return exam.template_map_json if exam else None
