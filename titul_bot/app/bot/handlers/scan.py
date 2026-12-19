"""Phase 4 — Telegram bot handlers: answer-sheet scanning.

Handles single photos and media groups (albums up to 10 photos), runs the full
OMR pipeline, saves submissions, and returns annotated documents with
auto-renamed filenames. Also handles rename/score-edit/delete callbacks.
"""

from __future__ import annotations

import asyncio
import html
import inspect
import logging
import os
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import aiohttp
import cv2
import numpy as np
from aiogram import F, Router
from aiogram.fsm.context import FSMContext
from aiogram.types import (
    BufferedInputFile,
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
    safe_caption,
    safe_message_text,
)
from app.bot.states import ExamCreation, ScanSubmission
from app.config import settings
from app.db.models import normalize_variant, parse_variant_label
from app.db.session import async_session_factory
from app.db.repository import (
    approve_submission,
    compute_student_progress_deltas,
    create_teacher,
    find_duplicate_submission,
    get_exam,
    get_exam_answer_key,
    get_exams_by_teacher,
    get_group,
    get_submissions_by_exam,
    get_submission_for_teacher,
    get_teacher,
    create_submission,
    update_submission_name_or_score,
    get_submission,
    delete_submission,
    override_submission_question,
    get_review_queue,
    set_submission_telegram_file_id,
    update_submission_question,
    switch_submission_variant,
)
from app.services.cleanup_service import extract_telegram_file_id, safe_remove_file
from app.services.sheet_generator import generate_exam_sheet, render_synthetic_sheet  # type: ignore
from app.services.omr_engine import (
    warp_sheet,
    warp_document_fallback,
    normalize_illumination,
    decode_qr,
    detect_variant_bubbles,
    cross_check_variant_scores,
    classify_closed_questions,
    crop_handwriting_regions,
    crop_header_variant_box,
    crop_external_header_variant,
    crop_uncertain_rows,
    annotate_and_save,
    read_image,
    SheetDetectionError,
)
from app.services.ocr_service import (
    _describe_expected_questions,
    full_sheet_to_grader_inputs,
    get_ocr_provider,
    normalize_ocr_student_name,
)
from app.services.math_grader import grade_submission
from app.services.pdf_service import (
    DEFAULT_PDF_DPI,
    is_blank_page,
    render_pdf_page_bgr,
)
from app.services.export_service import export_exam_excel
from app.services.rasch_service import compute_rasch_1pl, is_milliy_sertifikat_45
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
_AI_TEMP_UNAVAILABLE_MSG = (
    "⚠️ AI vaqtincha javob bermadi (limit/tarmoq). Ushbu rasmni qayta yuboring."
)


def _decode_image_bytes_sync(image_bytes: bytes | None) -> np.ndarray | None:
    """Decode JPEG/PNG bytes, returning ``None`` on corrupt or oversize images."""
    if not image_bytes:
        return None
    nparr: np.ndarray | None = None
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        if nparr.size == 0:
            return None
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            return None
        max_pixels = int(getattr(settings, "MAX_IMAGE_PIXELS", 25_000_000))
        h, w = img.shape[:2]
        if h * w > max_pixels:
            logger.warning("Rejected oversized image: %dx%d (%d px)", w, h, h * w)
            return None
        return img
    except (cv2.error, ValueError, TypeError) as exc:
        logger.warning("Image decode failed: %s", exc)
        return None
    finally:
        nparr = None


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


def _resolve_exam_variant(exam: Any, raw_variant: Any) -> tuple[str, bool]:
    """Resolve detected variant against ``exam`` -> ``(variant, undetected)``.

    Falls back safely to ``"1"`` when undetected or unconfigured, and sets
    ``undetected=True`` when the exam has multiple variants configured so the
    result card and review queue flag it cleanly for the teacher.
    """
    has_multi = bool(getattr(exam, "has_multiple_variants", False))
    parsed = parse_variant_label(raw_variant)
    if parsed is not None:
        if hasattr(exam, "has_variant") and exam.has_variant(parsed):
            return parsed, False
        if not has_multi:
            return "1", False
        # Detected variant number isn't configured on this multi-variant exam
        return "1", True
    return "1", has_multi


def _save_warped_raw_sync(warped_bgr: np.ndarray, exam_id: int) -> str:
    """Save clean warped sheet JPG under ``uploads/raw`` for crisp re-annotation."""
    raw_dir = Path("uploads") / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / f"exam_{exam_id}_{uuid.uuid4().hex[:12]}.jpg"
    ok, buf = cv2.imencode(".jpg", warped_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return ""
    try:
        out_path.write_bytes(buf.tobytes())
        return str(out_path)
    except OSError:
        return ""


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


async def _get_submission_rasch_explanation(
    exam: Any, submission_id: int
) -> dict[str, Any] | None:
    """Compute 1PL Rasch explanation ONLY for 45-question Milliy Sertifikat exams."""
    if not exam or not is_milliy_sertifikat_45(exam):
        return None
    try:
        async with async_session_factory() as session:
            all_subs = await get_submissions_by_exam(session, exam_id=int(exam.id))
        if not all_subs:
            return None
        answer_key = getattr(exam, "answer_key_json", None) or {}
        variants_map = (
            exam.get_variants_map() if hasattr(exam, "get_variants_map") else None
        )
        rasch = compute_rasch_1pl(all_subs, answer_key, variants_map=variants_map)
        return rasch["per_submission"].get(int(submission_id))
    except Exception as exc:  # noqa: BLE001 - never break scan delivery
        logger.warning("Rasch explanation failed for sub %s: %s", submission_id, exc)
        return None


# ---------------------------------------------------------------------------
# Media group buffering
# ---------------------------------------------------------------------------

# Key format: "{user_id}:{media_group_id}" to isolate concurrent albums from different users
_MEDIA_GROUP_BUFFER: dict[str, list[Message]] = {}
_MEDIA_GROUP_TIMERS: dict[str, Any] = {}
_MEDIA_GROUP_EXAM_IDS: dict[str, int | None] = {}
_EXAM_SAVE_LOCKS: dict[int, asyncio.Lock] = {}
_MEDIA_GROUP_FLUSH_DELAY = 1.5  # seconds


def _get_exam_save_lock(exam_id: int) -> asyncio.Lock:
    """Per-exam async lock preventing race conditions on concurrent duplicate checks."""
    if len(_EXAM_SAVE_LOCKS) > 256:
        # Prune unlocked entries so memory stays bounded on the 700 MB VPS.
        for k in [eid for eid, lck in _EXAM_SAVE_LOCKS.items() if not lck.locked()]:
            _EXAM_SAVE_LOCKS.pop(k, None)
    lock = _EXAM_SAVE_LOCKS.get(exam_id)
    if lock is None:
        lock = asyncio.Lock()
        _EXAM_SAVE_LOCKS[exam_id] = lock
    return lock


async def _compute_exam_rasch_for_summary(
    exam_id: int | None,
) -> tuple[bool, dict[str, Any] | None]:
    """Recompute cohort-wide 1PL Rasch across ALL DB submissions for ``exam_id``."""
    if exam_id is None:
        return False, None
    try:
        async with async_session_factory() as session:
            exam = await get_exam(session, exam_id=int(exam_id))
            if not exam or not is_milliy_sertifikat_45(exam):
                return False, None
            all_subs = await get_submissions_by_exam(session, exam_id=int(exam_id))
        if not all_subs:
            return True, None
        answer_key = getattr(exam, "answer_key_json", None) or {}
        variants_map = (
            exam.get_variants_map() if hasattr(exam, "get_variants_map") else None
        )
        rasch = compute_rasch_1pl(all_subs, answer_key, variants_map=variants_map)
        return True, rasch
    except Exception as exc:  # noqa: BLE001 - never block batch summary delivery
        logger.warning("Batch Rasch recomputation failed for exam %s: %s", exam_id, exc)
        return False, None
_MAX_ALBUM_SIZE = 10  # Telegram album hard limit; protects VPS RAM
_ALBUM_CONCURRENCY = 3
_BATCH_PACING_DELAY = 1.5  # polite inter-sheet delay for real Vision API bursts


def _media_group_key(user_id: int, media_group_id: str) -> str:
    """Generate isolated buffer key per user."""
    return f"{user_id}:{media_group_id}"


async def _flush_media_group(user_id: int, media_group_id: str, bot: Any) -> None:
    """Process a buffered media group with live progress + a summary card."""
    key = _media_group_key(user_id, media_group_id)
    messages = _MEDIA_GROUP_BUFFER.pop(key, [])
    _MEDIA_GROUP_TIMERS.pop(key, None)
    exam_id_override = _MEDIA_GROUP_EXAM_IDS.pop(key, None)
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
    pacing_lock = asyncio.Lock()
    last_sheet_started = 0.0
    done = 0
    results: list[dict[str, Any]] = []

    async def _pace_batch_slot() -> None:
        nonlocal last_sheet_started
        if settings.OCR_MODE != "real" or _BATCH_PACING_DELAY <= 0:
            return
        async with pacing_lock:
            now = time.monotonic()
            if last_sheet_started > 0.0:
                wait_for = _BATCH_PACING_DELAY - (now - last_sheet_started)
                if wait_for > 0:
                    await asyncio.sleep(wait_for)
            last_sheet_started = time.monotonic()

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
        await _edit_status(f"⏳ {done}/{total} tekshirildi...")

    async def _process_bounded(msg: Message) -> None:
        nonlocal done
        async with sem:
            await _pace_batch_slot()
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

    exam_id = (results[0].get("exam_id") if results else None) or exam_id_override
    is_rasch_exam, rasch_summary = (
        await _compute_exam_rasch_for_summary(int(exam_id))
        if results and exam_id is not None
        else (False, None)
    )
    summary_text, flagged = build_batch_summary(
        results,
        is_rasch=is_rasch_exam,
        rasch_data=rasch_summary,
    )
    summary_markup = None
    if results and exam_id is not None:
        summary_markup = batch_summary_keyboard(int(exam_id), flagged)

    # Pre-generate Excel before emitting the summary card so the summary card
    # and the .xlsx attachment arrive immediately back-to-back.
    prepared_excel = (
        await _prepare_auto_excel(int(exam_id))
        if results and exam_id is not None
        else None
    )

    edited = await _edit_status(summary_text, summary_markup)
    if not edited:
        try:
            await messages[0].answer(summary_text, reply_markup=summary_markup)
        except Exception:  # noqa: BLE001
            logger.warning("Could not send album summary for %s", media_group_id)

    if prepared_excel is not None:
        await _send_prepared_excel(messages[0], prepared_excel)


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


async def _actor_teacher_id(target: Message | CallbackQuery) -> int | None:
    user = getattr(target, "from_user", None)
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


async def _resolve_active_exam_id(
    message: Message,
    state: FSMContext | None,
    exam_id_override: int | None = None,
) -> int | None:
    """Resolve active exam ID from override -> FSM state -> teacher's latest exam."""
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
    return int(exam_id) if exam_id is not None else None


async def _prepare_auto_excel(exam_id: int) -> tuple[str, str, int] | None:
    """Build the latest 2-sheet Excel file on disk -> ``(path, filename, count)``."""
    try:
        async with async_session_factory() as session:
            exam = await get_exam(session, exam_id=exam_id)
            if not exam:
                return None
            submissions = await get_submissions_by_exam(session, exam_id=exam_id)
            progress_deltas = await compute_student_progress_deltas(
                session, exam_id=exam_id
            )
        if not submissions:
            return None

        os.makedirs("exports", exist_ok=True)
        safe_title = (
            re.sub(r'[\\/:*?"<>|\s]+', "_", (exam.title or "").strip()).strip("_")
            or f"exam_{exam_id}"
        )
        out_path = os.path.join("exports", f"exam_{exam_id}_{safe_title}_results.xlsx")
        await asyncio.to_thread(
            export_exam_excel,
            exam,
            submissions,
            out_path,
            progress_deltas=progress_deltas,
        )
        return out_path, f"{safe_title}_natijalar.xlsx", len(submissions)
    except Exception as exc:  # noqa: BLE001 - auto-export is best-effort
        logger.warning("Auto-Excel generation failed for exam %s: %s", exam_id, exc)
        return None


async def _send_submission_document_and_cleanup(
    target_message: Message,
    *,
    submission_id: int,
    annotated_path: str | None,
    raw_path: str | None,
    filename: str,
    caption: str,
    reply_markup: InlineKeyboardMarkup | None = None,
    existing_file_id: str | None = None,
) -> str | None:
    """Send annotated sheet to Telegram, persist ``telegram_file_id``, and immediately delete local files."""
    sent_msg: Any = None
    try:
        if annotated_path and os.path.exists(annotated_path):
            file_bytes = await asyncio.to_thread(Path(annotated_path).read_bytes)
            sent_msg = await target_message.answer_document(
                BufferedInputFile(
                    file_bytes,
                    filename=filename or os.path.basename(annotated_path),
                ),
                caption=caption,
                reply_markup=reply_markup,
            )
        elif existing_file_id:
            sent_msg = await target_message.answer_document(
                existing_file_id,
                caption=caption,
                reply_markup=reply_markup,
            )
        else:
            await target_message.answer(caption, reply_markup=reply_markup)
            return existing_file_id
    finally:
        safe_remove_file(annotated_path, raw_path)
        if annotated_path:
            parent = os.path.dirname(annotated_path)
            if parent and os.path.basename(os.path.dirname(parent)) == "annotated":
                try:
                    os.rmdir(parent)
                except OSError:
                    pass

    file_id = extract_telegram_file_id(sent_msg) or existing_file_id
    if file_id:
        async with async_session_factory() as session:
            await set_submission_telegram_file_id(
                session, submission_id=int(submission_id), telegram_file_id=file_id
            )
            await session.commit()
    return file_id


async def _send_prepared_excel(
    message: Message, prepared: tuple[str, str, int]
) -> str | None:
    """Send a pre-built ``.xlsx`` report immediately below the Batch Summary Card and delete local file."""
    out_path, filename, count = prepared
    try:
        xlsx_bytes = await asyncio.to_thread(Path(out_path).read_bytes)
        await message.answer_document(
            BufferedInputFile(xlsx_bytes, filename=filename),
            caption=f"📊 Excel hisobot tayyor ({count} ta ish).",
        )
        return out_path
    except Exception as exc:  # noqa: BLE001
        logger.warning("Auto-Excel send failed (%s): %s", out_path, exc)
        return None
    finally:
        safe_remove_file(out_path)


async def _send_auto_excel(message: Message, exam_id: int) -> str | None:
    """Generate and immediately send the latest 2-sheet Excel report for ``exam_id``."""
    prepared = await _prepare_auto_excel(exam_id)
    if prepared is None:
        return None
    return await _send_prepared_excel(message, prepared)


async def _grade_image_bgr(
    image_bgr: np.ndarray,
    exam: Any,
    *,
    send_document_to: Message | None = None,
    notify_errors_to: Message | None = None,
    fallback_bytes: bytes | None = None,
) -> dict[str, Any] | None:
    """Run the full OMR/OCR/Grading/Annotation/DB pipeline on one decoded BGR image.

    Shared by single photos, albums, and lazy multi-page PDF page processing.
    """
    provider = get_ocr_provider()
    detected_exam_id = int(exam.id)
    detected_variant = "1"
    variant_undetected = False
    variant_source = "default"
    variant_warning: str | None = None
    raw_variant: str | None = None
    raw_variant_source = "none"
    raw_variant_confidence = 0.0
    answer_key = get_exam_answer_key(exam, "1")
    template_map: dict[str, Any] = {}

    warped: np.ndarray | None = None
    name_png: bytes | None = None
    open_grid_png: bytes | None = None
    warped_bytes: bytes | None = None
    header_crop: bytes | None = None
    ext_header_crop: bytes | None = None
    ambiguous_crops: list[dict] | None = None
    output_dir = ""
    temp_files: list[str] = []
    raw_image_path = ""
    saved_path = ""
    renamed_filename = ""
    submission_id = 0
    duplicate_of_id = None
    score = 0.0
    total = 0.0
    pct = 0.0
    wrong_q = []
    anomalies = []
    flagged_count = 0

    try:
        # 1. Try canonical ArUco warp first (auto-orienting 90/180/270 deg);
        #    fall back to external/BMB document warp (with 180 deg orientation check).
        warped, aruco_ok = await asyncio.to_thread(_warp_with_fallback_sync, image_bgr)

        if aruco_ok:
            # 2. Decode QR (fallback to exam_id)
            qr = await asyncio.to_thread(decode_qr, warped)
            if qr and qr.get("exam_id"):
                detected_exam_id = int(qr["exam_id"])

            # 3. Get template map + roster (enforce same teacher ownership)
            async with async_session_factory() as session:
                qr_exam = await get_exam(
                    session,
                    exam_id=detected_exam_id,
                    teacher_id=int(exam.teacher_id),
                )
                if not qr_exam:
                    if notify_errors_to is not None:
                        await notify_errors_to.answer(
                            "⛔ Bu titul varaq boshqa o'qituvchining imtihoniga tegishli."
                        )
                    return None
                exam = qr_exam
                group = (
                    await get_group(session, group_id=exam.group_id)
                    if exam and exam.group_id
                    else None
                )
            if not exam or not exam.template_map_json:
                if notify_errors_to is not None:
                    await notify_errors_to.answer(
                        "❌ Bu imtihon uchun shablon (template_map) topilmadi. "
                        "Iltimos, avval PDF generatsiya qiling."
                    )
                return None
            template_map = exam.template_map_json

            # Lock 1: QR payload variant -> optional OMR variant bubbles
            raw_variant = parse_variant_label(qr.get("variant")) if qr else None
            if raw_variant is not None:
                raw_variant_source = "qr"
                raw_variant_confidence = 1.0
            elif template_map.get("variant_bubbles"):
                bubble_v = await asyncio.to_thread(
                    detect_variant_bubbles, warped, template_map
                )
                if bubble_v is not None:
                    raw_variant = bubble_v
                    raw_variant_source = "omr_bubble"
                    raw_variant_confidence = 0.92

            # Lock 2: Tight crop-only header badge Vision OCR fallback
            if (
                raw_variant is None
                and exam.has_multiple_variants
                and (
                    hasattr(provider, "extract_header_variant_with_confidence")
                    or hasattr(provider, "extract_header_variant")
                )
            ):
                header_crop = await asyncio.to_thread(crop_header_variant_box, warped)
                if header_crop:
                    try:
                        if hasattr(provider, "extract_header_variant_with_confidence"):
                            raw_variant, raw_variant_confidence = (
                                await provider.extract_header_variant_with_confidence(
                                    header_crop
                                )
                            )
                        else:
                            raw_variant = await provider.extract_header_variant(
                                header_crop
                            )
                            raw_variant_confidence = 0.85 if raw_variant else 0.0
                        if raw_variant is not None:
                            raw_variant_source = "header_ocr"
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Header variant crop OCR failed: %s", exc)
                    finally:
                        header_crop = None

            effective_roster = exam.roster_json or (group.roster_json if group else None)

            # 4. Classify closed questions with row-relative OMR calibration
            closed_result = await asyncio.to_thread(
                classify_closed_questions, warped, template_map
            )

            # 5. Route ONLY uncertain / double_mark / multi rows (e.g. crossed-out X
            #    vs intentionally filled bubble) to single-row Vision OCR
            ambiguous_questions = [
                q
                for q, ans in closed_result.get("answers", {}).items()
                if ans.get("state") in ("uncertain", "double_mark", "multi")
            ]
            if ambiguous_questions:
                ambiguous_crops = await asyncio.to_thread(
                    crop_uncertain_rows, warped, template_map, ambiguous_questions
                )
                if ambiguous_crops and hasattr(provider, "_vision_json_multi"):
                    try:
                        uncertain_ocr = await provider._vision_json_multi(
                            images_b64=[c["image_b64"] for c in ambiguous_crops],
                            prompt=(
                                "Each image shows one row of answer bubbles from a math exam sheet "
                                "(options A-D or A-F). Identify which single letter is intentionally "
                                "filled. If one bubble is crossed out with an X and another is solidly "
                                "filled, pick the intentionally filled bubble. If two bubbles are "
                                "equally filled with no cross-out or none is marked, return null. "
                                "Return ONLY strict JSON: "
                                '{"answers": {"<question>": {"selected": "A"|"B"|"C"|"D"|"E"|"F"|null, '
                                '"confidence": 0.0-1.0}}}. '
                                "Images in order correspond to questions: "
                                f"{[c['question'] for c in ambiguous_crops]}."
                            ),
                            fallback={"answers": {}},
                            max_tokens=2048,
                        )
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
                                closed_result["anomalies"] = [
                                    a for a in closed_result.get("anomalies", [])
                                    if str(a.get("question")) != qs
                                ]
                    except Exception as exc:
                        logger.warning("Uncertain/multi bubble OCR failed: %s", exc)
                    finally:
                        ambiguous_crops = None

            # 6. Crop handwriting regions (ink pre-filter skips empty open boxes)
            name_png, open_grid_png, non_blank_labels, blank_labels = await asyncio.to_thread(
                crop_handwriting_regions, warped, template_map, return_details=True
            )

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
                if notify_errors_to is not None:
                    await notify_errors_to.answer(f"❌ {html.escape(str(exc))}")
                return None
            finally:
                name_png = None
                open_grid_png = None
            open_answers_map = ocr_result.setdefault("open_answers", {})
            for lbl in blank_labels:
                open_answers_map.setdefault(
                    lbl, {"value": "", "confidence": 0.0, "status": "blank"}
                )

            # Lock 3: Cross-Variant Auto-Check & Auto-Mismatch Guard (closed + open)
            if exam.has_multiple_variants:
                xcheck = cross_check_variant_scores(
                    closed_result,
                    exam.get_variants_map(),
                    open_result=ocr_result,
                    detected_variant=raw_variant,
                    detected_source=raw_variant_source,
                    detection_confidence=raw_variant_confidence,
                )
                detected_variant = xcheck["selected_variant"]
                variant_undetected = bool(xcheck["variant_undetected"])
                variant_source = str(xcheck["variant_source"])
                variant_warning = xcheck["mismatch_warning"]
            else:
                detected_variant, variant_undetected = _resolve_exam_variant(
                    exam, raw_variant
                )
                variant_source = raw_variant_source if raw_variant else "default"
            answer_key = get_exam_answer_key(exam, detected_variant)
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
            warped_bytes = buf.tobytes() if ok else (fallback_bytes or b"")
            buf = None
            _, expected_closed_map, expected_open_labels = _describe_expected_questions(
                exam.sections_json or [], answer_key
            )
            expected_closed_qs = list(expected_closed_map.keys())
            try:
                sig = inspect.signature(provider.extract_full_sheet)
                if "closed_questions" in sig.parameters and "open_questions" in sig.parameters:
                    full_result = await provider.extract_full_sheet(
                        warped_bytes,
                        exam.sections_json or [],
                        answer_key,
                        closed_questions=expected_closed_qs,
                        open_questions=expected_open_labels,
                    )
                else:
                    full_result = await provider.extract_full_sheet(
                        warped_bytes, exam.sections_json or [], answer_key
                    )
            except RuntimeError as exc:
                logger.warning("External BMB Vision OCR failed: %s", exc)
                if notify_errors_to is not None:
                    await notify_errors_to.answer(_AI_TEMP_UNAVAILABLE_MSG)
                return None
            finally:
                warped_bytes = None

            raw_variant = (
                parse_variant_label(full_result.get("variant"))
                if isinstance(full_result, dict)
                else None
            )
            if raw_variant is not None:
                raw_variant_source = "full_ocr"
                raw_variant_confidence = float(
                    full_result.get("variant_confidence", 0.85) or 0.85
                )
            elif exam.has_multiple_variants and (
                hasattr(provider, "extract_header_variant_with_confidence")
                or hasattr(provider, "extract_header_variant")
            ):
                # Lock 2: cropped external header strip OCR (enhanced, 0..45%)
                ext_header_crop = await asyncio.to_thread(
                    crop_external_header_variant, warped, top_ratio=0.45
                )
                if ext_header_crop:
                    try:
                        if hasattr(provider, "extract_header_variant_with_confidence"):
                            raw_variant, raw_variant_confidence = (
                                await provider.extract_header_variant_with_confidence(
                                    ext_header_crop
                                )
                            )
                        else:
                            raw_variant = await provider.extract_header_variant(
                                ext_header_crop
                            )
                            raw_variant_confidence = 0.85 if raw_variant else 0.0
                        if raw_variant is not None:
                            raw_variant_source = "header_ocr"
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("External header variant OCR failed: %s", exc)
                    finally:
                        ext_header_crop = None

            closed_result, ocr_result = full_sheet_to_grader_inputs(full_result)

            # Never silently save a fake 0/N Noma'lum submission when external OCR
            # extracted zero answers (rate-limit / empty JSON / unreadable image).
            extracted_closed = sum(
                1
                for a in (closed_result.get("answers") or {}).values()
                if isinstance(a, dict) and a.get("selected") not in (None, "")
            )
            extracted_open = sum(
                1
                for a in (ocr_result.get("open_answers") or {}).values()
                if isinstance(a, dict) and str(a.get("value") or "").strip() != ""
            )
            if (extracted_closed + extracted_open) == 0:
                logger.warning(
                    "External OCR extracted 0 answers for exam %s; refusing to save fake 0/N submission",
                    detected_exam_id,
                )
                if notify_errors_to is not None:
                    await notify_errors_to.answer(_AI_TEMP_UNAVAILABLE_MSG)
                return None

            # Lock 3: Cross-Variant Auto-Check & Auto-Mismatch Guard (closed + open)
            if exam.has_multiple_variants:
                xcheck = cross_check_variant_scores(
                    closed_result,
                    exam.get_variants_map(),
                    open_result=ocr_result,
                    detected_variant=raw_variant,
                    detected_source=raw_variant_source,
                    detection_confidence=raw_variant_confidence,
                )
                detected_variant = xcheck["selected_variant"]
                variant_undetected = bool(xcheck["variant_undetected"])
                variant_source = str(xcheck["variant_source"])
                variant_warning = xcheck["mismatch_warning"]
            else:
                detected_variant, variant_undetected = _resolve_exam_variant(
                    exam, raw_variant
                )
                variant_source = raw_variant_source if raw_variant else "default"
            answer_key = get_exam_answer_key(exam, detected_variant)

        raw_ocr_name = normalize_ocr_student_name(ocr_result.get("student_name"))
        student_name = match_student_name(raw_ocr_name, effective_roster)

        # 7. Grade
        grading_result = grade_submission(closed_result, ocr_result, answer_key)

        # 8. Save clean warped copy & annotate
        raw_image_path = await asyncio.to_thread(
            _save_warped_raw_sync, warped, detected_exam_id
        )
        if raw_image_path:
            temp_files.append(raw_image_path)
        output_dir = os.path.join("uploads", "annotated", uuid.uuid4().hex[:10])
        os.makedirs(output_dir, exist_ok=True)
        is_external_sheet = not aruco_ok
        saved_path, renamed_filename = await asyncio.to_thread(
            annotate_and_save,
            warped,
            {} if is_external_sheet else template_map,
            {**grading_result, "answer_key": answer_key, "variant": detected_variant},
            student_name,
            output_dir,
            is_external=is_external_sheet,
        )
        if saved_path:
            temp_files.append(saved_path)
        warped = None

        # 9. Save submission to DB
        per_question = grading_result.get("per_question", {})
        closed_key = (answer_key.get("closed") or {}) if isinstance(answer_key, dict) else {}
        open_key = (answer_key.get("open") or {}) if isinstance(answer_key, dict) else {}
        saved_answers_json: dict[str, Any] = {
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
        }
        if is_external_sheet:
            saved_answers_json["is_external"] = True
        if variant_undetected:
            saved_answers_json["variant_undetected"] = True
        if variant_source and variant_source != "default":
            saved_answers_json["variant_source"] = variant_source
        if variant_warning:
            saved_answers_json["variant_warning"] = variant_warning

        async with _get_exam_save_lock(detected_exam_id):
            async with async_session_factory() as session:
                submission = await create_submission(
                    session,
                    exam_id=detected_exam_id,
                    student_name=student_name,
                    raw_ocr_name=raw_ocr_name,
                    variant=detected_variant,
                    score=float(grading_result["score"]),
                    total=float(grading_result["total"]),
                    answers_json=saved_answers_json,
                    low_confidence_json={},
                    anomalies_json=grading_result.get("anomalies", []),
                    raw_image_path=raw_image_path,
                    annotated_image_path=saved_path,
                    renamed_filename=renamed_filename,
                )
                await session.commit()
                submission_id = submission.id
                duplicate_sub = await find_duplicate_submission(
                    session,
                    exam_id=detected_exam_id,
                    student_name=student_name,
                    exclude_submission_id=submission_id,
                )
                duplicate_of_id = int(duplicate_sub.id) if duplicate_sub is not None else None

        score = float(grading_result["score"])
        total = float(grading_result["total"])
        pct = float(grading_result["percentage"])
        wrong_q = grading_result.get("wrong_questions", [])
        anomalies = grading_result.get("anomalies", [])
        flagged_count = len(
            {str(q) for q in wrong_q}
            | {
                str(a.get("question"))
                for a in anomalies
                if isinstance(a, dict) and a.get("question") is not None
            }
        )

        # 10. Optionally send annotated image as Document (single photo & albums)
        if send_document_to is not None:
            rasch_explanation = await _get_submission_rasch_explanation(exam, int(submission_id))
            caption = build_result_caption(
                student_name,
                score,
                total,
                pct,
                wrong_questions=wrong_q,
                anomalies=anomalies,
                per_question=grading_result.get("per_question"),
                variant=detected_variant,
                variant_undetected=variant_undetected,
                variant_warning=variant_warning,
                variant_source=variant_source,
                rasch_explanation=rasch_explanation,
            )
            if duplicate_of_id is not None:
                caption = safe_caption(
                    f"{caption}\n⚠️ <b>Diqqat:</b> {html.escape(student_name)} "
                    "ushbu imtihonda allaqachon tekshirilgan!"
                )
            await _send_submission_document_and_cleanup(
                send_document_to,
                submission_id=int(submission_id),
                annotated_path=saved_path,
                raw_path=raw_image_path,
                filename=renamed_filename,
                caption=caption,
                reply_markup=submission_actions_keyboard(
                    submission_id,
                    flagged_count,
                    variant=detected_variant,
                    available_variants=exam.available_variants,
                    duplicate_of_id=duplicate_of_id,
                ),
            )
            # Files cleaned up by _send_submission_document_and_cleanup
            temp_files.clear()
        else:
            # Batch PDF mode: drop duplicate raw copy immediately so uploads/raw stays empty
            safe_remove_file(raw_image_path)
            temp_files.clear()
    except Exception:
        for f in temp_files:
            safe_remove_file(f)
        if output_dir and os.path.isdir(output_dir):
            try:
                os.rmdir(output_dir)
            except OSError:
                pass
        raise
    finally:
        warped = None
        name_png = None
        open_grid_png = None
        warped_bytes = None
        header_crop = None
        ext_header_crop = None
        ambiguous_crops = None

    return {
        "submission_id": submission_id,
        "exam_id": detected_exam_id,
        "student_name": student_name,
        "variant": detected_variant,
        "variant_undetected": variant_undetected,
        "variant_source": variant_source,
        "variant_warning": variant_warning,
        "duplicate_of_id": duplicate_of_id,
        "score": score,
        "total": total,
        "percentage": pct,
        "wrong": list(wrong_q),
        "anomalies": list(anomalies),
        "flagged": flagged_count,
    }


async def _process_single_photo_impl(
    message: Message, bot: Any, state: FSMContext | None, exam_id_override: int | None = None
) -> dict[str, Any] | None:
    """Download a photo, run the OMR pipeline, save + send the result."""
    exam_id = await _resolve_active_exam_id(message, state, exam_id_override)
    if exam_id is None:
        await message.answer(
            "⚠️ Imtihon tanlanmagan. Iltimos, avval imtihon yarating yoki "
            "'📂 Mening imtihonlarim' dan imtihonni tanlang."
        )
        return None

    teacher_id = await _actor_teacher_id(message)
    if state is not None:
        await state.update_data(active_exam_id=int(exam_id), scan_exam_id=int(exam_id))

    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
    if not exam:
        await message.answer("❌ Imtihon topilmadi.")
        return None

    # Download the photo with retry/backoff
    photo = message.photo[-1]  # largest size
    try:
        image_bytes = await _download_telegram_file(bot, photo.file_id)
    except (TimeoutError, asyncio.TimeoutError, aiohttp.ClientError):
        await message.answer(_NETWORK_DOWNLOAD_ERROR_MSG)
        return None

    # Decode to OpenCV image (blurry/dark/corrupt bytes -> friendly hint)
    image_bgr: np.ndarray | None = None
    try:
        image_bgr = await asyncio.to_thread(_decode_image_bytes_sync, image_bytes)
        if image_bgr is None:
            await _safe_answer(message, _SHEET_PHOTO_HINT_MSG)
            return None

        return await _grade_image_bgr(
            image_bgr,
            exam,
            send_document_to=message,
            notify_errors_to=message,
            fallback_bytes=image_bytes,
        )
    finally:
        image_bgr = None
        image_bytes = None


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
    if data.get("edit_exam_id"):
        edit_variant = normalize_variant(data.get("edit_variant", "1"))
        await state.set_state(ExamCreation.waiting_for_new_answer_key)
        variant_prefix = f" (Variant {edit_variant})"
    else:
        await state.set_state(ExamCreation.waiting_answer_key_text)
        variant_prefix = ""
    if preview:
        await message.answer(
            f"📋 Kalit varaqdan{variant_prefix} quyidagilar aniqlandi:\n"
            f"<code>{html.escape(preview)}</code>\n\n"
            "Tasdiqlash uchun shu matnni (yoki ochiq javoblar bilan to'ldirilgan kalitni) yuboring:"
        )
    else:
        await message.answer(
            f"📋 Kalit varaq{variant_prefix} qabul qilindi. "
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
        user_id = message.from_user.id if message.from_user else 0
        key = _media_group_key(user_id, media_group_id)
        # Buffer album photos and preserve the active exam_id
        if key not in _MEDIA_GROUP_BUFFER:
            _MEDIA_GROUP_BUFFER[key] = []
            data = await state.get_data()
            _MEDIA_GROUP_EXAM_IDS[key] = (
                data.get("active_exam_id") or data.get("scan_exam_id")
            )
            loop = asyncio.get_running_loop()
            _MEDIA_GROUP_TIMERS[key] = loop.call_later(
                _MEDIA_GROUP_FLUSH_DELAY,
                lambda mgid=media_group_id, uid=user_id: asyncio.create_task(
                    _flush_media_group(uid, mgid, bot)
                ),
            )
        if len(_MEDIA_GROUP_BUFFER[key]) < _MAX_ALBUM_SIZE:
            _MEDIA_GROUP_BUFFER[key].append(message)
        else:
            logger.warning("Album %s exceeded max size %d; dropping extra photo", key, _MAX_ALBUM_SIZE)
    else:
        # _process_single_photo already converts pipeline failures into a
        # friendly message; this guard keeps polling alive on anything else.
        try:
            await _process_single_photo(message, bot, state)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Single photo handling failed safely: %s", exc)
            await _safe_answer(message, _GENERIC_SCAN_ERROR_MSG)


def _is_pdf_document(document: Any) -> bool:
    if document is None:
        return False
    mime = (getattr(document, "mime_type", None) or "").lower()
    fname = (getattr(document, "file_name", None) or "").lower()
    return mime == "application/pdf" or fname.endswith(".pdf")


async def _process_pdf_document(
    message: Message, bot: Any, state: FSMContext | None
) -> None:
    """Stream-render and grade a multi-page PDF lazily with flat RAM usage."""
    import pypdfium2 as pdfium

    exam_id = await _resolve_active_exam_id(message, state)
    if exam_id is None:
        await message.answer(
            "⚠️ Imtihon tanlanmagan. Iltimos, avval imtihon yarating yoki "
            "'📂 Mening imtihonlarim' dan imtihonni tanlang."
        )
        return

    teacher_id = await _actor_teacher_id(message)
    if state is not None:
        await state.update_data(active_exam_id=int(exam_id), scan_exam_id=int(exam_id))

    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
    if not exam:
        await message.answer("❌ Imtihon topilmadi.")
        return

    document = message.document
    try:
        pdf_bytes = await _download_telegram_file(bot, document.file_id)
    except (TimeoutError, asyncio.TimeoutError, aiohttp.ClientError):
        await message.answer(_NETWORK_DOWNLOAD_ERROR_MSG)
        return

    try:
        doc = await asyncio.to_thread(pdfium.PdfDocument, pdf_bytes)
    except Exception as exc:  # noqa: BLE001 - corrupt/non-PDF bytes
        logger.warning("Could not open uploaded PDF: %s", exc)
        await message.answer(
            "⚠️ PDF faylni ochib bo'lmadi. Fayl buzilmagan va haqiqiy PDF ekanligini tekshiring."
        )
        return

    total_pages = len(doc)
    if total_pages <= 0:
        await asyncio.to_thread(doc.close)
        pdf_bytes = None
        await message.answer("⚠️ PDF faylda sahifalar topilmadi.")
        return
    max_pages = int(getattr(settings, "PDF_MAX_PAGES", 100))
    if total_pages > max_pages:
        await asyncio.to_thread(doc.close)
        pdf_bytes = None
        await message.answer(
            f"⚠️ PDF sahifalar soni ({total_pages}) maksimal limitdan ({max_pages}) oshib ketdi. "
            "Iltimos, faylni kichikroq qismlarga bo'lib yuboring."
        )
        return

    status_chat: int | None = None
    status_id: int | None = None
    try:
        status = await message.answer(
            f"⏳ PDF tekshirilmoqda: 0/{total_pages} sahifa... (✅ 0 | ⚠️ 0)"
        )
        status_chat = status.chat.id
        status_id = status.message_id
    except Exception:  # noqa: BLE001
        pass

    async def _edit_status(
        text: str, reply_markup: InlineKeyboardMarkup | None = None
    ) -> bool:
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

    throttle_step = 3 if total_pages > 10 else 2
    results: list[dict[str, Any]] = []
    failed_pages: list[tuple[int, str]] = []
    ok_count = 0
    warn_count = 0

    try:
        for idx in range(total_pages):
            page_num = idx + 1
            img_bgr: np.ndarray | None = None
            try:
                img_bgr = await asyncio.to_thread(
                    render_pdf_page_bgr, doc, idx, dpi=DEFAULT_PDF_DPI
                )
                if await asyncio.to_thread(is_blank_page, img_bgr):
                    failed_pages.append((page_num, "Bo'sh sahifa"))
                    warn_count += 1
                else:
                    res = await _grade_image_bgr(
                        img_bgr,
                        exam,
                        send_document_to=None,
                        notify_errors_to=None,
                    )
                    if res:
                        results.append(res)
                        if res.get("flagged") or res.get("variant_undetected"):
                            warn_count += 1
                        else:
                            ok_count += 1
                    else:
                        failed_pages.append((page_num, "Varaq o'qilmadi"))
                        warn_count += 1
            except Exception as exc:  # noqa: BLE001 - isolate each page cleanly
                logger.warning(
                    "PDF page %d/%d grading failed safely: %s",
                    page_num,
                    total_pages,
                    exc,
                )
                failed_pages.append((page_num, str(exc)))
                warn_count += 1
            finally:
                # Immediately drop per-page pixel array so RAM stays flat.
                img_bgr = None

            if page_num % throttle_step == 0 or page_num == total_pages:
                await _edit_status(
                    f"⏳ PDF tekshirilmoqda: {page_num}/{total_pages} sahifa... "
                    f"(✅ {ok_count} | ⚠️ {warn_count})"
                )
            if (
                settings.OCR_MODE == "real"
                and _BATCH_PACING_DELAY > 0
                and page_num < total_pages
            ):
                await asyncio.sleep(_BATCH_PACING_DELAY)
    finally:
        try:
            await asyncio.to_thread(doc.close)
        except Exception:  # noqa: BLE001
            pass
        pdf_bytes = None

    final_exam_id = (
        int(results[0]["exam_id"]) if results and results[0].get("exam_id") else int(exam_id)
    )
    is_rasch_exam, rasch_summary = (
        await _compute_exam_rasch_for_summary(final_exam_id)
        if results
        else (False, None)
    )
    summary_text, flagged = build_batch_summary(
        results,
        title="PDF tekshiruv yakunlandi",
        failed_pages=failed_pages,
        is_rasch=is_rasch_exam,
        rasch_data=rasch_summary,
    )
    summary_markup = (
        batch_summary_keyboard(final_exam_id, flagged) if results else None
    )

    prepared_excel = (
        await _prepare_auto_excel(final_exam_id) if results else None
    )

    if not await _edit_status(summary_text, summary_markup):
        try:
            await message.answer(summary_text, reply_markup=summary_markup)
        except Exception:  # noqa: BLE001
            logger.warning("Could not send PDF summary for exam %s", final_exam_id)

    if prepared_excel is not None:
        await _send_prepared_excel(message, prepared_excel)


@router.message(F.document)
async def handle_document(message: Message, state: FSMContext, bot: Any = None) -> None:
    # Teacher sending either a master answer-key sheet OR a multi-page PDF batch
    bot = bot or getattr(message, "bot", None)
    if bot is None:
        return
    try:
        current_state = await state.get_state()
    except Exception as exc:  # noqa: BLE001
        logger.exception("FSM state read failed in handle_document: %s", exc)
        current_state = None

    document = message.document
    if current_state == ExamCreation.waiting_answer_key_scan.state:
        try:
            await _process_master_key_bytes(
                message, state, bot=bot, file_id=document.file_id
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Master-key document processing failed safely: %s", exc)
            await _safe_answer(message, _GENERIC_SCAN_ERROR_MSG)
        return

    if _is_pdf_document(document):
        try:
            await _process_pdf_document(message, bot, state)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Multi-page PDF processing failed safely: %s", exc)
            await _safe_answer(message, _GENERIC_SCAN_ERROR_MSG)
        return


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

    sub_variant = normalize_variant(getattr(submission, "variant", "1"))
    ans_dict = submission.answers_json if isinstance(submission.answers_json, dict) else {}
    is_external = bool(ans_dict.get("is_external"))
    variant_undetected = bool(ans_dict.get("variant_undetected"))
    output_dir = os.path.dirname(submission.annotated_image_path) or "uploads/annotated"
    saved_path, renamed_filename = await asyncio.to_thread(
        annotate_and_save,
        _load_annotation_base(submission.raw_image_path or submission.annotated_image_path),
        {} if is_external else (exam.template_map_json or {}),
        {
            "score": float(submission.score),
            "total": float(submission.total),
            "percentage": float(submission.percentage),
            "answers": {},
            "anomalies": submission.anomalies_json or [],
            "variant": sub_variant,
        },
        new_name,
        output_dir,
        is_external=is_external,
    )

    async with async_session_factory() as session:
        db_sub = await get_submission(session, submission_id=submission_id)
        if db_sub:
            db_sub.renamed_filename = renamed_filename
            db_sub.annotated_image_path = saved_path
            await session.commit()

    rasch_explanation = await _get_submission_rasch_explanation(exam, submission_id)
    await _send_submission_document_and_cleanup(
        message,
        submission_id=submission_id,
        annotated_path=saved_path,
        raw_path=submission.raw_image_path,
        filename=renamed_filename,
        caption=build_result_caption(
            new_name,
            float(submission.score),
            float(submission.total),
            float(submission.percentage),
            wrong_questions=(submission.answers_json or {}).get("wrong"),
            anomalies=submission.anomalies_json or [],
            variant=sub_variant,
            variant_undetected=variant_undetected,
            rasch_explanation=rasch_explanation,
        ),
        reply_markup=submission_actions_keyboard(
            submission_id,
            _flagged_count(submission),
            variant=sub_variant,
            available_variants=exam.available_variants,
        ),
        existing_file_id=getattr(submission, "telegram_file_id", None),
    )


@router.callback_query(F.data.startswith("sub:rename:"))
async def cb_sub_rename(callback: CallbackQuery, state: FSMContext) -> None:
    submission_id = int(callback.data.split(":")[2])
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        submission = await get_submission_for_teacher(
            session, submission_id=submission_id, teacher_id=teacher_id
        )
        if not submission:
            await callback.answer("❌ Ish topilmadi.")
            return
        exam = await get_exam(session, exam_id=submission.exam_id, teacher_id=teacher_id)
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
    is_unknown_name = "noma" in (ref_name or "").lower() and "lum" in (ref_name or "").lower()
    if suggestions:
        prompt_txt = (
            "⚠️ Ism aniq o'qilmadi. Ro'yxatdan tanlang yoki "
            "<b>✍️ Qo'lda yozish</b> orqali kiriting:"
            if is_unknown_name
            else "Eng yaqin ismlardan birini tanlang yoki "
            "<b>✍️ Qo'lda yozish</b> orqali kiriting:"
        )
        await callback.message.answer(
            prompt_txt,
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
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        sub = await get_submission_for_teacher(
            session, submission_id=submission_id, teacher_id=teacher_id
        )
    if not sub:
        await callback.answer("❌ Ish topilmadi.")
        return
    data = await state.get_data()
    suggestions = data.get("rename_suggestions") or []
    if idx < 0 or idx >= len(suggestions):
        await callback.answer("Taklif eskirgan, iltimos ismni yozing.")
        return
    chosen_name = suggestions[idx]
    await _apply_submission_rename(callback.message, submission_id, chosen_name)
    await _finish_submission_edit(state, fallback_exam_id=sub.exam_id)
    await callback.answer("✅ Ism tanlandi")


@router.message(ScanSubmission.waiting_for_new_name)
async def process_new_name(message: Message, state: FSMContext) -> None:
    data = await state.get_data()
    submission_id = data.get("edit_submission_id")
    new_name = (message.text or "").strip()
    if not new_name or not submission_id:
        await message.answer("Iltimos, ism-familiyani kiriting:")
        return
    teacher_id = await _actor_teacher_id(message)
    async with async_session_factory() as session:
        sub = await get_submission_for_teacher(
            session, submission_id=int(submission_id), teacher_id=teacher_id
        )
    if not sub:
        await message.answer("❌ Ish topilmadi.")
        await _finish_submission_edit(state)
        return
    await _apply_submission_rename(message, int(submission_id), new_name)
    await _finish_submission_edit(state, fallback_exam_id=sub.exam_id)


@router.callback_query(F.data.startswith("sub:cancel_edit:"))
async def cb_sub_cancel_edit(callback: CallbackQuery, state: FSMContext) -> None:
    await _finish_submission_edit(state)
    await callback.message.edit_text("Bekor qilindi.")
    await callback.answer()


@router.callback_query(F.data.startswith("sub:score:"))
async def cb_sub_score(callback: CallbackQuery, state: FSMContext) -> None:
    submission_id = int(callback.data.split(":")[2])
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        submission = await get_submission_for_teacher(
            session, submission_id=submission_id, teacher_id=teacher_id
        )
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
    teacher_id = await _actor_teacher_id(callback)

    async with async_session_factory() as session:
        owned = await get_submission_for_teacher(
            session, submission_id=submission_id, teacher_id=teacher_id
        )
        if not owned:
            await callback.answer("❌ Ish topilmadi.")
            return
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
        await _send_submission_document_and_cleanup(
            callback.message,
            submission_id=submission_id,
            annotated_path=submission.annotated_image_path,
            raw_path=submission.raw_image_path,
            filename=submission.renamed_filename,
            caption=(
                f"✅ {html.escape(str(question))}-savol to'g'ri deb belgilandi (+1)\n"
                f"👤 Ism: {html.escape(submission.student_name)}\n"
                f"🎯 Ball: {score:g}/{total:g} ({pct}%)"
            ),
            reply_markup=submission_actions_keyboard(submission_id),
            existing_file_id=getattr(submission, "telegram_file_id", None),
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
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        submission = await get_submission_for_teacher(
            session, submission_id=submission_id, teacher_id=teacher_id
        )
    if not submission:
        await callback.answer("❌ Ish topilmadi.")
    return submission


async def _edit_or_send(
    callback: CallbackQuery, text: str, markup: InlineKeyboardMarkup | None = None
) -> None:
    message = callback.message
    if message is None:
        return
    safe_text = safe_message_text(text)
    try:
        await message.edit_text(safe_text, reply_markup=markup)
    except Exception:  # noqa: BLE001
        try:
            await message.answer(safe_text, reply_markup=markup)
        except Exception:  # noqa: BLE001
            pass


async def _refresh_submission_card(
    message: Message | None,
    submission: Any,
    prefix: str = "",
    *,
    available_variants: list[str] | None = None,
) -> None:
    """Send a refreshed annotated card with the compact caption + actions."""
    if message is None:
        return
    sub_variant = normalize_variant(getattr(submission, "variant", "1"))
    ans_dict = submission.answers_json if isinstance(submission.answers_json, dict) else {}
    variant_undetected = bool(ans_dict.get("variant_undetected"))
    variant_warning = ans_dict.get("variant_warning")
    variant_source = ans_dict.get("variant_source")
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=submission.exam_id)
    if available_variants is None:
        available_variants = exam.available_variants if exam else ["1"]
    rasch_explanation = await _get_submission_rasch_explanation(exam, int(submission.id))
    caption = build_result_caption(
        submission.student_name,
        float(submission.score),
        float(submission.total),
        float(submission.percentage),
        wrong_questions=(submission.answers_json or {}).get("wrong"),
        anomalies=submission.anomalies_json or [],
        variant=sub_variant,
        variant_undetected=variant_undetected,
        variant_warning=variant_warning,
        variant_source=variant_source,
        rasch_explanation=rasch_explanation,
    )
    if prefix:
        caption = safe_caption(f"{prefix}\n{caption}")
    markup = submission_actions_keyboard(
        int(submission.id),
        _flagged_count(submission),
        variant=sub_variant,
        available_variants=available_variants,
    )
    await _send_submission_document_and_cleanup(
        message,
        submission_id=int(submission.id),
        annotated_path=submission.annotated_image_path,
        raw_path=submission.raw_image_path,
        filename=submission.renamed_filename,
        caption=caption,
        reply_markup=markup,
        existing_file_id=getattr(submission, "telegram_file_id", None),
    )


@router.callback_query(F.data.startswith("sub:variant:"))
async def cb_sub_switch_variant(callback: CallbackQuery, state: FSMContext) -> None:
    """1-tap variant toggle (V1 <-> V2): switch variant, regrade, update DB & refresh card."""
    submission_id = int(callback.data.split(":")[2])
    teacher_id = await _actor_teacher_id(callback)

    async with async_session_factory() as session:
        owned = await get_submission_for_teacher(
            session, submission_id=submission_id, teacher_id=teacher_id
        )
        if not owned:
            await callback.answer("❌ Ish topilmadi.")
            return
        updated = await switch_submission_variant(
            session, submission_id=submission_id
        )
        if not updated:
            await callback.answer("❌ Ish topilmadi.")
            return
        exam = await get_exam(session, exam_id=updated.exam_id, teacher_id=teacher_id)
        available_variants = exam.available_variants if exam else ["1", "2"]
        await session.commit()

    await state.set_state(None)
    await state.update_data(
        active_exam_id=updated.exam_id, scan_exam_id=updated.exam_id
    )
    await _refresh_submission_card(
        callback.message,
        updated,
        prefix=f"🔄 Variant {updated.variant} bo'yicha qayta hisoblandi",
        available_variants=available_variants,
    )
    await callback.answer(f"🔄 Variant {updated.variant}")


@router.callback_query(F.data.startswith("sub:fixmenu:"))
async def cb_sub_fix_menu(callback: CallbackQuery, state: FSMContext) -> None:
    """Show the compact paginated question grid for quick fixes."""
    parts = callback.data.split(":")
    submission_id = int(parts[2])
    page = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0
    teacher_id = await _actor_teacher_id(callback)

    async with async_session_factory() as session:
        submission = await get_submission_for_teacher(
            session, submission_id=submission_id, teacher_id=teacher_id
        )
        exam = (
            await get_exam(session, exam_id=submission.exam_id, teacher_id=teacher_id)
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

    items = _build_fix_items(
        submission,
        get_exam_answer_key(exam, getattr(submission, "variant", "1")),
    )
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
    teacher_id = await _actor_teacher_id(callback)

    async with async_session_factory() as session:
        submission = await get_submission_for_teacher(
            session, submission_id=submission_id, teacher_id=teacher_id
        )
        exam = (
            await get_exam(session, exam_id=submission.exam_id, teacher_id=teacher_id)
            if submission
            else None
        )
    if not submission:
        await callback.answer("❌ Ish topilmadi.")
        return

    closed_key, open_key = _split_answer_key(
        get_exam_answer_key(exam, getattr(submission, "variant", "1"))
    )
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
    teacher_id = await _actor_teacher_id(callback)

    async with async_session_factory() as session:
        submission = await get_submission_for_teacher(
            session, submission_id=submission_id, teacher_id=teacher_id
        )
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
        (await _exam_answer_key(updated.exam_id, getattr(updated, "variant", "1"))) or {}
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


async def _exam_answer_key(exam_id: int, variant: str = "1") -> dict | None:
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id)
    return get_exam_answer_key(exam, variant) if exam else None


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

    teacher_id = await _actor_teacher_id(message)
    async with async_session_factory() as session:
        owned = await get_submission_for_teacher(
            session, submission_id=int(submission_id), teacher_id=teacher_id
        )
        if not owned:
            await message.answer("❌ Ish topilmadi.")
            await _finish_submission_edit(state)
            return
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
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        submission = await get_submission_for_teacher(
            session, submission_id=submission_id, teacher_id=teacher_id
        )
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
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        submission = await get_submission_for_teacher(
            session, submission_id=submission_id, teacher_id=teacher_id
        )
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


@router.callback_query(F.data.startswith("sub:dup_replace:"))
async def cb_sub_dup_replace(callback: CallbackQuery, state: FSMContext) -> None:
    """Delete the older duplicate submission and keep the newly graded sheet."""
    parts = callback.data.split(":")
    old_id = int(parts[2])
    new_id = int(parts[3])
    teacher_id = await _actor_teacher_id(callback)

    async with async_session_factory() as session:
        old_sub = await get_submission_for_teacher(
            session, submission_id=old_id, teacher_id=teacher_id
        )
        new_sub = await get_submission_for_teacher(
            session, submission_id=new_id, teacher_id=teacher_id
        )
        if old_sub is not None:
            old_path = old_sub.annotated_image_path
            new_path = new_sub.annotated_image_path if new_sub else ""
            if old_path and old_path != new_path and os.path.exists(old_path):
                try:
                    os.remove(old_path)
                except OSError:
                    pass
            await delete_submission(session, submission_id=old_id)
            await session.commit()

    if new_sub is not None:
        await state.update_data(
            active_exam_id=new_sub.exam_id, scan_exam_id=new_sub.exam_id
        )
        await _refresh_submission_card(
            callback.message,
            new_sub,
            prefix="🔄 Eski dublikat o'chirildi, yangi natija saqlandi",
        )
    else:
        await _edit_or_send(callback, "🔄 Eski dublikat o'chirildi.")
    await callback.answer("✅ Yangisi saqlandi")


@router.callback_query(F.data.startswith("sub:dup_drop_new:"))
async def cb_sub_dup_drop_new(callback: CallbackQuery) -> None:
    """Delete the newly scanned duplicate sheet and keep the older submission."""
    new_id = int(callback.data.split(":")[2])
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        new_sub = await get_submission_for_teacher(
            session, submission_id=new_id, teacher_id=teacher_id
        )
        if not new_sub:
            await callback.answer("❌ Ish topilmadi.")
            return
        path = new_sub.annotated_image_path
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass
        await delete_submission(session, submission_id=new_id)
        await session.commit()
    await _edit_or_send(
        callback, "🗑 Yangi dublikat varaq o'chirildi, oldingi natija saqlab qolindi."
    )
    await callback.answer("🗑 Dublikat o'chirildi")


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
        exam = await get_exam(session, exam_id=exam_id)
    if not queue:
        await message.answer("✅ Tekshirish kerak bo'lgan ish yo'q.")
        return

    index = max(0, min(index, len(queue) - 1))
    submission = queue[index]
    sub_variant = normalize_variant(getattr(submission, "variant", "1"))
    ans_dict = submission.answers_json if isinstance(submission.answers_json, dict) else {}
    variant_undetected = bool(ans_dict.get("variant_undetected"))
    variant_warning = ans_dict.get("variant_warning")
    variant_source = ans_dict.get("variant_source")
    available_variants = exam.available_variants if exam else ["1"]
    rasch_explanation = await _get_submission_rasch_explanation(exam, int(submission.id))
    caption = safe_caption(
        f"⚠️ <b>Tekshirish kerak</b> ({index + 1}/{len(queue)})\n"
        + build_result_caption(
            submission.student_name,
            float(submission.score),
            float(submission.total),
            float(submission.percentage),
            wrong_questions=(submission.answers_json or {}).get("wrong"),
            anomalies=submission.anomalies_json or [],
            variant=sub_variant,
            variant_undetected=variant_undetected,
            variant_warning=variant_warning,
            variant_source=variant_source,
            rasch_explanation=rasch_explanation,
        )
    )
    markup = review_nav_keyboard(
        exam_id,
        index,
        len(queue),
        int(submission.id),
        variant=sub_variant,
        available_variants=available_variants,
    )
    await _send_submission_document_and_cleanup(
        message,
        submission_id=int(submission.id),
        annotated_path=submission.annotated_image_path,
        raw_path=submission.raw_image_path,
        filename=submission.renamed_filename,
        caption=caption,
        reply_markup=markup,
        existing_file_id=getattr(submission, "telegram_file_id", None),
    )


@router.callback_query(F.data.startswith("review:start:"))
async def cb_review_start(callback: CallbackQuery, state: FSMContext) -> None:
    exam_id = int(callback.data.split(":")[2])
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
    if not exam:
        await callback.answer("❌ Imtihon topilmadi.")
        return
    await state.set_state(None)
    await state.update_data(
        active_exam_id=exam_id,
        scan_exam_id=exam_id,
        in_review_queue=True,
        review_exam_id=exam_id,
        review_index=0,
    )
    await _send_review_card(callback.message, exam_id, 0)
    await callback.answer()


@router.callback_query(F.data.startswith("review:go:"))
async def cb_review_go(callback: CallbackQuery, state: FSMContext) -> None:
    parts = callback.data.split(":")
    exam_id = int(parts[2])
    index = int(parts[3]) if len(parts) > 3 and parts[3].lstrip("-").isdigit() else 0
    teacher_id = await _actor_teacher_id(callback)
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
    if not exam:
        await callback.answer("❌ Imtihon topilmadi.")
        return
    await state.set_state(None)
    await state.update_data(
        active_exam_id=exam_id,
        scan_exam_id=exam_id,
        in_review_queue=True,
        review_exam_id=exam_id,
        review_index=index,
    )
    await _send_review_card(callback.message, exam_id, index)
    await callback.answer()


@router.callback_query(F.data.startswith("review:ok:"))
async def cb_review_approve(callback: CallbackQuery, state: FSMContext) -> None:
    """1-tap approve current flagged sheet and automatically advance to the next one."""
    parts = callback.data.split(":")
    exam_id = int(parts[2])
    submission_id = int(parts[3])
    index = int(parts[4]) if len(parts) > 4 and parts[4].isdigit() else 0
    teacher_id = await _actor_teacher_id(callback)

    async with async_session_factory() as session:
        owned = await get_submission_for_teacher(
            session, submission_id=submission_id, teacher_id=teacher_id
        )
        if not owned:
            await callback.answer("❌ Ish topilmadi.")
            return
        approved = await approve_submission(session, submission_id=submission_id)
        await session.commit()
        remaining = await get_review_queue(session, exam_id=exam_id)

    await state.set_state(None)
    if not remaining:
        await state.update_data(
            active_exam_id=exam_id,
            scan_exam_id=exam_id,
            in_review_queue=False,
        )
        if callback.message is not None:
            await callback.message.answer(
                "✅ Barcha shubhali varaqlar tekshirildi va tasdiqlandi!",
                reply_markup=back_to_exam_keyboard(exam_id),
            )
        await callback.answer("✅ Tasdiqlandi")
        return

    next_index = min(index, len(remaining) - 1)
    await state.update_data(
        active_exam_id=exam_id,
        scan_exam_id=exam_id,
        in_review_queue=True,
        review_exam_id=exam_id,
        review_index=next_index,
    )
    await _send_review_card(callback.message, exam_id, next_index)
    await callback.answer(
        f"✅ Tasdiqlandi ({len(remaining)} ta qoldi)"
        if approved
        else "Keyingi varaq"
    )


@router.callback_query(F.data.startswith("review:done:"))
async def cb_review_done(callback: CallbackQuery, state: FSMContext) -> None:
    exam_id = int(callback.data.split(":")[2])
    await state.set_state(None)
    await state.update_data(
        active_exam_id=exam_id,
        scan_exam_id=exam_id,
        in_review_queue=False,
    )
    await _edit_or_send(
        callback,
        "✅ Tekshiruv yakunlandi.",
        back_to_exam_keyboard(exam_id),
    )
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

    teacher_id = await _actor_teacher_id(message)
    async with async_session_factory() as session:
        owned = await get_submission_for_teacher(
            session, submission_id=int(submission_id), teacher_id=teacher_id
        )
        if not owned:
            await message.answer("❌ Ish topilmadi.")
            await _finish_submission_edit(state)
            return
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

    sub_variant = normalize_variant(getattr(submission, "variant", "1"))
    ans_dict = submission.answers_json if isinstance(submission.answers_json, dict) else {}
    is_external = bool(ans_dict.get("is_external"))
    output_dir = os.path.dirname(submission.annotated_image_path) or "uploads/annotated"
    os.makedirs(output_dir, exist_ok=True)
    template_map = {} if is_external else ((await _get_template_map(submission.exam_id)) or {})
    saved_path, renamed_filename = await asyncio.to_thread(
        annotate_and_save,
        _load_annotation_base(submission.raw_image_path or submission.annotated_image_path),
        template_map,
        {
            "score": float(submission.score),
            "total": total,
            "percentage": pct,
            "answers": {},
            "anomalies": submission.anomalies_json or [],
            "variant": sub_variant,
        },
        submission.student_name,
        output_dir,
        is_external=is_external,
    )

    async with async_session_factory() as session:
        db_sub = await get_submission(session, submission_id=int(submission_id))
        if db_sub:
            db_sub.renamed_filename = renamed_filename
            db_sub.annotated_image_path = saved_path
            await session.commit()

    await _send_submission_document_and_cleanup(
        message,
        submission_id=int(submission_id),
        annotated_path=saved_path,
        raw_path=submission.raw_image_path,
        filename=renamed_filename,
        caption=(
            f"✅ Ball yangilandi: {new_score:g}/"
            f"{int(total) if total.is_integer() else total} ({pct}%)"
        ),
        reply_markup=submission_actions_keyboard(int(submission_id)),
        existing_file_id=getattr(submission, "telegram_file_id", None),
    )
    await _finish_submission_edit(state, fallback_exam_id=submission.exam_id)


async def _get_template_map(exam_id: int) -> dict[str, Any] | None:
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id)
    return exam.template_map_json if exam else None
