"""Phase 5 — FastAPI backend for the Titul Varaq Telegram Mini App scanner.

Endpoints:
  GET  /scanner              — serve the Mini App HTML
  GET  /health               — {"status": "ok"}
  POST /api/scan             — multipart form scan (file, exam_id, telegram_init_data)
  PATCH /api/submissions/{id} — update student_name / score, re-render annotated file
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import html
import json
import logging
import os
import urllib.parse
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from app.config import settings
from app.db.models import normalize_variant, parse_variant_label
from app.db.session import async_session_factory, close_db, init_db
from app.db.repository import (
    create_submission,
    get_exam,
    get_exam_answer_key,
    get_group,
    get_submission,
    get_teacher,
    update_submission_name_or_score,
)
from app.services.omr_engine import (
    warp_sheet,
    warp_document_fallback,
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
from app.services.roster_matcher import match_student_name
from app.services.cleanup_service import cleanup_old_files


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    await asyncio.to_thread(
        cleanup_old_files, ("uploads", "exports"), settings.CLEANUP_MAX_AGE_DAYS
    )
    try:
        yield
    finally:
        await close_db()


app = FastAPI(title="Titul Varaq Scanner API", lifespan=lifespan)

WEBAPP_DIR = Path(__file__).resolve().parent.parent / "webapp"
INDEX_HTML = WEBAPP_DIR / "index.html"


# ---------------------------------------------------------------------------
# Telegram WebApp initData validation
# ---------------------------------------------------------------------------

def _validate_init_data(init_data: str, bot_token: str) -> dict[str, Any]:
    """Validate Telegram WebApp initData HMAC-SHA256 signature.

    Returns the parsed data dict on success. Raises ValueError on failure.
    """
    if not init_data:
        raise ValueError("telegram_init_data is required")

    parsed: dict[str, str] = {}
    for chunk in init_data.split("&"):
        if "=" in chunk:
            k, v = chunk.split("=", 1)
            parsed[k] = urllib.parse.unquote(v)

    received_hash = parsed.pop("hash", "")
    if not received_hash:
        raise ValueError("initData hash missing")

    # Data-check-string: sorted key=value pairs joined by newline
    data_check_string = "\n".join(f"{k}={parsed[k]}" for k in sorted(parsed))

    secret_key = hashlib.sha256(bot_token.encode()).digest()
    computed_hash = hmac.new(secret_key, data_check_string.encode(), hashlib.sha256).hexdigest()

    if not hmac.compare_digest(computed_hash, received_hash):
        raise ValueError("initData hash mismatch")

    # Parse the nested `user` JSON if present
    if "user" in parsed:
        try:
            parsed["user_obj"] = json.loads(parsed["user"])
        except json.JSONDecodeError:
            parsed["user_obj"] = {}
    return parsed


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/scanner")
async def scanner() -> FileResponse:
    """Serve the Telegram Mini App HTML."""
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="Mini App not found")
    return FileResponse(INDEX_HTML, media_type="text/html")


class SubmissionPatch(BaseModel):
    student_name: str | None = None
    score: float | None = None


@app.post("/api/scan")
async def api_scan(
    file: UploadFile = File(...),
    exam_id: str = Form(...),
    telegram_init_data: str = Form(default=""),
) -> JSONResponse:
    """Accept a photographed answer sheet, run the OMR pipeline, save the
    submission, push the annotated document to Telegram, and return JSON."""
    # --- Validate initData (skip in DEV_MODE) ------------------------------
    if not settings.DEV_MODE:
        try:
            _validate_init_data(telegram_init_data, settings.TELEGRAM_BOT_TOKEN)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)
            )

    # --- Read exam ---------------------------------------------------------
    try:
        exam_id_int = int(exam_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="exam_id must be an integer")

    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id_int)
        group = (
            await get_group(session, group_id=exam.group_id)
            if exam and exam.group_id
            else None
        )
        teacher_chat_id: int | None = None
        if exam and exam.teacher_id:
            teacher = await get_teacher(session, teacher_id=exam.teacher_id)
            if teacher:
                teacher_chat_id = teacher.telegram_id
    effective_roster = (exam.roster_json if exam else None) or (
        group.roster_json if group else None
    )

    if not exam:
        raise HTTPException(status_code=404, detail="Exam not found")

    # --- Read image --------------------------------------------------------
    contents = await file.read()
    try:
        nparr = np.frombuffer(contents, np.uint8)
        image_bgr = await asyncio.to_thread(cv2.imdecode, nparr, cv2.IMREAD_COLOR)
    except (cv2.error, ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail="Could not decode image") from exc
    if image_bgr is None or image_bgr.size == 0:
        raise HTTPException(status_code=400, detail="Could not decode image")

    # --- OMR pipeline (ArUco or external non-ArUco fallback) ---------------
    provider = get_ocr_provider()
    detected_variant = "1"
    variant_undetected = False
    answer_key = get_exam_answer_key(exam, "1")
    template_map: dict[str, Any] = {}

    try:
        warped = await asyncio.to_thread(warp_sheet, image_bgr)
        aruco_ok = True
    except SheetDetectionError:
        aruco_ok = False
        try:
            warped = await asyncio.to_thread(warp_document_fallback, image_bgr)
        except (SheetDetectionError, cv2.error) as exc:
            raise HTTPException(
                status_code=422,
                detail="Sheet could not be detected. Please retake a clear, well-lit photo.",
            ) from exc

    try:
        if aruco_ok:
            if not exam.template_map_json:
                raise HTTPException(
                    status_code=400,
                    detail="Exam has no template_map. Generate the PDF first.",
                )
            qr = await asyncio.to_thread(decode_qr, warped)
            parsed_qr_v = parse_variant_label(qr.get("variant") if qr else None)
            if parsed_qr_v and exam.has_variant(parsed_qr_v):
                detected_variant = parsed_qr_v
            elif exam.has_multiple_variants:
                detected_variant = "1"
                variant_undetected = True
            answer_key = get_exam_answer_key(exam, detected_variant)
            template_map = exam.template_map_json
            closed_result = await asyncio.to_thread(
                classify_closed_questions, warped, template_map
            )
            # Route only borderline (uncertain) MCQ rows to Vision OCR.
            uncertain_questions = [
                q
                for q, ans in closed_result.get("answers", {}).items()
                if ans.get("state") == "uncertain"
            ]
            if uncertain_questions and hasattr(provider, "_vision_json_multi"):
                crops = await asyncio.to_thread(
                    crop_uncertain_rows, warped, template_map, uncertain_questions
                )
                if crops:
                    try:
                        uncertain_ocr = await provider._vision_json_multi(
                            images_b64=[c["image_b64"] for c in crops],
                            prompt=(
                                "Each image shows one row of answer bubbles from a math "
                                "exam sheet (options A-D or A-F). Identify the single "
                                "clearly marked bubble. Return ONLY strict JSON: "
                                '{"answers": {"<question>": {"selected": '
                                '"A"|"B"|"C"|"D"|"E"|"F"|null, "confidence": 0.0-1.0}}}. '
                                "Images in order correspond to questions: "
                                f"{[c['question'] for c in crops]}. "
                                "Use null when no bubble is clearly marked."
                            ),
                            fallback={"answers": {}},
                            max_tokens=2048,
                        )
                        for q, ocr_ans in (uncertain_ocr.get("answers", {}) or {}).items():
                            qs = str(q)
                            entry = closed_result.get("answers", {}).get(qs)
                            if entry is None or not isinstance(ocr_ans, dict):
                                continue
                            selected = ocr_ans.get("selected")
                            try:
                                confidence = float(ocr_ans.get("confidence", 0.0) or 0.0)
                            except (TypeError, ValueError):
                                confidence = 0.0
                            if selected and confidence > 0.7:
                                entry["selected"] = str(selected).strip().upper()
                                entry["state"] = "filled"
                                entry["confidence"] = confidence
                                closed_result["anomalies"] = [
                                    a
                                    for a in closed_result.get("anomalies", [])
                                    if str(a.get("question")) != qs
                                ]
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Uncertain MCQ OCR fallback failed: %s", exc)

            name_png, open_grid_png, non_blank_labels, blank_labels = await asyncio.to_thread(
                crop_handwriting_regions, warped, template_map, return_details=True
            )

            supports_batched = (
                hasattr(provider, "extract_open_answers_batched")
                and open_grid_png is not None
            )
            ocr_result = await provider.extract_name_and_open_answers(
                name_png,
                None if supports_batched else open_grid_png,
                [] if supports_batched else non_blank_labels,
            )
            if supports_batched:
                try:
                    batched = await provider.extract_open_answers_batched(
                        open_grid_png, non_blank_labels, max_batch_size=4
                    )
                    ocr_result.setdefault("open_answers", {}).update(
                        batched.get("open_answers", {})
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Batched region OCR failed, falling back to grid OCR: %s", exc
                    )
                    grid_result = await provider.extract_name_and_open_answers(
                        name_png, open_grid_png, non_blank_labels
                    )
                    ocr_result["open_answers"] = grid_result.get("open_answers", {})
            open_answers_map = ocr_result.setdefault("open_answers", {})
            for lbl in blank_labels:
                open_answers_map.setdefault(
                    lbl, {"value": "", "confidence": 0.0, "status": "blank"}
                )
        else:
            ok, buf = await asyncio.to_thread(
                cv2.imencode, ".jpg", warped, [int(cv2.IMWRITE_JPEG_QUALITY), 90]
            )
            warped_bytes = buf.tobytes() if ok else contents
            full_result = await provider.extract_full_sheet(
                warped_bytes, exam.sections_json or [], answer_key
            )
            parsed_ocr_v = parse_variant_label(
                full_result.get("variant") if isinstance(full_result, dict) else None
            )
            if parsed_ocr_v and exam.has_variant(parsed_ocr_v):
                detected_variant = parsed_ocr_v
            elif exam.has_multiple_variants:
                detected_variant = "1"
                variant_undetected = True
            answer_key = get_exam_answer_key(exam, detected_variant)
            closed_result, ocr_result = full_sheet_to_grader_inputs(full_result)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    except (SheetDetectionError, cv2.error) as exc:
        raise HTTPException(
            status_code=422,
            detail="Sheet could not be read. Please retake a clear, well-lit photo.",
        ) from exc

    raw_ocr_name = ocr_result.get("student_name") or "Noma'lum"
    student_name = match_student_name(raw_ocr_name, effective_roster)

    grading_result = grade_submission(closed_result, ocr_result, answer_key)
    score = float(grading_result["score"])
    total = float(grading_result["total"])
    pct = float(grading_result["percentage"])

    # --- Save annotated file ----------------------------------------------
    output_dir = "uploads/annotated"
    os.makedirs(output_dir, exist_ok=True)
    annotate_payload = {
        **grading_result,
        "answer_key": answer_key,
        "variant": detected_variant,
    }
    is_external_sheet = not aruco_ok
    saved_path, renamed_filename = await asyncio.to_thread(
        annotate_and_save,
        warped,
        {} if is_external_sheet else template_map,
        annotate_payload,
        student_name,
        output_dir,
        is_external=is_external_sheet,
    )

    # --- Persist submission ------------------------------------------------
    per_question = grading_result.get("per_question", {})
    closed_key = (answer_key.get("closed") or {}) if isinstance(answer_key, dict) else {}
    open_key = (answer_key.get("open") or {}) if isinstance(answer_key, dict) else {}
    saved_answers: dict[str, Any] = {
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
        saved_answers["is_external"] = True
    if variant_undetected:
        saved_answers["variant_undetected"] = True

    async with async_session_factory() as session:
        submission = await create_submission(
            session,
            exam_id=exam_id_int,
            student_name=student_name,
            raw_ocr_name=raw_ocr_name,
            variant=detected_variant,
            score=score,
            total=total,
            answers_json=saved_answers,
            low_confidence_json={},
            anomalies_json=grading_result.get("anomalies", []),
            raw_image_path="",
            annotated_image_path=saved_path,
            renamed_filename=renamed_filename,
        )
        await session.commit()
        submission_id = submission.id

    # --- Push document to teacher's Telegram chat -------------------------
    if (
        teacher_chat_id
        and not settings.DEV_MODE
        and settings.TELEGRAM_BOT_TOKEN
        and not settings.TELEGRAM_BOT_TOKEN.startswith("123456")
    ):
        try:
            from aiogram import Bot
            from aiogram.client.default import DefaultBotProperties
            from aiogram.enums import ParseMode
            from aiogram.types import FSInputFile

            bot = Bot(
                token=settings.TELEGRAM_BOT_TOKEN,
                default=DefaultBotProperties(parse_mode=ParseMode.HTML),
            )
            await bot.send_document(
                chat_id=teacher_chat_id,
                document=FSInputFile(saved_path, filename=renamed_filename),
                caption=(
                    f"📄 Yangi skan: {html.escape(student_name)}\n"
                    f"🎯 Ball: {score:g}/{total:g} ({pct}%)"
                ),
            )
            await bot.session.close()
        except Exception:  # noqa: BLE001 — Telegram push is best-effort
            pass

    return JSONResponse(
        {
            "submission_id": submission_id,
            "student_name": student_name,
            "variant": detected_variant,
            "variant_undetected": variant_undetected,
            "score": score,
            "total": total,
            "percentage": pct,
            "renamed_filename": renamed_filename,
            "wrong_questions": grading_result.get("wrong_questions", []),
            "anomalies": grading_result.get("anomalies", []),
        }
    )


@app.patch("/api/submissions/{submission_id}")
async def api_patch_submission(
    submission_id: int, patch: SubmissionPatch
) -> JSONResponse:
    """Update student_name and/or score, re-render the annotated banner and
    auto-renamed filename, then return the updated submission JSON."""
    async with async_session_factory() as session:
        submission = await update_submission_name_or_score(
            session,
            submission_id=submission_id,
            student_name=patch.student_name,
            score=patch.score,
        )
        if not submission:
            raise HTTPException(status_code=404, detail="Submission not found")
        exam = await get_exam(session, exam_id=submission.exam_id)
        template_map = exam.template_map_json if exam else {}
        await session.commit()
        await session.refresh(submission)

        student_name = submission.student_name
        sub_variant = normalize_variant(getattr(submission, "variant", "1"))
        annotated_image_path = submission.annotated_image_path
        sub_id = submission.id
        score = float(submission.score)
        total = float(submission.total)
        pct = float(submission.percentage)
        anomalies = submission.anomalies_json or []

    # Re-render annotated image (outside session)
    output_dir = os.path.dirname(annotated_image_path) or "uploads/annotated"
    os.makedirs(output_dir, exist_ok=True)

    base = np.zeros((1754, 1240, 3), dtype=np.uint8)
    if annotated_image_path and os.path.exists(annotated_image_path):
        loaded = read_image(annotated_image_path)
        if loaded is not None:
            base = loaded

    saved_path, renamed_filename = annotate_and_save(
        base,
        template_map or {},
        {
            "score": score,
            "total": total,
            "percentage": pct,
            "answers": {},
            "anomalies": anomalies,
            "variant": sub_variant,
        },
        student_name,
        output_dir,
    )

    # Persist updated paths in a fresh session
    async with async_session_factory() as session:
        submission = await get_submission(session, submission_id=sub_id)
        submission.annotated_image_path = saved_path
        submission.renamed_filename = renamed_filename
        await session.commit()
        await session.refresh(submission)

    return JSONResponse(
        {
            "submission_id": submission.id,
            "student_name": submission.student_name,
            "score": score,
            "total": total,
            "percentage": pct,
            "renamed_filename": renamed_filename,
            "annotated_image_path": saved_path,
        }
    )
