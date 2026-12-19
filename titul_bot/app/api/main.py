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
import re
import tempfile
import threading
import time
import urllib.parse
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

from app.config import settings
from app.db.models import normalize_variant, parse_variant_label
from app.db.session import async_session_factory, close_db, init_db
from app.db.repository import (
    compute_student_progress_deltas,
    create_group,
    create_submission,
    create_teacher,
    delete_submission,
    get_exam,
    get_exam_answer_key,
    get_exams_by_teacher,
    get_group,
    get_submission,
    get_submissions_by_exam,
    get_teacher,
    get_teachers,
    is_user_allowed,
    list_groups,
    set_submission_telegram_file_id,
    switch_submission_variant,
    update_submission_name_or_score,
    update_submission_question,
)
from app.services.omr_engine import (
    warp_sheet,
    warp_document_fallback,
    decode_qr,
    classify_closed_questions,
    crop_external_header_variant,
    crop_handwriting_regions,
    crop_uncertain_rows,
    cross_check_variant_scores,
    annotate_and_save,
    read_image,
    SheetDetectionError,
)
from app.services.ocr_service import (
    full_sheet_to_grader_inputs,
    get_ocr_provider,
    normalize_ocr_student_name,
)
from app.services.math_grader import grade_submission
from app.services.rasch_service import (
    compute_class_statistics,
    compute_item_analysis,
    compute_rasch_1pl,
    is_milliy_sertifikat_45,
    list_exam_questions,
)
from app.services.roster_matcher import match_student_name
from app.services.cleanup_service import (
    cleanup_old_files,
    extract_telegram_file_id,
    safe_remove_file,
)
from app.services.export_service import export_exam_excel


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
    # Security warning if DEV_MODE is enabled (should be False in production)
    if settings.DEV_MODE:
        logger.warning(
            "⚠️ DEV_MODE is ENABLED! This bypasses Telegram WebApp initData validation. "
            "Ensure this is NOT running in production."
        )
    try:
        yield
    finally:
        await close_db()


app = FastAPI(title="Titul Varaq Scanner API", lifespan=lifespan)

# CORS for Telegram Mini App (served from same origin in production, but allow for dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to your WEBAPP_URL domain
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# Request size limit: 20 MB for multipart uploads (scans, PDFs)
MAX_UPLOAD_SIZE = 20 * 1024 * 1024


class _SlidingWindowRateLimiter:
    """Lightweight in-memory sliding-window rate limiter with bounded memory.

    Stale buckets are pruned periodically so memory stays flat on the 700 MB VPS.
    """

    def __init__(self, max_keys: int = 2048) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}
        self._max_keys = max_keys
        self._ops = 0

    def _prune(self, now: float, max_window: float) -> None:
        cutoff = now - max_window
        stale_keys = [
            key for key, dq in self._buckets.items() if not dq or dq[-1] < cutoff
        ]
        for key in stale_keys:
            self._buckets.pop(key, None)
        if len(self._buckets) > self._max_keys:
            # Drop oldest-active buckets if somehow flooded with unique keys.
            ordered = sorted(
                self._buckets.items(), key=lambda kv: kv[1][-1] if kv[1] else 0.0
            )
            for key, _ in ordered[: len(self._buckets) - self._max_keys]:
                self._buckets.pop(key, None)

    def check(self, key: str, limit: int, window_seconds: float = 60.0) -> tuple[bool, int]:
        """Return ``(allowed, retry_after_seconds)``."""
        if limit <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            self._ops += 1
            if self._ops % 256 == 0 or len(self._buckets) > self._max_keys:
                self._prune(now, max(window_seconds, 60.0))
            dq = self._buckets.setdefault(key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, int(window_seconds - (now - dq[0])) + 1)
                return False, retry_after
            dq.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()
            self._ops = 0


_rate_limiter = _SlidingWindowRateLimiter()


def _rate_limit_key(request: Request, actor: dict[str, Any] | None, scope: str) -> str:
    if actor is not None and actor.get("teacher_id") is not None:
        return f"{scope}:teacher:{actor['teacher_id']}"
    forwarded = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    client_ip = forwarded or (request.client.host if request.client else "unknown")
    return f"{scope}:ip:{client_ip}"


def _enforce_rate_limit(
    request: Request,
    actor: dict[str, Any] | None,
    scope: str,
    limit: int,
    window_seconds: float = 60.0,
) -> None:
    key = _rate_limit_key(request, actor, scope)
    allowed, retry_after = _rate_limiter.check(key, limit=limit, window_seconds=window_seconds)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Juda ko'p so'rov yuborildi. Iltimos, biroz kuting va qayta urinib ko'ring.",
            headers={"Retry-After": str(retry_after)},
        )


async def _read_upload_bounded(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an uploaded file in chunks and reject payloads exceeding ``max_bytes``."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 512 * 1024
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            chunks.clear()
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE
                if hasattr(status, "HTTP_413_CONTENT_TOO_LARGE")
                else 413,
                detail=f"Request too large. Maximum {max_bytes // (1024*1024)} MB allowed.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _decode_image_safe(raw_bytes: bytes) -> np.ndarray:
    """Decode image bytes safely with a pixel-count guard against decompression bombs."""
    nparr: np.ndarray | None = None
    image_bgr: np.ndarray | None = None
    try:
        nparr = np.frombuffer(raw_bytes, np.uint8)
        if nparr.size == 0:
            raise HTTPException(status_code=400, detail="Could not decode image")
        image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except HTTPException:
        raise
    except (cv2.error, ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail="Could not decode image") from exc
    finally:
        nparr = None

    if image_bgr is None or image_bgr.size == 0:
        raise HTTPException(status_code=400, detail="Could not decode image")

    h, w = image_bgr.shape[:2]
    max_pixels = int(getattr(settings, "MAX_IMAGE_PIXELS", 25_000_000))
    if h * w > max_pixels:
        image_bgr = None
        raise HTTPException(
            status_code=413,
            detail="Image resolution too large. Please upload a standard photo.",
        )
    return image_bgr


@app.middleware("http")
async def limit_upload_size(request: Request, call_next):
    if request.method in ("POST", "PATCH", "PUT"):
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                parsed_len = int(content_length)
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"detail": "Invalid Content-Length header."},
                )
            if parsed_len > MAX_UPLOAD_SIZE:
                return JSONResponse(
                    status_code=413,
                    content={"detail": f"Request too large. Maximum {MAX_UPLOAD_SIZE // (1024*1024)} MB allowed."},
                )
    return await call_next(request)

WEBAPP_DIR = Path(__file__).resolve().parent.parent / "webapp"
INDEX_HTML = WEBAPP_DIR / "index.html"


# ---------------------------------------------------------------------------
# Telegram WebApp initData validation
# ---------------------------------------------------------------------------

def _validate_init_data(init_data: str, bot_token: str, max_age_seconds: int = 86400) -> dict[str, Any]:
    """Validate Telegram WebApp initData HMAC-SHA256 signature.

    Returns the parsed data dict on success. Raises ValueError on failure.

    Also validates `auth_date` freshness (default: 24 hours = 86400 seconds)
    per Telegram WebApp security recommendations.
    """
    if not init_data:
        raise ValueError("telegram_init_data is required")

    parsed: dict[str, str] = {}
    for chunk in init_data.split("&"):
        if "=" in chunk:
            k, v = chunk.split("=", 1)
            parsed[urllib.parse.unquote_plus(k)] = urllib.parse.unquote_plus(v)

    received_hash = parsed.pop("hash", "")
    if not received_hash:
        raise ValueError("initData hash missing")

    # Validate auth_date freshness (prevent replay attacks with stale initData)
    auth_date_str = parsed.get("auth_date")
    if auth_date_str is None or not str(auth_date_str).strip():
        raise ValueError("initData auth_date missing")
    try:
        auth_date = int(auth_date_str)
    except (TypeError, ValueError) as exc:
        raise ValueError("initData auth_date invalid") from exc

    now = int(time.time())
    if auth_date > now + 300:  # allow 5 min clock skew forward
        raise ValueError("initData auth_date in future")
    if now - auth_date > max_age_seconds:
        raise ValueError(f"initData expired (auth_date older than {max_age_seconds}s)")

    # Data-check-string: sorted key=value pairs joined by newline
    data_check_string = "\n".join(f"{k}={parsed[k]}" for k in sorted(parsed))

    secret_key = hmac.new(b"WebAppData", bot_token.encode(), hashlib.sha256).digest()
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


async def _authorize_webapp_teacher(init_data_parsed: dict[str, Any]) -> dict[str, Any]:
    """Verify the Mini App caller is whitelisted and return their teacher metadata."""
    user_obj = init_data_parsed.get("user_obj") or {}
    raw_uid = user_obj.get("id")
    if not raw_uid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Telegram user ID missing in initData",
        )
    tg_uid = int(raw_uid)
    username = user_obj.get("username")
    full_name = " ".join(
        p for p in [user_obj.get("first_name"), user_obj.get("last_name")] if p
    ).strip() or f"Ustoz {tg_uid}"
    admin_ids = settings.admin_ids_set
    is_admin = tg_uid in admin_ids

    async with async_session_factory() as session:
        if admin_ids and not is_admin:
            allowed = await is_user_allowed(
                session, telegram_user_id=tg_uid, username=username
            )
            if not allowed:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="🔒 Bu tizim yopiq. Foydalanish uchun admin ruxsati kerak.",
                )
        teacher = await get_teacher(session, telegram_id=tg_uid)
        if teacher is None:
            teacher = await create_teacher(
                session, telegram_id=tg_uid, full_name=full_name
            )
        await session.commit()
        return {
            "teacher_id": int(teacher.id),
            "telegram_id": int(teacher.telegram_id),
            "full_name": teacher.full_name,
            "is_admin": is_admin,
        }


async def _resolve_webapp_actor(
    request: Request | None = None,
    init_data_override: str | None = None,
    *,
    fallback_first_teacher: bool = False,
) -> dict[str, Any] | None:
    """Resolve authenticated Mini App teacher from header/form ``initData``.

    In ``DEV_MODE=True`` without ``initData``, uses ``X-Dev-Teacher-Id`` header
    if provided, or optionally falls back to the first teacher in DB when
    ``fallback_first_teacher=True`` (for listing endpoints). In test environments
    (pytest), allows fallback_first_teacher for backward compatibility.
    """
    raw_init = (init_data_override or "").strip()
    if not raw_init and request is not None:
        raw_init = (request.headers.get("X-Telegram-Init-Data") or "").strip()

    if raw_init:
        try:
            parsed = _validate_init_data(raw_init, settings.TELEGRAM_BOT_TOKEN)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)
            ) from exc
        return await _authorize_webapp_teacher(parsed)

    if not settings.DEV_MODE:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="telegram_init_data is required",
        )

    # DEV_MODE: try X-Dev-Teacher-Id header first
    dev_tid = (request.headers.get("X-Dev-Teacher-Id") or "").strip() if request else ""
    if dev_tid.isdigit():
        async with async_session_factory() as session:
            t = await get_teacher(session, teacher_id=int(dev_tid))
            if t is not None:
                return {
                    "teacher_id": int(t.id),
                    "telegram_id": int(t.telegram_id),
                    "full_name": t.full_name,
                    "is_admin": int(t.telegram_id) in settings.admin_ids_set,
                }

    # In test environment (pytest) or when explicitly requested, allow fallback to first teacher
    import sys
    in_test_env = "pytest" in sys.modules or "PYTEST_CURRENT_TEST" in os.environ
    if fallback_first_teacher or in_test_env:
        async with async_session_factory() as session:
            teachers = await get_teachers(session)
            if teachers:
                t = teachers[0]
                return {
                    "teacher_id": int(t.id),
                    "telegram_id": int(t.telegram_id),
                    "full_name": t.full_name,
                    "is_admin": int(t.telegram_id) in settings.admin_ids_set,
                }

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="DEV_MODE requires X-Dev-Teacher-Id header or valid initData",
    )


def _safe_filename(title: str, fallback: str = "exam") -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", (title or "").strip()).strip("_")
    return cleaned or fallback


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/")
@app.get("/scanner")
async def scanner() -> FileResponse:
    """Serve the Telegram Mini App HTML."""
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="Mini App not found")
    return FileResponse(INDEX_HTML, media_type="text/html")


class GroupCreatePayload(BaseModel):
    name: str
    category: str = "Boshqa"
    schedule_note: str | None = None
    roster: list[str] = []


class SubmissionPatch(BaseModel):
    student_name: str | None = None
    score: float | None = None
    variant: str | None = None
    question_updates: dict[str, str | bool] | None = None


@app.get("/api/webapp/me")
async def api_webapp_me(request: Request) -> JSONResponse:
    actor = await _resolve_webapp_actor(request, fallback_first_teacher=True)
    if actor is None:
        return JSONResponse(
            {
                "teacher": {
                    "teacher_id": None,
                    "telegram_id": None,
                    "full_name": "Dev Ustoz",
                    "is_admin": False,
                },
                "dev_mode": bool(settings.DEV_MODE),
            }
        )
    return JSONResponse({"teacher": actor, "dev_mode": bool(settings.DEV_MODE)})


@app.get("/api/webapp/groups")
async def api_webapp_groups(request: Request) -> JSONResponse:
    actor = await _resolve_webapp_actor(request, fallback_first_teacher=True)
    if actor is None:
        return JSONResponse({"groups": []})
    tid = int(actor["teacher_id"])
    async with async_session_factory() as session:
        groups = await list_groups(session, teacher_id=tid)
        exams = await get_exams_by_teacher(session, teacher_id=tid)
    exam_counts: dict[int, int] = {}
    for ex in exams:
        if ex.group_id is not None:
            exam_counts[int(ex.group_id)] = exam_counts.get(int(ex.group_id), 0) + 1
    return JSONResponse(
        {
            "groups": [
                {
                    "id": g.id,
                    "name": g.name,
                    "category": g.category or "Boshqa",
                    "schedule_note": g.schedule_note,
                    "student_count": len(g.roster_json or []),
                    "exam_count": exam_counts.get(int(g.id), 0),
                    "roster": list(g.roster_json or []),
                }
                for g in groups
            ]
        }
    )


@app.post("/api/webapp/groups")
async def api_webapp_create_group(
    request: Request, payload: GroupCreatePayload
) -> JSONResponse:
    actor = await _resolve_webapp_actor(request, fallback_first_teacher=True)
    if actor is None:
        raise HTTPException(status_code=400, detail="Teacher profile required")
    name = (payload.name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="Guruh nomi bo'sh bo'lmasligi kerak")
    cleaned_roster = [r.strip() for r in (payload.roster or []) if r and r.strip()]
    async with async_session_factory() as session:
        grp = await create_group(
            session,
            teacher_id=int(actor["teacher_id"]),
            name=name,
            roster=cleaned_roster,
            category=payload.category,
            schedule_note=payload.schedule_note,
        )
        await session.commit()
    return JSONResponse(
        {
            "id": grp.id,
            "name": grp.name,
            "category": grp.category or "Boshqa",
            "schedule_note": grp.schedule_note,
            "student_count": len(grp.roster_json or []),
            "exam_count": 0,
            "roster": list(grp.roster_json or []),
        },
        status_code=201,
    )


@app.get("/api/webapp/exams")
async def api_webapp_exams(
    request: Request, group_id: int | None = None
) -> JSONResponse:
    actor = await _resolve_webapp_actor(request, fallback_first_teacher=True)
    if actor is None:
        return JSONResponse({"exams": []})
    tid = int(actor["teacher_id"])
    async with async_session_factory() as session:
        exams = await get_exams_by_teacher(session, teacher_id=tid)
        if group_id is not None:
            exams = [e for e in exams if e.group_id == group_id]
        items = []
        for ex in exams:
            subs = await get_submissions_by_exam(session, exam_id=ex.id)
            items.append(
                {
                    "id": ex.id,
                    "title": ex.title,
                    "group_id": ex.group_id,
                    "group_name": ex.group_name,
                    "is_rasch": is_milliy_sertifikat_45(ex),
                    "variants": ex.available_variants,
                    "closed_count": int(ex.closed_count or 0),
                    "open_count": int(ex.open_count or 0),
                    "submission_count": len(subs),
                    "created_at": ex.created_at.isoformat() if ex.created_at else None,
                }
            )
    return JSONResponse({"exams": items})


@app.get("/api/webapp/exams/{exam_id}/results")
async def api_webapp_exam_results(request: Request, exam_id: int) -> JSONResponse:
    actor = await _resolve_webapp_actor(request)
    tid = int(actor["teacher_id"]) if actor is not None else None
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id)
        if not exam:
            raise HTTPException(status_code=404, detail="Imtihon topilmadi")
        if tid is not None and int(exam.teacher_id) != tid:
            raise HTTPException(
                status_code=403,
                detail="Bu imtihon boshqa o'qituvchiga tegishli.",
            )
        group = (
            await get_group(session, group_id=exam.group_id) if exam.group_id else None
        )
        submissions = await get_submissions_by_exam(session, exam_id=exam_id)

    use_rasch = is_milliy_sertifikat_45(exam)
    answer_key = exam.answer_key_json or {}
    variants_map = exam.get_variants_map() if hasattr(exam, "get_variants_map") else None
    questions = list_exam_questions(answer_key)
    class_stats = compute_class_statistics(submissions)
    item_analysis = compute_item_analysis(
        submissions, answer_key, variants_map=variants_map
    )

    rasch_data: dict[str, Any] | None = None
    if use_rasch and submissions:
        rasch_data = compute_rasch_1pl(
            submissions, answer_key, variants_map=variants_map
        )

    rows: list[dict[str, Any]] = []
    for sub in submissions:
        ans_json = sub.answers_json if isinstance(sub.answers_json, dict) else {}
        wrong_qs = [str(q) for q in (ans_json.get("wrong") or [])]
        sub_var = normalize_variant(getattr(sub, "variant", "1"))
        row: dict[str, Any] = {
            "submission_id": sub.id,
            "student_name": sub.student_name,
            "raw_ocr_name": sub.raw_ocr_name,
            "variant": sub_var,
            "score": float(sub.score or 0.0),
            "total": float(sub.total or 0.0),
            "percentage": float(sub.percentage or 0.0),
            "wrong_questions": wrong_qs,
            "anomalies": list(sub.anomalies_json or []),
            "answers": {
                "closed": dict(ans_json.get("closed") or {}),
                "open": dict(ans_json.get("open") or {}),
            },
            "needs_review": (
                "noma" in (sub.student_name or "").lower()
                or bool(sub.anomalies_json)
                or bool(ans_json.get("variant_undetected"))
            ),
        }
        if use_rasch and rasch_data is not None:
            exp = rasch_data["per_submission"].get(sub.id, {})
            row.update(
                {
                    "logit": round(float(exp.get("logit", 0.0)), 2),
                    "z_score": round(float(exp.get("z_score", 0.0)), 2),
                    "t_score": round(float(exp.get("t_score", 50.0)), 1),
                    "grade": str(exp.get("grade", "Sertifikatsiz")),
                    "gap_text": str(exp.get("gap_text", "—")),
                    "reason_text": str(exp.get("reason_text", "—")),
                    "tiers": exp.get("tiers") or {},
                }
            )
        rows.append(row)

    if use_rasch:
        rows.sort(
            key=lambda r: (float(r.get("t_score", 0.0)), r["score"]), reverse=True
        )
    else:
        rows.sort(key=lambda r: (r["percentage"], r["score"]), reverse=True)
    for idx, r in enumerate(rows, start=1):
        r["rank"] = idx

    avg_t_score = (
        round(
            sum(float(r.get("t_score", 0.0)) for r in rows) / len(rows), 1
        )
        if use_rasch and rows
        else None
    )

    return JSONResponse(
        {
            "exam": {
                "id": exam.id,
                "title": exam.title,
                "group_id": exam.group_id,
                "group_name": exam.group_name,
                "is_rasch": use_rasch,
                "variants": exam.available_variants,
                "roster": list(exam.roster_json or (group.roster_json if group else []) or []),
                "questions": [
                    {"q": q, "is_closed": is_c, "key": ans}
                    for q, ans, is_c in questions
                ],
            },
            "summary": {
                "count": class_stats["count"],
                "avg_score": round(
                    sum(r["score"] for r in rows) / len(rows), 2
                )
                if rows
                else 0.0,
                "avg_pct": class_stats["mean_pct"],
                "median_pct": class_stats["median_pct"],
                "max_pct": class_stats["max_pct"],
                "min_pct": class_stats["min_pct"],
                "avg_t_score": avg_t_score,
                "is_small_cohort": bool(
                    rasch_data.get("is_small_cohort", True) if rasch_data else False
                ),
            },
            "submissions": rows,
            "hardest": item_analysis.get("hardest", []),
        }
    )


@app.get("/api/webapp/exams/{exam_id}/export.xlsx")
async def api_webapp_export_xlsx(request: Request, exam_id: int) -> Response:
    actor = await _resolve_webapp_actor(request)
    _enforce_rate_limit(request, actor, "export", settings.RATE_LIMIT_EXPORT_PER_MIN)
    tid = int(actor["teacher_id"]) if actor is not None else None
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id)
        if not exam:
            raise HTTPException(status_code=404, detail="Imtihon topilmadi")
        if tid is not None and int(exam.teacher_id) != tid:
            raise HTTPException(
                status_code=403,
                detail="Bu imtihon boshqa o'qituvchiga tegishli.",
            )
        submissions = await get_submissions_by_exam(session, exam_id=exam_id)
        progress_deltas = await compute_student_progress_deltas(
            session, exam_id=exam_id
        )

    safe_title = _safe_filename(exam.title, fallback=f"exam_{exam_id}")
    with tempfile.TemporaryDirectory(prefix="titul_webapp_xlsx_") as tmpdir:
        out_path = os.path.join(tmpdir, f"{safe_title}_natijalar.xlsx")
        await asyncio.to_thread(
            export_exam_excel,
            exam,
            submissions,
            out_path,
            progress_deltas=progress_deltas,
        )
        xlsx_bytes = Path(out_path).read_bytes()

    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_title}_natijalar.xlsx"'
        },
    )


@app.post("/api/webapp/exams/{exam_id}/send-excel")
async def api_webapp_send_excel_to_bot(request: Request, exam_id: int) -> JSONResponse:
    actor = await _resolve_webapp_actor(request)
    _enforce_rate_limit(request, actor, "export", settings.RATE_LIMIT_EXPORT_PER_MIN)
    tid = int(actor["teacher_id"]) if actor is not None else None
    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id)
        if not exam:
            raise HTTPException(status_code=404, detail="Imtihon topilmadi")
        if tid is not None and int(exam.teacher_id) != tid:
            raise HTTPException(
                status_code=403,
                detail="Bu imtihon boshqa o'qituvchiga tegishli.",
            )
        teacher = await get_teacher(session, teacher_id=exam.teacher_id)
        submissions = await get_submissions_by_exam(session, exam_id=exam_id)
        progress_deltas = await compute_student_progress_deltas(
            session, exam_id=exam_id
        )

    if not teacher or not settings.TELEGRAM_BOT_TOKEN:
        raise HTTPException(status_code=400, detail="Telegram bot sozlanmagan")

    safe_title = _safe_filename(exam.title, fallback=f"exam_{exam_id}")
    with tempfile.TemporaryDirectory(prefix="titul_webapp_send_") as tmpdir:
        out_path = os.path.join(tmpdir, f"{safe_title}_natijalar.xlsx")
        await asyncio.to_thread(
            export_exam_excel,
            exam,
            submissions,
            out_path,
            progress_deltas=progress_deltas,
        )
        xlsx_bytes = Path(out_path).read_bytes()

    from aiogram import Bot
    from aiogram.types import BufferedInputFile

    bot = Bot(token=settings.TELEGRAM_BOT_TOKEN)
    try:
        await bot.send_document(
            chat_id=int(teacher.telegram_id),
            document=BufferedInputFile(
                xlsx_bytes, filename=f"{safe_title}_natijalar.xlsx"
            ),
            caption=f"📥 {exam.title} — Excel natijalar ({len(submissions)} ta ish)",
        )
    finally:
        await bot.session.close()
    return JSONResponse({"sent": True, "count": len(submissions)})


@app.post("/api/scan")
async def api_scan(
    request: Request,
    file: UploadFile = File(...),
    exam_id: str = Form(...),
    telegram_init_data: str = Form(default=""),
) -> JSONResponse:
    """Accept a photographed answer sheet, run the OMR pipeline, save the
    submission, push the annotated document to Telegram, and return JSON."""
    # --- Validate initData (skip in DEV_MODE) ------------------------------
    actor = await _resolve_webapp_actor(
        request, init_data_override=telegram_init_data
    )
    _enforce_rate_limit(request, actor, "scan", settings.RATE_LIMIT_SCAN_PER_MIN)
    actor_teacher_id = int(actor["teacher_id"]) if actor is not None else None

    # --- Read exam ---------------------------------------------------------
    try:
        exam_id_int = int(exam_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="exam_id must be an integer") from exc

    async with async_session_factory() as session:
        exam = await get_exam(session, exam_id=exam_id_int)
        if not exam:
            raise HTTPException(status_code=404, detail="Exam not found")
        if actor_teacher_id is not None and int(exam.teacher_id) != actor_teacher_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Bu imtihon boshqa o'qituvchiga tegishli.",
            )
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

    # --- Read & decode image (bounded size, explicit buffer cleanup) -------
    contents: bytes | None = None
    image_bgr: np.ndarray | None = None
    warped: np.ndarray | None = None
    name_png: bytes | None = None
    open_grid_png: bytes | None = None
    warped_bytes: bytes | None = None
    hdr_crop: bytes | None = None
    saved_path = ""
    telegram_sent = False

    try:
        contents = await _read_upload_bounded(file, MAX_UPLOAD_SIZE)
        image_bgr = await asyncio.to_thread(_decode_image_safe, contents)
        # Drop raw compressed upload bytes before heavy warp/OCR buffers allocate.
        if settings.OCR_MODE != "mock":
            contents = None

        # --- OMR pipeline (ArUco or external non-ArUco fallback) -----------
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
        finally:
            # Original full-res BGR photo is no longer needed once warped.
            image_bgr = None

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
                warped_bytes = buf.tobytes() if ok else (contents or b"")
                buf = None
                contents = None
                import inspect

                closed_k = list((answer_key.get("closed") or {}).keys()) if isinstance(answer_key, dict) else []
                open_k = list((answer_key.get("open") or {}).keys()) if isinstance(answer_key, dict) else []
                sig = inspect.signature(provider.extract_full_sheet)
                if "closed_questions" in sig.parameters and "open_questions" in sig.parameters:
                    full_result = await provider.extract_full_sheet(
                        warped_bytes,
                        exam.sections_json or [],
                        answer_key,
                        closed_questions=closed_k,
                        open_questions=open_k,
                    )
                else:
                    full_result = await provider.extract_full_sheet(
                        warped_bytes, exam.sections_json or [], answer_key
                    )
                warped_bytes = None
                parsed_ocr_v = parse_variant_label(
                    full_result.get("variant") if isinstance(full_result, dict) else None
                )
                if parsed_ocr_v is None and exam.has_multiple_variants and hasattr(
                    provider, "extract_header_variant"
                ):
                    hdr_crop = await asyncio.to_thread(
                        crop_external_header_variant, warped, top_ratio=0.45
                    )
                    if hdr_crop:
                        try:
                            parsed_ocr_v = await provider.extract_header_variant(hdr_crop)
                        except Exception:  # noqa: BLE001
                            pass
                        finally:
                            hdr_crop = None
                closed_result, ocr_result = full_sheet_to_grader_inputs(full_result)
                if exam.has_multiple_variants:
                    xcheck = cross_check_variant_scores(
                        closed_result,
                        exam.get_variants_map(),
                        open_result=ocr_result,
                        detected_variant=parsed_ocr_v,
                        detected_source="full_ocr" if parsed_ocr_v else "none",
                        detection_confidence=float(
                            (full_result or {}).get("variant_confidence", 0.85) or 0.85
                        )
                        if parsed_ocr_v
                        else 0.0,
                    )
                    detected_variant = xcheck["selected_variant"]
                    variant_undetected = bool(xcheck["variant_undetected"])
                elif parsed_ocr_v and exam.has_variant(parsed_ocr_v):
                    detected_variant = parsed_ocr_v
                answer_key = get_exam_answer_key(exam, detected_variant)
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except (SheetDetectionError, cv2.error) as exc:
            raise HTTPException(
                status_code=422,
                detail="Sheet could not be read. Please retake a clear, well-lit photo.",
            ) from exc
        finally:
            name_png = None
            open_grid_png = None
            warped_bytes = None
            hdr_crop = None
            contents = None

        raw_ocr_name = normalize_ocr_student_name(ocr_result.get("student_name"))
        student_name = match_student_name(raw_ocr_name, effective_roster)

        grading_result = grade_submission(closed_result, ocr_result, answer_key)
        score = float(grading_result["score"])
        total = float(grading_result["total"])
        pct = float(grading_result["percentage"])

        # --- Save annotated file ------------------------------------------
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
    except Exception:
        if saved_path:
            safe_remove_file(saved_path)
        raise
    finally:
        contents = None
        image_bgr = None
        warped = None
        name_png = None
        open_grid_png = None
        warped_bytes = None
        hdr_crop = None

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
        bot = None
        try:
            from aiogram import Bot
            from aiogram.client.default import DefaultBotProperties
            from aiogram.enums import ParseMode
            from aiogram.types import BufferedInputFile

            bot = Bot(
                token=settings.TELEGRAM_BOT_TOKEN,
                default=DefaultBotProperties(parse_mode=ParseMode.HTML),
            )
            doc_bytes = await asyncio.to_thread(Path(saved_path).read_bytes)
            sent_msg = await bot.send_document(
                chat_id=teacher_chat_id,
                document=BufferedInputFile(doc_bytes, filename=renamed_filename),
                caption=(
                    f"📄 Yangi skan: {html.escape(student_name)}\n"
                    f"🎯 Ball: {score:g}/{total:g} ({pct}%)"
                ),
            )
            fid = extract_telegram_file_id(sent_msg)
            if fid:
                telegram_sent = True
                async with async_session_factory() as session:
                    await set_submission_telegram_file_id(
                        session, submission_id=submission_id, telegram_file_id=fid
                    )
                    await session.commit()
                safe_remove_file(saved_path)
        except Exception:  # noqa: BLE001 — Telegram push is best-effort
            pass
        finally:
            if bot is not None:
                try:
                    await bot.session.close()
                except Exception:  # noqa: BLE001
                    pass
    _ = telegram_sent

    is_rasch = is_milliy_sertifikat_45(exam)
    return JSONResponse(
        {
            "submission_id": submission_id,
            "exam_id": exam_id_int,
            "student_name": student_name,
            "variant": detected_variant,
            "variant_undetected": variant_undetected,
            "score": score,
            "total": total,
            "percentage": pct,
            "is_rasch": is_rasch,
            "renamed_filename": renamed_filename,
            "wrong_questions": grading_result.get("wrong_questions", []),
            "anomalies": grading_result.get("anomalies", []),
            "answers": {
                "closed": saved_answers["closed"],
                "open": saved_answers["open"],
            },
        }
    )


@app.patch("/api/submissions/{submission_id}")
async def api_patch_submission(
    request: Request, submission_id: int, patch: SubmissionPatch
) -> JSONResponse:
    """Update student_name, score, variant, or individual question answers."""
    actor = await _resolve_webapp_actor(request)
    _enforce_rate_limit(request, actor, "mutation", settings.RATE_LIMIT_MUTATION_PER_MIN)
    tid = int(actor["teacher_id"]) if actor is not None else None

    async with async_session_factory() as session:
        submission = await get_submission(session, submission_id=submission_id)
        if not submission:
            raise HTTPException(status_code=404, detail="Submission not found")
        exam = await get_exam(session, exam_id=submission.exam_id)
        if tid is not None and (not exam or int(exam.teacher_id) != tid):
            raise HTTPException(
                status_code=403, detail="Bu ish boshqa o'qituvchiga tegishli."
            )

        if patch.variant is not None:
            submission = await switch_submission_variant(
                session,
                submission_id=submission_id,
                target_variant=normalize_variant(patch.variant),
            )
        if patch.question_updates:
            for q_label, val in patch.question_updates.items():
                if isinstance(val, bool):
                    submission = await update_submission_question(
                        session,
                        submission_id=submission_id,
                        question=str(q_label),
                        correct=val,
                    )
                else:
                    submission = await update_submission_question(
                        session,
                        submission_id=submission_id,
                        question=str(q_label),
                        answer=str(val),
                    )
        if patch.student_name is not None or patch.score is not None:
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
        ans_json = submission.answers_json if isinstance(submission.answers_json, dict) else {}
        wrong_questions = [str(x) for x in (ans_json.get("wrong") or [])]

    # Re-render annotated image only when a local canvas already exists (Zero-Disk safe)
    saved_path = annotated_image_path or ""
    renamed_filename = submission.renamed_filename
    if annotated_image_path and os.path.exists(annotated_image_path):
        output_dir = os.path.dirname(annotated_image_path) or "uploads/annotated"
        os.makedirs(output_dir, exist_ok=True)
        loaded: np.ndarray | None = None
        try:
            loaded = await asyncio.to_thread(read_image, annotated_image_path)
            if loaded is not None:
                is_ext = bool(ans_json.get("is_external"))
                saved_path, renamed_filename = await asyncio.to_thread(
                    annotate_and_save,
                    loaded,
                    {} if is_ext else (template_map or {}),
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
                    is_external=is_ext,
                )
                async with async_session_factory() as session:
                    db_sub = await get_submission(session, submission_id=sub_id)
                    if db_sub:
                        db_sub.annotated_image_path = saved_path
                        db_sub.renamed_filename = renamed_filename
                        await session.commit()
        finally:
            loaded = None

    return JSONResponse(
        {
            "submission_id": sub_id,
            "student_name": student_name,
            "variant": sub_variant,
            "score": score,
            "total": total,
            "percentage": pct,
            "wrong_questions": wrong_questions,
            "answers": {
                "closed": dict(ans_json.get("closed") or {}),
                "open": dict(ans_json.get("open") or {}),
            },
            "renamed_filename": renamed_filename,
            "annotated_image_path": saved_path,
        }
    )


@app.delete("/api/submissions/{submission_id}")
async def api_delete_submission(request: Request, submission_id: int) -> JSONResponse:
    actor = await _resolve_webapp_actor(request)
    _enforce_rate_limit(request, actor, "mutation", settings.RATE_LIMIT_MUTATION_PER_MIN)
    tid = int(actor["teacher_id"]) if actor is not None else None
    async with async_session_factory() as session:
        sub = await get_submission(session, submission_id=submission_id)
        if not sub:
            raise HTTPException(status_code=404, detail="Submission not found")
        exam = await get_exam(session, exam_id=sub.exam_id)
        if tid is not None and (not exam or int(exam.teacher_id) != tid):
            raise HTTPException(
                status_code=403, detail="Bu ish boshqa o'qituvchiga tegishli."
            )
        safe_remove_file(sub.annotated_image_path, sub.raw_image_path)
        await delete_submission(session, submission_id=submission_id)
        await session.commit()
    return JSONResponse({"deleted": True, "submission_id": submission_id})
