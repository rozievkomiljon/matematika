"""Phase 3 — Vision OCR client for student name + open-answer handwriting crops.

Defines an ``OCRProvider`` protocol and two implementations:

* ``OpenAICompatibleVisionOCR`` — calls ``{OCR_API_BASE_URL}/chat/completions``
  via ``httpx.AsyncClient`` (real API, selected when ``OCR_MODE=real``).
* ``MockOCRProvider`` — deterministic offline stub (selected when
  ``OCR_MODE=mock``, the default for dev/tests).
"""

from __future__ import annotations

import asyncio
import base64
import contextvars
import json
import logging
import math
import re
import time
from collections.abc import Callable, Coroutine
from contextlib import contextmanager
from typing import Any, Protocol, runtime_checkable

import cv2
import httpx
import numpy as np

from app.config import settings
from app.db.models import parse_variant_label
from app.services.free_model_router import (
    FreeVisionModelRouter,
    get_free_model_router,
    is_openrouter_base_url,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers for safe JSON parsing
# ---------------------------------------------------------------------------


def _strip_code_fences(text: str) -> str:
    """Remove markdown code fences (```json ... ```) from text."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _decode_json_str(raw: str) -> str:
    """Decode a JSON string body (without surrounding quotes)."""
    try:
        return json.loads(f'"{raw}"')
    except json.JSONDecodeError:
        return raw


def _salvage_truncated_json(src: str) -> dict | None:
    """Extract complete ``"Q": "VAL"`` pairs and nested objects from truncated JSON."""
    if not src or not src.lstrip().startswith("{"):
        return None
    src = src.lstrip()

    result: dict[str, Any] = {}
    depth = 0
    in_str = False
    escape = False

    depth1_chunks: list[str] = []
    d1_start = 1

    section_key: str | None = None
    d2_chunks: list[str] = []
    d2_start = -1

    q_key: str | None = None
    d3_start = -1

    def _last_key_before(segment: str) -> str | None:
        matches = re.findall(r'"([^"\\]+)"\s*:\s*$', segment)
        return matches[-1] if matches else None

    for i, ch in enumerate(src):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
            continue

        if ch == "{":
            if depth == 0:
                depth = 1
                d1_start = i + 1
            elif depth == 1:
                depth1_chunks.append(src[d1_start:i])
                section_key = _last_key_before("".join(depth1_chunks))
                depth = 2
                d2_start = i + 1
                d2_chunks = []
            elif depth == 2:
                d2_chunks.append(src[d2_start:i])
                q_key = _last_key_before("".join(d2_chunks))
                depth = 3
                d3_start = i
            else:
                depth += 1
        elif ch == "}":
            if depth == 3:
                depth = 2
                if section_key and q_key:
                    block = src[d3_start : i + 1]
                    try:
                        obj = json.loads(block)
                        if isinstance(obj, dict):
                            result.setdefault(section_key, {})[q_key] = obj
                    except json.JSONDecodeError:
                        pass
                d2_start = i + 1
                q_key = None
            elif depth == 2:
                d2_chunks.append(src[d2_start:i])
                if section_key:
                    d2_text = "".join(d2_chunks)
                    for k, v in re.findall(r'"([^"\\]+)"\s*:\s*"((?:[^"\\]|\\.)*)"', d2_text):
                        result.setdefault(section_key, {})[k] = _decode_json_str(v)
                depth = 1
                d1_start = i + 1
                section_key = None
                d2_chunks = []
            elif depth > 0:
                depth -= 1

    if depth >= 2 and section_key:
        if depth == 2:
            d2_chunks.append(src[d2_start:])
        d2_text = "".join(d2_chunks)
        for k, v in re.findall(r'"([^"\\]+)"\s*:\s*"((?:[^"\\]|\\.)*)"', d2_text):
            result.setdefault(section_key, {})[k] = _decode_json_str(v)
    if depth >= 1:
        if depth == 1:
            depth1_chunks.append(src[d1_start:])
        d1_text = "".join(depth1_chunks)
        for k, v in re.findall(r'"([^"\\]+)"\s*:\s*"((?:[^"\\]|\\.)*)"', d1_text):
            if k not in result:
                result[k] = _decode_json_str(v)

    return result if result else None


def _parse_json_safe(text: str, fallback: dict) -> dict:
    """Safely parse JSON with fallback, handling markdown fences and LaTeX backslashes.

    Fixes common Vision OCR output issues:
    - Strips markdown code fences (```json ... ```)
    - Fixes unescaped LaTeX backslashes (\\sqrt -> \\sqrt, \\frac -> \\frac)
    - Extracts outermost JSON object if extra text is present
    - Salvages complete ``"Q": "VAL"`` pairs / nested objects if JSON was truncated
    - Returns ``fallback`` when the payload is not a JSON object
    """
    text = _strip_code_fences(text)

    # Fix unescaped LaTeX backslashes: a single backslash before a letter
    # (e.g. ``\sqrt``, ``\frac``) is invalid JSON. Escape bare ones only, so
    # already-escaped sequences (``\\sqrt``) are left intact.
    text = re.sub(r"(?<!\\)\\(?=[a-zA-Z])", r"\\\\", text)

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    raw_from_brace = text[first_brace:] if first_brace != -1 else ""
    candidate = (
        text[first_brace : last_brace + 1]
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace
        else text
    )

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        # Try to fix trailing commas and retry
        try:
            fixed = re.sub(r",\s*}", "}", candidate)
            fixed = re.sub(r",\s*]", "]", fixed)
            parsed = json.loads(fixed)
        except json.JSONDecodeError:
            salvaged = _salvage_truncated_json(raw_from_brace)
            if salvaged is not None:
                logger.warning(
                    "Salvaged %d top-level key(s) from truncated OCR JSON",
                    len(salvaged),
                )
                return salvaged
            logger.warning("Failed to parse OCR JSON, using fallback: %s", candidate[:200])
            return fallback

    if not isinstance(parsed, dict):
        logger.warning("OCR JSON was not an object, using fallback: %s", str(parsed)[:200])
        return fallback
    return parsed


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Coerce Vision-returned confidence values to ``float`` without crashing."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


_UNKNOWN_NAME_PLACEHOLDERS: frozenset[str] = frozenset(
    {
        "",
        "null",
        "none",
        "n/a",
        "na",
        "-",
        "—",
        "–",
        "?",
        "unknown",
        "nomalum",
        "noma'lum",
        "noma’lum",
        "nomaʻlum",
    }
)


def normalize_ocr_student_name(raw_name: Any, fallback: str = "Noma'lum") -> str:
    """Clean OCR-extracted student names, mapping blank/placeholder tokens to ``fallback``."""
    text = re.sub(r"\s+", " ", str(raw_name or "")).strip()
    if not text or text.lower() in _UNKNOWN_NAME_PLACEHOLDERS:
        return fallback
    compact = re.sub(r"['’‘ʻʼ`´ˈ\s]+", "", text.lower())
    if compact in ("nomalum", "unknown", "null", "none", "na"):
        return fallback
    return text



# ---------------------------------------------------------------------------
# Helpers for full-sheet OCR & grader input conversion
# ---------------------------------------------------------------------------


def _normalize_closed_answers(
    payload: dict | None, expected_questions: dict[str, str] | list[str]
) -> dict[str, dict]:
    """Normalize closed MCQ answers from either flat ``{"1": "A"}`` or nested
    ``{"closed_answers": {"1": {"selected": "A", "confidence": 0.99}}}`` JSON."""
    data = payload if isinstance(payload, dict) else {}
    nested = data.get("closed_answers")
    raw_closed = nested if isinstance(nested, dict) else data

    closed_answers: dict[str, dict] = {}
    for q in expected_questions:
        entry = raw_closed.get(q)
        if isinstance(entry, dict):
            sel = entry.get("selected")
            conf = (
                _safe_float(entry.get("confidence", 0.0) or 0.0)
                if "confidence" in entry
                else 0.85
            )
        else:
            sel = entry
            conf = 0.85
        sel_str = str(sel).strip().upper() if sel is not None else ""
        if sel_str in ("", "NULL", "NONE"):
            sel_str = ""
        closed_answers[q] = {
            "selected": sel_str if sel_str else None,
            "confidence": conf if sel_str else 0.0,
        }
    return closed_answers


def _normalize_open_answers(
    payload: dict | None, open_labels: list[str]
) -> dict[str, dict]:
    """Normalize open-ended answers from nested or flat Vision OCR payloads."""
    data = payload if isinstance(payload, dict) else {}
    nested = data.get("open_answers")
    raw_open = nested if isinstance(nested, dict) else data

    open_answers: dict[str, dict] = {}
    for label in open_labels:
        entry = raw_open.get(label)
        if isinstance(entry, dict):
            val = entry.get("value", "")
            conf = (
                _safe_float(entry.get("confidence", 0.0) or 0.0)
                if "confidence" in entry
                else 0.85
            )
        else:
            val = entry
            conf = 0.85
        val_str = "" if val is None else str(val).strip()
        open_answers[label] = {
            "value": val_str,
            "confidence": conf if val_str else 0.0,
        }
    return open_answers


def _describe_expected_questions(
    sections: list[dict] | None, answer_key: dict | None
) -> tuple[list[str], dict[str, str], list[str]]:
    """Build prompt descriptions + expected closed/open question labels."""
    closed_specs: list[str] = []
    closed_map: dict[str, str] = {}  # q -> options range e.g. "A-D" / "A-F"
    open_labels: list[str] = []

    for s in sections or []:
        stype = s.get("type", "")
        start = int(s.get("start", 1))
        end = int(s.get("end", 0))
        if end < start:
            continue
        if stype == "mcq_4":
            closed_specs.append(f"{start}..{end} (options A-D)")
            for q in range(start, end + 1):
                closed_map[str(q)] = "A-D"
        elif stype == "mcq_6":
            closed_specs.append(f"{start}..{end} (options A-F)")
            for q in range(start, end + 1):
                closed_map[str(q)] = "A-F"
        elif stype == "open_single":
            for q in range(start, end + 1):
                open_labels.append(str(q))
        elif stype == "open_ab":
            for q in range(start, end + 1):
                open_labels.append(f"{q}a")
                open_labels.append(f"{q}b")

    ak = answer_key or {}
    if isinstance(ak, dict):
        for q in ak.get("closed") or {}:
            qs = str(q)
            if qs not in closed_map:
                closed_map[qs] = "A-F"
        for q in ak.get("open") or {}:
            qs = str(q)
            if qs not in open_labels:
                open_labels.append(qs)

    if not closed_specs and closed_map:
        closed_specs.append(", ".join(closed_map.keys()))

    return closed_specs, closed_map, open_labels


def _prepare_high_detail_jpeg_b64(image_bytes: bytes) -> str:
    """Re-encode image as JPEG quality=90 with max edge 2000px for Vision OCR."""
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return base64.b64encode(image_bytes).decode("ascii")
    h, w = img.shape[:2]
    max_edge = max(h, w)
    if max_edge > 2000:
        scale = 2000.0 / float(max_edge)
        img = cv2.resize(
            img,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return base64.b64encode(image_bytes).decode("ascii")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def full_sheet_to_grader_inputs(full_result: dict) -> tuple[dict, dict]:
    """Convert ``extract_full_sheet`` output into ``(closed_result, open_result)``
    matching ``grade_submission(closed_result, open_result, answer_key)``."""
    raw_closed = (full_result or {}).get("closed_answers", {}) or {}
    raw_open = (full_result or {}).get("open_answers", {}) or {}

    answers: dict[str, dict] = {}
    anomalies: list[dict] = []

    for q, entry in raw_closed.items():
        qs = str(q)
        if not isinstance(entry, dict):
            entry = {"selected": entry, "confidence": 0.9}
        selected = entry.get("selected")
        conf = _safe_float(entry.get("confidence", 0.0) or 0.0)
        sel_clean = str(selected).strip().upper() if selected is not None else ""
        if not sel_clean:
            answers[qs] = {"selected": None, "state": "blank", "confidence": conf, "fills": {}}
            anomalies.append({"question": qs, "type": "blank", "fills": {}})
        elif conf < 0.75:
            answers[qs] = {
                "selected": sel_clean,
                "state": "low_confidence",
                "confidence": conf,
                "fills": {},
            }
            anomalies.append(
                {"question": qs, "type": "low_confidence", "confidence": conf, "fills": {}}
            )
        else:
            answers[qs] = {
                "selected": sel_clean,
                "state": "filled",
                "confidence": conf,
                "fills": {},
            }

    open_answers: dict[str, dict] = {}
    for q, entry in raw_open.items():
        qs = str(q)
        if not isinstance(entry, dict):
            entry = {"value": entry, "confidence": 0.9}
        val = entry.get("value", "")
        conf = _safe_float(entry.get("confidence", 0.0) or 0.0)
        val_str = "" if val is None else str(val).strip()
        if not val_str:
            open_answers[qs] = {"value": "", "confidence": 0.0, "status": "blank"}
        elif conf < 0.75:
            open_answers[qs] = {
                "value": val_str,
                "confidence": conf,
                "status": "low_confidence",
            }
        else:
            open_answers[qs] = {
                "value": val_str,
                "confidence": conf,
                "status": "filled",
            }

    closed_result = {"answers": answers, "anomalies": anomalies}
    open_result = {
        "student_name": str((full_result or {}).get("student_name", "") or ""),
        "name_confidence": float((full_result or {}).get("name_confidence", 0.0) or 0.0),
        "variant": parse_variant_label((full_result or {}).get("variant")),
        "open_answers": open_answers,
    }
    return closed_result, open_result


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class OCRProvider(Protocol):
    """Vision OCR provider: extracts student name + open answers from crop images."""

    async def extract_name_and_open_answers(
        self,
        name_crop_bytes: bytes,
        open_grid_bytes: bytes | None,
        open_labels: list[str],
    ) -> dict:
        """Return ``{"student_name": str, "name_confidence": float,
        "open_answers": {label: {"value": str, "confidence": float}}}``."""
        ...  # pragma: no cover - protocol

    async def extract_full_sheet(
        self,
        image_bytes: bytes,
        sections: list[dict],
        answer_key: dict,
    ) -> dict:
        """Read a full external/non-ArUco answer sheet image via Vision AI."""
        ...  # pragma: no cover - protocol


# ---------------------------------------------------------------------------
# Real provider: OpenAI-compatible Vision API
# ---------------------------------------------------------------------------


class _EmptyOCRResponseError(Exception):
    """Internal retryable signal when Vision API returns empty/blank JSON."""


class _InvalidOCRQualityError(Exception):
    """Raised when a Vision OCR response fails strict JSON or quality validation."""


_PARSE_SENTINEL: dict[str, Any] = {"__ocr_parse_failed__": True}
_VALID_MCQ_LETTERS: frozenset[str] = frozenset({"A", "B", "C", "D", "E", "F"})
_ocr_validator_ctx: contextvars.ContextVar[Callable[[dict], bool] | None] = (
    contextvars.ContextVar("_ocr_validator_ctx", default=None)
)
_ocr_reasoning_effort_ctx: contextvars.ContextVar[str | None] = (
    contextvars.ContextVar("_ocr_reasoning_effort_ctx", default=None)
)


@contextmanager
def _ocr_validator_scope(validator: Callable[[dict], bool] | None):
    """Attach a strict response validator across ``_vision_json`` calls without
    changing method signatures (keeps test mocks/subclasses compatible)."""
    token = _ocr_validator_ctx.set(validator)
    try:
        yield
    finally:
        _ocr_validator_ctx.reset(token)


@contextmanager
def _ocr_reasoning_effort_scope(effort: str | None):
    """Override the ``reasoning.effort`` sent when reasoning is disabled-by-default.

    ``None`` keeps the historical ``{"effort": "none"}``; ``"low"`` enables light
    reasoning for passes (open handwriting / dense MCQ) where it measurably helps.
    """
    token = _ocr_reasoning_effort_ctx.set(effort)
    try:
        yield
    finally:
        _ocr_reasoning_effort_ctx.reset(token)


def _reasoning_payload() -> dict:
    effort = _ocr_reasoning_effort_ctx.get() or "none"
    return {"effort": effort}


async def _post_chat_with_compat(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
) -> httpx.Response:
    """POST ``/chat/completions``, retrying once without ``reasoning`` or
    ``response_format`` when a provider rejects them with HTTP 400/422."""
    resp = await client.post(url, headers=headers, json=payload)
    if resp.status_code not in (400, 422):
        return resp

    cur_payload = dict(payload)
    body_lower = ""
    try:
        body_lower = (resp.text or "").lower()
    except Exception:  # noqa: BLE001
        body_lower = ""

    if "reasoning" in cur_payload and (
        "reasoning" in body_lower
        or "effort" in body_lower
        or ("response_format" not in body_lower and "json_object" not in body_lower)
    ):
        cur_payload = {k: v for k, v in cur_payload.items() if k != "reasoning"}
        resp = await client.post(url, headers=headers, json=cur_payload)
        if resp.status_code not in (400, 422):
            return resp

    if "response_format" in cur_payload:
        cur_payload = {k: v for k, v in cur_payload.items() if k != "response_format"}
        resp = await client.post(url, headers=headers, json=cur_payload)
        if resp.status_code not in (400, 422):
            return resp

    if "reasoning" in cur_payload:
        cur_payload = {k: v for k, v in cur_payload.items() if k != "reasoning"}
        resp = await client.post(url, headers=headers, json=cur_payload)
    return resp


def _parse_json_strict(text: str) -> dict:
    """Parse a JSON object strictly; raise ``_InvalidOCRQualityError`` if unparseable."""
    parsed = _parse_json_safe(text, _PARSE_SENTINEL)
    if parsed is _PARSE_SENTINEL or not isinstance(parsed, dict) or not parsed:
        raise _InvalidOCRQualityError("Vision OCR returned unparseable or non-object JSON")
    return parsed


def _is_valid_header_result(payload: dict) -> bool:
    """Require a non-empty, non-placeholder student name on header OCR."""
    if not isinstance(payload, dict):
        return False
    return normalize_ocr_student_name(payload.get("student_name"), fallback="") != ""


def _is_valid_header_variant_result(payload: dict) -> bool:
    """Require a dict containing a ``variant`` key with null or parseable value."""
    if not isinstance(payload, dict) or "variant" not in payload:
        return False
    raw = payload.get("variant")
    if raw is None or str(raw).strip().lower() in ("", "null", "none"):
        return True
    return parse_variant_label(raw) is not None


def _make_closed_validator(
    expected_keys: list[str], options: dict[str, str] | None = None
) -> Callable[[dict], bool]:
    """Build strict validator requiring near-complete, in-range MCQ extraction.

    A weak free model that silently drops whole rows (or shifts them) must NOT
    pass: we require >= 85% coverage of the expected questions with valid letters
    and no out-of-range option letters (E/F on an A-D question). Partial output
    fails validation so the router escalates to the stronger paid model.
    """
    if not expected_keys:
        return lambda payload: isinstance(payload, dict)

    min_valid = 1 if len(expected_keys) < 10 else max(3, math.ceil(len(expected_keys) * 0.85))
    opts = options or {}

    def _validate(payload: dict) -> bool:
        if not isinstance(payload, dict):
            return False
        norm = _normalize_closed_answers(payload, expected_keys)
        valid_count = 0
        for q, entry in norm.items():
            sel = (entry.get("selected") or "").strip().upper()
            if sel not in _VALID_MCQ_LETTERS:
                continue
            allowed = opts.get(q, "A-F")
            if allowed == "A-D" and sel in ("E", "F"):
                return False
            valid_count += 1
        return valid_count >= min_valid

    return _validate


def _closed_suspicion(
    closed_answers: dict[str, dict], closed_map: dict[str, str]
) -> list[str]:
    """Return question ids whose MCQ extraction is blank / out-of-range / anomalous.

    Used to decide whether a (free or paid) MCQ pass deserves a stronger retry
    instead of being silently graded with missing rows.
    """
    suspicious: list[str] = []
    letters: list[str] = []
    for q in closed_map:
        entry = closed_answers.get(q) or {}
        sel = (entry.get("selected") or "").strip().upper()
        letters.append(sel)
        if not sel:
            suspicious.append(q)
            continue
        allowed = closed_map.get(q, "A-F")
        if allowed == "A-D" and sel in ("E", "F"):
            suspicious.append(q)
    # Long identical-letter runs indicate a shifted / hallucinated column read.
    run = 1
    for i in range(1, len(letters)):
        if letters[i] and letters[i] == letters[i - 1]:
            run += 1
            if run >= 8:
                suspicious.extend(closed_map.keys())
                break
        else:
            run = 1
    return sorted(set(suspicious), key=lambda s: (len(s), s))


def _make_open_validator(open_labels: list[str]) -> Callable[[dict], bool]:
    """Build strict validator requiring at least one non-empty open answer."""
    if not open_labels:
        return lambda payload: isinstance(payload, dict)

    def _validate(payload: dict) -> bool:
        if not isinstance(payload, dict):
            return False
        norm = _normalize_open_answers(payload, open_labels)
        return any(str(entry.get("value") or "").strip() != "" for entry in norm.values())

    return _validate


def _make_full_sheet_validator(
    closed_map: dict[str, str], open_labels: list[str]
) -> Callable[[dict], bool]:
    """Build strict validator for single-call full-sheet OCR."""
    closed_ok_fn = _make_closed_validator(list(closed_map.keys()), closed_map)
    open_ok_fn = _make_open_validator(open_labels)

    def _validate(payload: dict) -> bool:
        if not isinstance(payload, dict):
            return False
        if not _is_valid_header_result(payload):
            return False
        if closed_map:
            return closed_ok_fn(payload)
        if open_labels:
            return open_ok_fn(payload)
        return True

    return _validate


def _is_empty_vision_content(raw_content: Any) -> bool:
    """Return True when Vision response text is genuinely empty or empty JSON ``{}``."""
    if raw_content is None:
        return True
    cleaned = _strip_code_fences(str(raw_content)).strip()
    return cleaned in ("", "{}")


def _format_closed_range_summary(closed_keys: list[str]) -> tuple[str, str]:
    """Return ``(range_label, last_q)`` for dynamic closed-MCQ OCR prompts."""
    if not closed_keys:
        return "", "1"
    numeric = sorted({int(q) for q in closed_keys if str(q).isdigit()})
    if numeric and len(numeric) == len(closed_keys):
        if numeric == list(range(numeric[0], numeric[-1] + 1)):
            return f"{numeric[0]}..{numeric[-1]}", str(numeric[-1])
        return ", ".join(str(n) for n in numeric), str(numeric[-1])
    return ", ".join(closed_keys), str(closed_keys[-1])


def _resolve_expected_for_ocr(
    sections: list[dict] | None,
    answer_key: dict | None,
    *,
    closed_questions: list[str] | None = None,
    open_questions: list[str] | None = None,
) -> tuple[list[str], dict[str, str], list[str]]:
    """Resolve exact expected closed/open questions, honoring explicit overrides."""
    default_specs, default_closed_map, default_open_labels = _describe_expected_questions(
        sections, answer_key
    )
    if closed_questions is not None:
        closed_map: dict[str, str] = {}
        for raw_q in closed_questions:
            qs = str(raw_q).strip()
            if qs:
                closed_map[qs] = default_closed_map.get(qs, "A-D")
        range_lbl, _ = _format_closed_range_summary(list(closed_map.keys()))
        opt_kinds = set(closed_map.values())
        opt_suffix = "options A-F" if "A-F" in opt_kinds else "options A-D"
        closed_specs = [f"{range_lbl} ({opt_suffix})"] if range_lbl else []
    else:
        closed_specs = default_specs
        closed_map = default_closed_map

    if open_questions is not None:
        open_labels = [str(q).strip() for q in open_questions if str(q).strip()]
    else:
        open_labels = default_open_labels

    return closed_specs, closed_map, open_labels


class OpenAICompatibleVisionOCR:
    """Calls an OpenAI-compatible ``/chat/completions`` endpoint with image input."""

    _RETRY_DELAYS: tuple[float, ...] = (2.0, 5.0, 10.0)
    _RETRYABLE_HTTP_CODES: frozenset[int] = frozenset({429, 503})

    def __init__(
        self,
        api_base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        fallback_base_url: str | None = None,
        fallback_api_key: str | None = None,
        fallback_model: str | None = None,
        paid_fallback_model: str | None = None,
        auto_free: bool | None = None,
        router: FreeVisionModelRouter | None = None,
    ):
        self.api_base_url = (api_base_url or settings.OCR_API_BASE_URL).rstrip("/")
        self.api_key = api_key if api_key is not None else settings.OCR_API_KEY
        self.model = model or settings.OCR_MODEL
        self.fallback_base_url = (
            fallback_base_url if fallback_base_url is not None else settings.OCR_FALLBACK_BASE_URL
        ).rstrip("/")
        self.fallback_api_key = (
            fallback_api_key if fallback_api_key is not None else settings.OCR_FALLBACK_API_KEY
        )
        self.fallback_model = (
            fallback_model if fallback_model is not None else settings.OCR_FALLBACK_MODEL
        )
        self.paid_fallback_model = (
            (
                paid_fallback_model
                if paid_fallback_model is not None
                else settings.OCR_PAID_FALLBACK_MODEL
            )
            or self.model
        ).strip()
        self._auto_free = auto_free
        self._router = router

    def _should_use_auto_free(self) -> bool:
        """Enable Auto Free-First routing on OpenRouter unless explicitly overridden."""
        if self._auto_free is not None:
            return bool(self._auto_free)
        return bool(
            settings.OCR_AUTO_FREE_ENABLED and is_openrouter_base_url(self.api_base_url)
        )

    async def extract_name_and_open_answers(
        self,
        name_crop_bytes: bytes,
        open_grid_bytes: bytes | None,
        open_labels: list[str],
    ) -> dict:
        """Extract student name from the name box and open answers from the grid."""
        # --- Name box -------------------------------------------------------
        name_b64 = base64.b64encode(name_crop_bytes).decode("ascii")
        name_prompt = (
            "Read the handwritten student full name in this image. "
            "Return ONLY strict JSON: {\"student_name\": \"...\", \"name_confidence\": 0.0-1.0}. "
            "If unreadable, use \"\" and confidence 0.0."
        )
        with _ocr_validator_scope(_is_valid_header_result):
            name_result = await self._vision_json(
                name_b64,
                name_prompt,
                {"student_name": "", "name_confidence": 0.0},
                max_tokens=256,
            )

        # --- Open answers grid ---------------------------------------------
        open_answers: dict[str, dict] = {}
        if open_grid_bytes is not None and open_labels:
            grid_b64 = base64.b64encode(open_grid_bytes).decode("ascii")
            labels_json = json.dumps(open_labels, ensure_ascii=False)
            grid_prompt = (
                "This image shows a 2-column grid of handwritten open-answer boxes. "
                f"The labels in order are: {labels_json}. "
                "Read each box's handwritten answer. Return ONLY strict JSON: "
                "{\"open_answers\": {\"36a\": {\"value\": \"...\", \"confidence\": 0.0-1.0}, ...}}. "
                "If a box is empty, use {\"value\": \"\", \"confidence\": 0.0}. "
                "If unreadable, use {\"value\": \"\", \"confidence\": 0.0}."
            )
            with _ocr_validator_scope(_make_open_validator(open_labels)):
                grid_result = await self._vision_json(
                    grid_b64, grid_prompt, {"open_answers": {}}, max_tokens=4096
                )
            raw_open = grid_result.get("open_answers", {}) or {}
            for label in open_labels:
                entry = raw_open.get(label, {}) or {}
                val = entry.get("value", "")
                conf = _safe_float(entry.get("confidence", 0.0) or 0.0)
                if val == "" or val is None:
                    open_answers[label] = {"value": "", "confidence": 0.0, "status": "blank"}
                elif conf < 0.75:
                    open_answers[label] = {
                        "value": str(val),
                        "confidence": conf,
                        "status": "low_confidence",
                    }
                else:
                    open_answers[label] = {
                        "value": str(val),
                        "confidence": conf,
                        "status": "filled",
                    }

        return {
            "student_name": str(name_result.get("student_name", "") or ""),
            "name_confidence": _safe_float(
                name_result.get("name_confidence", 0.0) or 0.0
            ),
            "open_answers": open_answers,
        }

    async def extract_header_variant_with_confidence(
        self, header_crop_bytes: bytes | None
    ) -> tuple[str | None, float]:
        """Lock 2: read tight cropped Variant header field with confidence."""
        if not header_crop_bytes:
            return None, 0.0
        crop_b64 = base64.b64encode(header_crop_bytes).decode("ascii")
        prompt = (
            "Read the exam variant number in this header crop (e.g. 'Variant: 1', 'Variant: 2', "
            "'1-variant', '2-variant'). "
            'Return ONLY strict JSON: {"variant": "1"|"2"|"3"|"4"|null, "confidence": 0.0-1.0}.'
        )
        with _ocr_validator_scope(_is_valid_header_variant_result):
            res = await self._vision_json(
                crop_b64,
                prompt,
                {"variant": None, "confidence": 0.0},
                mime_type="image/jpeg",
                max_tokens=256,
            )
        parsed = parse_variant_label(res.get("variant"))
        if parsed is None:
            return None, 0.0
        conf = _safe_float(res.get("confidence", 0.85), default=0.85)
        if conf <= 0.0:
            conf = 0.85
        return parsed, min(1.0, max(0.0, conf))

    async def extract_header_variant(
        self, header_crop_bytes: bytes | None
    ) -> str | None:
        """Read only the cropped header Variant badge (low-token crop-only OCR)."""
        variant, _ = await self.extract_header_variant_with_confidence(header_crop_bytes)
        return variant

    async def extract_external_bmb_split(
        self,
        image_bgr: np.ndarray,
        sections: list[dict],
        answer_key: dict,
        *,
        closed_questions: list[str] | None = None,
        open_questions: list[str] | None = None,
    ) -> dict:
        """Read an external BMB sheet via focused high-resolution region passes:

        1. Header crop (top 22%): Student Name + Variant (``1``/``2``).
        2. Closed MCQ crops (middle 20%–62%, Left + Right halves with overlap):
           high-res bubble reading matching the exam's exact closed range.
        3. Open-ended crop (bottom 55%–95%): executed ONLY when the exam
           actually has open-ended questions; completely skipped for closed-only
           exams (e.g. 30-question DTM or 35-question closed tests).
        """
        from app.services.omr_engine import crop_external_bmb_regions

        closed_specs, closed_map, open_labels = _resolve_expected_for_ocr(
            sections,
            answer_key,
            closed_questions=closed_questions,
            open_questions=open_questions,
        )
        regions = crop_external_bmb_regions(image_bgr)

        # --- Pass 1: Header crop (Name + Variant) ---------------------------
        header_bytes = regions.get("header") or b""
        header_res: dict[str, Any] = {
            "student_name": "",
            "name_confidence": 0.0,
            "variant": None,
            "variant_confidence": 0.0,
        }
        header_prompt = (
            "Read the top header of this Uzbek math exam answer sheet (BMB / Milliy Sertifikat). "
            "Extract the handwritten student full name (ISM VA FAMILIYA) and the exam variant "
            "number (e.g. 'Variant: 1', 'Variant: 2', '1-variant', '2-variant').\n"
            'Return ONLY strict JSON: {"student_name": "...", "name_confidence": 0.0-1.0, '
            '"variant": "1"|"2"|"3"|"4"|null, "variant_confidence": 0.0-1.0}. '
            'Use "" / null if not visible.'
        )
        if header_bytes:
            header_b64 = base64.b64encode(header_bytes).decode("ascii")
            with _ocr_validator_scope(_is_valid_header_result):
                header_res = await self._vision_json(
                    header_b64,
                    header_prompt,
                    header_res,
                    mime_type="image/jpeg",
                    max_tokens=256,
                )

        # Fallback retry if student_name is empty (e.g., unusual top desk margin)
        if not str(header_res.get("student_name") or "").strip() and image_bgr is not None:
            from app.services.omr_engine import crop_external_header_variant

            wider_bytes = crop_external_header_variant(image_bgr, top_ratio=0.46)
            if wider_bytes:
                wider_b64 = base64.b64encode(wider_bytes).decode("ascii")
                with _ocr_validator_scope(_is_valid_header_result):
                    retry_res = await self._vision_json(
                        wider_b64,
                        header_prompt,
                        dict(header_res),
                        mime_type="image/jpeg",
                        max_tokens=256,
                    )
                if str(retry_res.get("student_name") or "").strip():
                    header_res["student_name"] = retry_res["student_name"]
                    header_res["name_confidence"] = retry_res.get("name_confidence", 0.8)
                if not parse_variant_label(header_res.get("variant")) and parse_variant_label(
                    retry_res.get("variant")
                ):
                    header_res["variant"] = retry_res["variant"]
                    header_res["variant_confidence"] = retry_res.get("variant_confidence", 0.8)

        # --- Pass 2: Closed MCQ Left + Right high-res halves ----------------
        mcq_res: dict[str, Any] = {}
        if closed_map and regions.get("mcq_left") and regions.get("mcq_right"):
            left_b64 = base64.b64encode(regions["mcq_left"]).decode("ascii")
            right_b64 = base64.b64encode(regions["mcq_right"]).decode("ascii")
            closed_keys = list(closed_map.keys())
            range_lbl, last_q = _format_closed_range_summary(closed_keys)
            closed_desc = ", ".join(closed_specs) if closed_specs else range_lbl
            last_opt = "F" if closed_map.get(last_q) == "A-F" else "D"
            mcq_prompt = (
                "You are reading the closed multiple-choice bubble section of a math exam answer sheet.\n"
                "Image 1 is the LEFT half and Image 2 is the RIGHT half (with slight overlap in the middle).\n"
                f"Expected closed questions ({len(closed_keys)} total): {closed_desc}.\n"
                f"Read ONLY questions {range_lbl}; do NOT output extra questions outside this range.\n"
                "Inspect each numbered row carefully and identify the single filled/shaded bubble letter "
                "(A-D or A-F). If a row appears in both halves, trust the clearer view. "
                'If a row has no bubble filled, use "".\n'
                "Return ONLY compact flat JSON mapping each question number to its letter: "
                f'{{"1":"A","2":"B",...,"{last_q}":"{last_opt}"}}.'
            )
            with _ocr_validator_scope(_make_closed_validator(closed_keys, closed_map)):
                mcq_res = await self._vision_json_multi(
                    images_b64=[left_b64, right_b64],
                    prompt=mcq_prompt,
                    fallback={},
                    max_tokens=4096,
                )

            # Accuracy-first escalation: if the served model left whole rows
            # blank / out-of-range (weak free model or a bad crop), retry the MCQ
            # band once on the strong paid model with light reasoning before
            # silently grading missing rows.
            preliminary = _normalize_closed_answers(mcq_res, closed_map)
            suspicious = _closed_suspicion(preliminary, closed_map)
            if len(suspicious) >= max(3, int(len(closed_map) * 0.2)):
                logger.warning(
                    "MCQ pass suspicious on %d/%d questions; escalating to paid model",
                    len(suspicious),
                    len(closed_map),
                )
                try:
                    with _ocr_reasoning_effort_scope("low"):
                        retry_res = await self._post_vision_multi(
                            base_url=self.api_base_url,
                            api_key=self.api_key,
                            model=self.paid_fallback_model,
                            images_b64=[left_b64, right_b64],
                            prompt=mcq_prompt,
                            fallback={},
                            max_tokens=4096,
                            timeout=float(settings.OCR_TIMEOUT_SECONDS),
                            disable_reasoning=True,
                            strict_json=True,
                        )
                    retry_norm = _normalize_closed_answers(retry_res, closed_map)
                    if len(_closed_suspicion(retry_norm, closed_map)) < len(suspicious):
                        mcq_res = retry_res
                except Exception as exc:  # noqa: BLE001
                    logger.warning("MCQ paid escalation retry failed: %s", exc)

        # --- Pass 3: Open-ended crop (SKIP completely when exam has no open Qs) ---
        open_res: dict[str, Any] = {}
        if open_labels and regions.get("open"):
            open_b64 = base64.b64encode(regions["open"]).decode("ascii")
            open_desc = json.dumps(open_labels, ensure_ascii=False)
            open_prompt = (
                "You are reading the handwritten open-ended math answers table "
                "(OCHIQ TURDAGI TOPSHIRIQLAR) of an Uzbek math exam sheet. "
                "Ignore any multiple-choice bubble rows above the open-ended table.\n"
                f"Expected open question labels: {open_desc}.\n"
                "Read each handwritten math answer faithfully, preserving exact mathematical notation:\n"
                "- Intervals with semicolons and exact brackets: [1; 3), (0; 5], [-1; 4), (-oo; 2]\n"
                "- Sets: {2; -3}, fractions: 1/2, roots: 2√2, minus signs, decimals.\n"
                'If a box is empty, use {"value": "", "confidence": 0.0}.\n'
                'Return ONLY strict JSON: {"open_answers": {"36a": {"value": "...", "confidence": 0.0-1.0}, ...}}.'
            )
            with _ocr_validator_scope(_make_open_validator(open_labels)):
                open_res = await self._vision_json(
                    open_b64,
                    open_prompt,
                    {"open_answers": {}},
                    mime_type="image/jpeg",
                    max_tokens=4096,
                )

        # --- Normalize & merge ----------------------------------------------
        closed_answers = _normalize_closed_answers(mcq_res, closed_map)
        open_answers = _normalize_open_answers(open_res, open_labels) if open_labels else {}

        parsed_variant = parse_variant_label(header_res.get("variant"))
        raw_v_conf = header_res.get("variant_confidence")
        v_conf = (
            _safe_float(raw_v_conf, default=0.85)
            if raw_v_conf is not None
            else (0.85 if parsed_variant is not None else 0.0)
        )
        return {
            "student_name": str(header_res.get("student_name", "") or ""),
            "name_confidence": _safe_float(
                header_res.get("name_confidence", 0.0) or 0.0
            ),
            "variant": parsed_variant,
            "variant_confidence": v_conf,
            "closed_answers": closed_answers,
            "open_answers": open_answers,
        }

    async def extract_full_sheet(
        self,
        image_bytes: bytes,
        sections: list[dict],
        answer_key: dict,
        *,
        closed_questions: list[str] | None = None,
        open_questions: list[str] | None = None,
    ) -> dict:
        """Read an external/BMB answer sheet photo via Vision AI.

        Automatically splits full-page images (>= 400x300 px) into focused
        high-resolution crops (Header, Left+Right Closed MCQ, and Open-Ended
        ONLY when the exam has open questions); tiny test canvases fall back
        to a single call.
        """
        nparr = np.frombuffer(image_bytes, np.uint8) if image_bytes else np.array([], np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR) if nparr.size > 0 else None
        if img_bgr is not None and img_bgr.shape[0] >= 400 and img_bgr.shape[1] >= 300:
            return await self.extract_external_bmb_split(
                img_bgr,
                sections,
                answer_key,
                closed_questions=closed_questions,
                open_questions=open_questions,
            )

        closed_specs, closed_map, open_labels = _resolve_expected_for_ocr(
            sections,
            answer_key,
            closed_questions=closed_questions,
            open_questions=open_questions,
        )
        img_b64 = _prepare_high_detail_jpeg_b64(image_bytes)

        closed_desc = ", ".join(closed_specs) if closed_specs else "none"
        open_desc = json.dumps(open_labels, ensure_ascii=False) if open_labels else "[]"
        prompt = (
            "You are reading a photographed math exam answer sheet (e.g., BMB / Abiturient / "
            "Milliy Sertifikat sheet). Extract the student's full name, the exam variant number "
            "(if printed or marked in the header, e.g. 'Variant: 1', 'Variant: 2', '1-variant', "
            "'2-variant'), all closed (multiple-choice) bubble answers, and all written open answers.\n"
            f"Expected closed questions: {closed_desc}.\n"
            f"Expected open question labels: {open_desc}.\n"
            "Return ONLY strict JSON in this exact schema:\n"
            '{"student_name": "...", "name_confidence": 0.0-1.0, '
            '"variant": "1"|"2"|"3"|"4"|null, '
            '"closed_answers": {"1": {"selected": "A"|"B"|...|null, "confidence": 0.0-1.0}}, '
            '"open_answers": {"21": {"value": "...", "confidence": 0.0-1.0}}}.\n'
            "Use null if variant is not visible on the sheet. "
            "Use null/empty string and confidence 0.0 for blank questions."
        )
        fallback = {
            "student_name": "",
            "name_confidence": 0.0,
            "variant": None,
            "closed_answers": {},
            "open_answers": {},
        }
        with _ocr_validator_scope(_make_full_sheet_validator(closed_map, open_labels)):
            raw = await self._vision_json(
                img_b64,
                prompt,
                fallback,
                mime_type="image/jpeg",
                max_tokens=4096,
            )

        closed_answers = _normalize_closed_answers(raw, closed_map)
        open_answers = _normalize_open_answers(raw, open_labels)

        parsed_variant = parse_variant_label(raw.get("variant"))
        raw_v_conf = raw.get("variant_confidence")
        v_conf = (
            _safe_float(raw_v_conf, default=0.85)
            if raw_v_conf is not None
            else (0.85 if parsed_variant is not None else 0.0)
        )
        return {
            "student_name": str(raw.get("student_name", "") or ""),
            "name_confidence": _safe_float(raw.get("name_confidence", 0.0) or 0.0),
            "variant": parsed_variant,
            "variant_confidence": v_conf,
            "closed_answers": closed_answers,
            "open_answers": open_answers,
        }

    # -----------------------------------------------------------------------
    # Region-cropped Vision OCR with ink-presence check
    # -----------------------------------------------------------------------

    @staticmethod
    def _has_ink(gray_crop: np.ndarray, threshold: float = 0.008) -> bool:
        """Check if a crop contains any handwriting (ink).
        
        Args:
            gray_crop: Grayscale crop of an open-answer box
            threshold: Minimum dark pixel ratio (0.8% default)
        
        Returns True if the crop contains sufficient dark pixels (ink).
        """
        if gray_crop.size == 0:
            return False
        # Normalize to 0-255 if needed
        if gray_crop.dtype != np.uint8:
            gray_crop = cv2.normalize(gray_crop, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        # Count dark pixels (ink) - threshold at 160 for "dark"
        dark_pixels = int((gray_crop < 160).sum())
        total_pixels = gray_crop.size
        dark_ratio = dark_pixels / total_pixels if total_pixels > 0 else 0.0
        return dark_ratio >= threshold

    def _prepare_crop_batches(
        self,
        open_grid_bytes: bytes,
        open_labels: list[str],
        max_batch_size: int = 4,
    ) -> list[dict]:
        """Decode open grid PNG, split into individual crops, and batch them.
        
        Returns list of batches, each containing:
        - crops_b64: list of base64-encoded crop images
        - labels: corresponding labels for each crop
        """
        nparr = np.frombuffer(open_grid_bytes, np.uint8)
        grid_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if grid_img is None:
            return []

        n_labels = len(open_labels)
        if n_labels == 0:
            return []

        # Grid layout constants (must match crop_handwriting_regions).
        n_cols = 2
        box_w, box_h = 130, 46
        col_gap, row_gap, label_h = 24, 18, 26
        inset = 4  # skip the drawn 1px box border

        batch_size = max(1, int(max_batch_size))
        batches: list[dict] = []
        for batch_start in range(0, n_labels, batch_size):
            batch_labels = open_labels[batch_start : batch_start + batch_size]
            crops_b64: list[str] = []
            crops_bgr: list[np.ndarray | None] = []

            for idx in range(len(batch_labels)):
                global_idx = batch_start + idx
                row, col = divmod(global_idx, n_cols)

                gx = 30 + col * (box_w + col_gap)
                gy = 30 + row * (label_h + box_h + row_gap) + label_h
                x1, y1 = gx + inset, gy + inset
                x2 = min(gx + box_w - inset, grid_img.shape[1])
                y2 = min(gy + box_h - inset, grid_img.shape[0])

                crop_b64 = ""
                kept_bgr: np.ndarray | None = None
                if y2 > y1 and x2 > x1:
                    crop = grid_img[y1:y2, x1:x2]
                    gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                    if self._has_ink(gray_crop):
                        ok, buf = cv2.imencode(
                            ".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90]
                        )
                        if ok:
                            crop_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                            kept_bgr = crop.copy()
                crops_b64.append(crop_b64)
                crops_bgr.append(kept_bgr)

            batches.append(
                {"crops_b64": crops_b64, "crops_bgr": crops_bgr, "labels": batch_labels}
            )

        return batches

    async def extract_open_answers_batched(
        self,
        open_grid_bytes: bytes,
        open_labels: list[str],
        max_batch_size: int = 4,
    ) -> dict:
        """Extract open answers using batched region-cropped Vision OCR with ink check.

        Includes a **second-pass 2x upscaled + sharpened zoom retry** for any
        ink-positive cell where first-pass confidence is ``< 0.75`` (or blank).
        """
        from app.services.omr_engine import upscale_and_sharpen_crop

        batches = self._prepare_crop_batches(
            open_grid_bytes, open_labels, max_batch_size=max_batch_size
        )
        all_answers: dict[str, dict] = {}
        inked_crops_by_label: dict[str, np.ndarray] = {}

        for batch in batches:
            crops_b64 = batch["crops_b64"]
            crops_bgr = batch.get("crops_bgr") or [None] * len(crops_b64)
            labels = batch["labels"]

            for c_bgr, lbl in zip(crops_bgr, labels, strict=False):
                if c_bgr is not None:
                    inked_crops_by_label[lbl] = c_bgr

            # Skip crops with no ink; never ask Vision about empty boxes.
            valid_crops = [(c, lbl) for c, lbl in zip(crops_b64, labels, strict=False) if c]
            if not valid_crops:
                for label in labels:
                    all_answers[label] = {
                        "value": "",
                        "confidence": 0.0,
                        "status": "blank",
                    }
                continue

            # Build multi-image prompt for the batch. The label order matches
            # the order in which crop images are attached below.
            prompt = (
                "Read the handwritten answers in these math exam answer boxes. "
                "Return ONLY strict JSON:\n"
                '{"open_answers": {"36a": {"value": "...", "confidence": 0.0-1.0}, ...}}.\n'
                'If a box is empty, use {"value": "", "confidence": 0.0}.\n'
                'If unreadable, use {"value": "", "confidence": 0.0}.\n'
                f"Labels in order: {json.dumps([lbl for _, lbl in valid_crops])}."
            )

            try:
                with _ocr_validator_scope(_make_open_validator([lbl for _, lbl in valid_crops])):
                    result = await self._vision_json_multi(
                        images_b64=[c for c, _ in valid_crops],
                        prompt=prompt,
                        fallback={"open_answers": {}},
                        max_tokens=4096,
                    )
                raw_open = result.get("open_answers", {}) or {}
                for label in labels:
                    entry = raw_open.get(label, {}) or {}
                    val = entry.get("value", "")
                    conf = _safe_float(entry.get("confidence", 0.0) or 0.0)
                    val_str = "" if val is None else str(val).strip()
                    if val_str == "":
                        all_answers[label] = {"value": "", "confidence": 0.0, "status": "blank"}
                    elif conf < 0.75:
                        all_answers[label] = {
                            "value": val_str,
                            "confidence": conf,
                            "status": "low_confidence",
                        }
                    else:
                        all_answers[label] = {
                            "value": val_str,
                            "confidence": conf,
                            "status": "filled",
                        }
            except Exception as exc:  # noqa: BLE001
                logger.warning("Batched OCR failed for labels %s: %s", labels, exc)
                for label in labels:
                    if label not in all_answers:
                        all_answers[label] = {"value": "", "confidence": 0.0, "status": "blank"}

        # --- Second-pass 2x zoom + sharpen retry for low-confidence inked cells ---
        retry_items: list[tuple[str, str]] = []
        for lbl, crop_bgr in inked_crops_by_label.items():
            first = all_answers.get(lbl, {})
            first_conf = _safe_float(first.get("confidence", 0.0) or 0.0)
            if first_conf < 0.75:
                zoom_bytes = upscale_and_sharpen_crop(crop_bgr, scale=2)
                if zoom_bytes:
                    retry_items.append(
                        (lbl, base64.b64encode(zoom_bytes).decode("ascii"))
                    )

        batch_size = max(1, int(max_batch_size))
        for start in range(0, len(retry_items), batch_size):
            chunk = retry_items[start : start + batch_size]
            chunk_labels = [lbl for lbl, _ in chunk]
            retry_prompt = (
                "These are 2x zoomed, sharpened math exam answer boxes that were hard to read on "
                "the first pass. Carefully read every digit, fraction, sign, root, or expression. "
                "Return ONLY strict JSON:\n"
                '{"open_answers": {"36a": {"value": "...", "confidence": 0.0-1.0}, ...}}.\n'
                f"Labels in order: {json.dumps(chunk_labels)}."
            )
            try:
                with _ocr_validator_scope(_make_open_validator(chunk_labels)):
                    retry_res = await self._vision_json_multi(
                        images_b64=[b64 for _, b64 in chunk],
                        prompt=retry_prompt,
                        fallback={"open_answers": {}},
                        max_tokens=2048,
                    )
                raw_retry = retry_res.get("open_answers", {}) or {}
                for lbl in chunk_labels:
                    entry = raw_retry.get(lbl, {}) or {}
                    val = entry.get("value", "")
                    conf = _safe_float(entry.get("confidence", 0.0) or 0.0)
                    val_str = "" if val is None else str(val).strip()
                    if not val_str:
                        continue
                    prev = all_answers.get(lbl, {})
                    prev_conf = _safe_float(prev.get("confidence", 0.0) or 0.0)
                    prev_val = str(prev.get("value", "") or "").strip()
                    if conf >= prev_conf or not prev_val:
                        all_answers[lbl] = {
                            "value": val_str,
                            "confidence": conf,
                            "status": "filled" if conf >= 0.75 else "low_confidence",
                        }
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Second-pass zoom OCR failed for labels %s: %s", chunk_labels, exc
                )

        return {"open_answers": all_answers}

    async def _post_vision_multi(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        images_b64: list[str],
        prompt: str,
        fallback: dict,
        max_tokens: int = 4096,
        timeout: float | None = None,
        disable_reasoning: bool = False,
        strict_json: bool = False,
    ) -> dict:
        """POST a multi-image Vision request to one OpenAI-compatible endpoint."""
        url = f"{base_url.rstrip('/')}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for img_b64 in images_b64:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"},
                }
            )

        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "response_format": {"type": "json_object"},
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        if disable_reasoning:
            payload["reasoning"] = _reasoning_payload()

        req_timeout = (
            float(timeout) if timeout is not None else float(settings.OCR_TIMEOUT_SECONDS)
        )
        async with httpx.AsyncClient(timeout=req_timeout) as client:
            resp = await _post_chat_with_compat(client, url, headers, payload)
        resp.raise_for_status()
        data = resp.json()
        message_content = data["choices"][0]["message"]["content"]
        if _is_empty_vision_content(message_content):
            raise _EmptyOCRResponseError("Vision OCR returned empty JSON response")
        if strict_json:
            return _parse_json_strict(message_content)
        return _parse_json_safe(message_content, fallback)

    async def _call_auto_free_then_paid(
        self,
        call_fn: Callable[[str, str, str, float, bool, bool], Coroutine[Any, Any, dict]],
        fallback: dict,
        *,
        label: str = "Vision OCR",
        validator: Callable[[dict], bool] | None = None,
    ) -> dict:
        """Try top healthy free OpenRouter vision models sequentially; call paid
        DeepSeek fallback ONLY if every free model fails or yields poor/empty JSON."""
        router = self._router or get_free_model_router()
        candidates = await router.get_candidates(limit=settings.OCR_FREE_MAX_CANDIDATES)
        last_exc: Exception | None = None

        for model_id in candidates:
            t0 = time.perf_counter()
            try:
                result = await call_fn(
                    self.api_base_url,
                    self.api_key,
                    model_id,
                    float(settings.OCR_FREE_TIMEOUT_SEC),
                    True,  # reasoning: {"effort": "none"} (retried once without on 400/422)
                    True,  # strict JSON validation
                )
                if validator is not None and not validator(result):
                    raise _InvalidOCRQualityError(
                        f"Low-quality or empty OCR output from {model_id}"
                    )
                latency_ms = int((time.perf_counter() - t0) * 1000)
                router.record_success(model_id, latency_ms)
                logger.info(
                    "OCR ok model=%s tier=free latency=%dms",
                    model_id,
                    latency_ms,
                )
                return result
            except Exception as exc:  # noqa: BLE001
                latency_ms = int((time.perf_counter() - t0) * 1000)
                status_code = (
                    exc.response.status_code
                    if isinstance(exc, httpx.HTTPStatusError)
                    else None
                )
                reason = self._format_ocr_error(exc)
                # Put timed-out models on a longer initial cooldown (180s) so a hung
                # reasoning model does not repeatedly stall multi-sheet batches.
                min_cd = 180.0 if isinstance(exc, httpx.TimeoutException) else 0.0
                cooldown = router.record_failure(
                    model_id,
                    status_code=status_code,
                    reason=reason,
                    min_cooldown_sec=min_cd,
                )
                logger.warning(
                    "OCR free model failed model=%s tier=free reason=%s cooldown=%.0fs latency=%dms",
                    model_id,
                    reason,
                    cooldown,
                    latency_ms,
                )
                last_exc = exc

        # Strict last-resort paid fallback (DeepSeek / OCR_PAID_FALLBACK_MODEL)
        paid_model = self.paid_fallback_model
        t0 = time.perf_counter()
        try:
            result = await call_fn(
                self.api_base_url,
                self.api_key,
                paid_model,
                float(settings.OCR_TIMEOUT_SECONDS),
                True,  # reasoning: {"effort": "none"} (retried once without on 400/422)
                False,
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            logger.info(
                "OCR ok model=%s tier=paid_fallback latency=%dms",
                paid_model,
                latency_ms,
            )
            return result
        except Exception as paid_exc:  # noqa: BLE001
            paid_msg = self._format_ocr_error(paid_exc)
            logger.error(
                "Paid fallback %s failed (%s, model=%s): %s",
                label,
                self.api_base_url,
                paid_model,
                paid_msg,
            )
            has_explicit_fb = bool(
                self.fallback_base_url or self.fallback_model or self.fallback_api_key
            )
            if has_explicit_fb:
                fb_url = self.fallback_base_url or self.api_base_url
                fb_key = self.fallback_api_key or self.api_key
                fb_model = self.fallback_model or paid_model
                t1 = time.perf_counter()
                try:
                    fb_res = await call_fn(
                        fb_url,
                        fb_key,
                        fb_model,
                        float(settings.OCR_TIMEOUT_SECONDS),
                        True,  # reasoning: {"effort": "none"} (retried once without on 400/422)
                        False,
                    )
                    latency_ms = int((time.perf_counter() - t1) * 1000)
                    logger.info(
                        "OCR ok model=%s tier=paid_fallback latency=%dms",
                        fb_model,
                        latency_ms,
                    )
                    return fb_res
                except Exception as fb_exc:
                    fb_msg = self._format_ocr_error(fb_exc)
                    logger.error(
                        "Explicit fallback %s failed (%s, model=%s): %s",
                        label,
                        fb_url,
                        fb_model,
                        fb_msg,
                    )
                    raise RuntimeError(fb_msg) from fb_exc

            if isinstance(paid_exc, _EmptyOCRResponseError):
                return dict(fallback)
            raise RuntimeError(paid_msg) from (paid_exc or last_exc)

    @classmethod
    def _is_retryable_ocr_error(cls, exc: Exception) -> bool:
        if isinstance(exc, _EmptyOCRResponseError):
            return True
        if isinstance(exc, httpx.HTTPStatusError):
            return exc.response.status_code in cls._RETRYABLE_HTTP_CODES
        return False

    async def _call_with_backoff_and_fallback(
        self,
        call_fn: Callable[[str, str, str], Coroutine[Any, Any, dict]],
        fallback: dict,
        *,
        label: str = "Vision OCR",
    ) -> dict:
        """Execute a Vision API call with primary -> fallback failover and polite
        exponential backoff (2s -> 5s -> 10s) on HTTP 429 / 503 / empty JSON."""
        has_fallback = bool(
            self.fallback_base_url or self.fallback_model or self.fallback_api_key
        )
        max_attempts = len(self._RETRY_DELAYS) + 1

        for attempt in range(max_attempts):
            try:
                return await call_fn(self.api_base_url, self.api_key, self.model)
            except Exception as primary_exc:  # noqa: BLE001
                primary_msg = self._format_ocr_error(primary_exc)
                logger.error(
                    "Primary %s failed (%s, model=%s, attempt %d/%d): %s",
                    label,
                    self.api_base_url,
                    self.model,
                    attempt + 1,
                    max_attempts,
                    primary_msg,
                )
                last_exc: Exception = primary_exc
                last_msg = primary_msg

                if has_fallback:
                    fb_url = self.fallback_base_url or self.api_base_url
                    fb_key = self.fallback_api_key or self.api_key
                    fb_model = self.fallback_model or self.model
                    logger.warning(
                        "Retrying %s with fallback endpoint (%s, model=%s)",
                        label,
                        fb_url,
                        fb_model,
                    )
                    try:
                        return await call_fn(fb_url, fb_key, fb_model)
                    except Exception as fb_exc:  # noqa: BLE001
                        fb_msg = self._format_ocr_error(fb_exc)
                        logger.error(
                            "Fallback %s failed (%s, model=%s): %s",
                            label,
                            fb_url,
                            fb_model,
                            fb_msg,
                        )
                        last_exc = fb_exc
                        last_msg = fb_msg

                if self._is_retryable_ocr_error(last_exc) and attempt < len(self._RETRY_DELAYS):
                    delay = self._RETRY_DELAYS[attempt]
                    logger.warning(
                        "%s retryable failure (%s); backing off %.1fs before retry %d/%d",
                        label,
                        last_msg,
                        delay,
                        attempt + 2,
                        max_attempts,
                    )
                    await asyncio.sleep(delay)
                    continue

                if isinstance(last_exc, _EmptyOCRResponseError):
                    return dict(fallback)
                raise RuntimeError(last_msg) from last_exc

        return dict(fallback)

    async def _vision_json_multi(
        self,
        images_b64: list[str],
        prompt: str,
        fallback: dict,
        max_tokens: int = 4096,
    ) -> dict:
        """Multi-image Vision call with Auto Free-First routing (or legacy fallback)."""
        if self._should_use_auto_free():
            active_validator = _ocr_validator_ctx.get()
            return await self._call_auto_free_then_paid(
                lambda base_url, api_key, model, timeout, disable_reasoning, strict_json: (
                    self._post_vision_multi(
                        base_url=base_url,
                        api_key=api_key,
                        model=model,
                        images_b64=images_b64,
                        prompt=prompt,
                        fallback=fallback,
                        max_tokens=max_tokens,
                        timeout=timeout,
                        disable_reasoning=disable_reasoning,
                        strict_json=strict_json,
                    )
                ),
                fallback,
                label="multi-image Vision OCR",
                validator=active_validator,
            )

        return await self._call_with_backoff_and_fallback(
            lambda base_url, api_key, model: self._post_vision_multi(
                base_url=base_url,
                api_key=api_key,
                model=model,
                images_b64=images_b64,
                prompt=prompt,
                fallback=fallback,
                max_tokens=max_tokens,
            ),
            fallback,
            label="multi-image Vision OCR",
        )


    async def _post_vision(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        image_b64: str,
        prompt: str,
        mime_type: str,
        max_tokens: int,
        fallback: dict | None = None,
        timeout: float | None = None,
        disable_reasoning: bool = False,
        strict_json: bool = False,
    ) -> dict:
        url = f"{base_url.rstrip('/')}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime_type};base64,{image_b64}"
                            },
                        },
                    ],
                }
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        if disable_reasoning:
            payload["reasoning"] = _reasoning_payload()

        req_timeout = (
            float(timeout) if timeout is not None else float(settings.OCR_TIMEOUT_SECONDS)
        )
        async with httpx.AsyncClient(timeout=req_timeout) as client:
            resp = await _post_chat_with_compat(client, url, headers, payload)
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        if _is_empty_vision_content(content):
            raise _EmptyOCRResponseError("Vision OCR returned empty JSON response")
        if strict_json:
            return _parse_json_strict(content)
        return _parse_json_safe(content, fallback or {})

    @staticmethod
    def _format_ocr_error(exc: Exception) -> str:
        if isinstance(exc, httpx.HTTPStatusError):
            code = exc.response.status_code
            body = ""
            try:
                body = (exc.response.text or "").strip().replace("\n", " ")[:160]
            except Exception:  # noqa: BLE001
                body = ""
            detail = f": {body}" if body else ""
            return f"Vision OCR xatosi (HTTP {code}){detail}"
        if isinstance(exc, httpx.RequestError):
            return f"Vision OCR tarmoq xatosi: {exc}"
        if isinstance(exc, (json.JSONDecodeError, KeyError, IndexError, TypeError, ValueError)):
            return f"Vision OCR javobini o'qib bo'lmadi: {exc}"
        return f"Vision OCR xatosi: {exc}"

    async def _vision_json(
        self,
        image_b64: str,
        prompt: str,
        fallback: dict,
        *,
        mime_type: str = "image/png",
        max_tokens: int = 512,
    ) -> dict:
        """Send one image + prompt using Auto Free-First routing (or legacy fallback)."""
        if self._should_use_auto_free():
            active_validator = _ocr_validator_ctx.get()
            return await self._call_auto_free_then_paid(
                lambda base_url, api_key, model, timeout, disable_reasoning, strict_json: (
                    self._post_vision(
                        base_url=base_url,
                        api_key=api_key,
                        model=model,
                        image_b64=image_b64,
                        prompt=prompt,
                        mime_type=mime_type,
                        max_tokens=max_tokens,
                        fallback=fallback,
                        timeout=timeout,
                        disable_reasoning=disable_reasoning,
                        strict_json=strict_json,
                    )
                ),
                fallback,
                label="Vision OCR",
                validator=active_validator,
            )

        return await self._call_with_backoff_and_fallback(
            lambda base_url, api_key, model: self._post_vision(
                base_url=base_url,
                api_key=api_key,
                model=model,
                image_b64=image_b64,
                prompt=prompt,
                mime_type=mime_type,
                max_tokens=max_tokens,
                fallback=fallback,
            ),
            fallback,
            label="Vision OCR",
        )


# ---------------------------------------------------------------------------
# Mock provider (offline / dev / tests)
# ---------------------------------------------------------------------------


class MockOCRProvider:
    """Deterministic stub used when ``OCR_MODE=mock``. No network calls."""

    def __init__(
        self,
        default_name: str = "Mock O'quvchi",
        default_variant: str | None = None,
    ):
        self.default_name = default_name
        self.default_variant = parse_variant_label(default_variant)

    async def extract_name_and_open_answers(
        self,
        name_crop_bytes: bytes,
        open_grid_bytes: bytes | None,
        open_labels: list[str],
    ) -> dict:
        """Return plausible mock data without touching the network."""
        open_answers: dict[str, dict] = {}
        if open_grid_bytes is not None:
            for label in open_labels:
                open_answers[label] = {
                    "value": "",
                    "confidence": 0.0,
                    "status": "blank",
                }
        return {
            "student_name": self.default_name,
            "name_confidence": 0.99,
            "open_answers": open_answers,
        }

    async def extract_header_variant(
        self, header_crop_bytes: bytes | None
    ) -> str | None:
        return self.default_variant

    async def extract_header_variant_with_confidence(
        self, header_crop_bytes: bytes | None
    ) -> tuple[str | None, float]:
        return (self.default_variant, 0.99 if self.default_variant else 0.0)

    async def extract_full_sheet(
        self,
        image_bytes: bytes,
        sections: list[dict],
        answer_key: dict,
        *,
        closed_questions: list[str] | None = None,
        open_questions: list[str] | None = None,
    ) -> dict:
        """Deterministic offline stub for non-ArUco full-sheet scanning."""
        _, closed_map, open_labels = _resolve_expected_for_ocr(
            sections,
            answer_key,
            closed_questions=closed_questions,
            open_questions=open_questions,
        )
        closed_answers = {
            q: {"selected": "A", "confidence": 0.95} for q in closed_map
        }
        open_answers = {
            label: {"value": "", "confidence": 0.0} for label in open_labels
        }
        return {
            "student_name": self.default_name,
            "name_confidence": 0.99,
            "variant": self.default_variant,
            "closed_answers": closed_answers,
            "open_answers": open_answers,
        }


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def get_ocr_provider() -> OCRProvider:
    """Factory: returns the provider selected by ``settings.OCR_MODE``."""
    if settings.OCR_MODE == "real":
        return OpenAICompatibleVisionOCR()
    return MockOCRProvider()
