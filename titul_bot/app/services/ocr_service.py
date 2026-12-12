"""Phase 3 — Vision OCR client for student name + open-answer handwriting crops.

Defines an ``OCRProvider`` protocol and two implementations:

* ``OpenAICompatibleVisionOCR`` — calls ``{OCR_API_BASE_URL}/chat/completions``
  via ``httpx.AsyncClient`` (real API, selected when ``OCR_MODE=real``).
* ``MockOCRProvider`` — deterministic offline stub (selected when
  ``OCR_MODE=mock``, the default for dev/tests).
"""

from __future__ import annotations

import base64
import json
import logging
import re
from typing import Any, Protocol, runtime_checkable

import cv2
import httpx
import numpy as np

from app.config import settings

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


def _parse_json_safe(text: str, fallback: dict) -> dict:
    """Safely parse JSON with fallback, handling markdown fences and LaTeX backslashes.

    Fixes common Vision OCR output issues:
    - Strips markdown code fences (```json ... ```)
    - Fixes unescaped LaTeX backslashes (\\sqrt -> \\sqrt, \\frac -> \\frac)
    - Extracts outermost JSON object if extra text is present
    - Returns ``fallback`` when the payload is not a JSON object
    """
    text = _strip_code_fences(text)

    # Fix unescaped LaTeX backslashes: a single backslash before a letter
    # (e.g. ``\sqrt``, ``\frac``) is invalid JSON. Escape bare ones only, so
    # already-escaped sequences (``\\sqrt``) are left intact.
    text = re.sub(r"(?<!\\)\\(?=[a-zA-Z])", r"\\\\", text)

    # Try to extract the outermost JSON object
    first_brace = text.find('{')
    last_brace = text.rfind('}')
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        text = text[first_brace:last_brace+1]

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        # Try to fix common JSON issues and retry
        try:
            fixed = re.sub(r',\s*}', '}', text)
            fixed = re.sub(r',\s*]', ']', fixed)
            parsed = json.loads(fixed)
        except json.JSONDecodeError:
            logger.warning("Failed to parse OCR JSON, using fallback: %s", text[:200])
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



# ---------------------------------------------------------------------------
# Helpers for full-sheet OCR & grader input conversion
# ---------------------------------------------------------------------------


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
        for q in (ak.get("closed") or {}).keys():
            qs = str(q)
            if qs not in closed_map:
                closed_map[qs] = "A-F"
        for q in (ak.get("open") or {}).keys():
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
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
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


class OpenAICompatibleVisionOCR:
    """Calls an OpenAI-compatible ``/chat/completions`` endpoint with image input."""

    def __init__(
        self,
        api_base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        fallback_base_url: str | None = None,
        fallback_api_key: str | None = None,
        fallback_model: str | None = None,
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
        name_result = await self._vision_json(
            name_b64, name_prompt, {"student_name": "", "name_confidence": 0.0}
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
            grid_result = await self._vision_json(
                grid_b64, grid_prompt, {"open_answers": {}}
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

    async def extract_full_sheet(
        self,
        image_bytes: bytes,
        sections: list[dict],
        answer_key: dict,
    ) -> dict:
        """Read an entire external/BMB answer sheet photo via Vision AI."""
        closed_specs, closed_map, open_labels = _describe_expected_questions(
            sections, answer_key
        )
        img_b64 = _prepare_high_detail_jpeg_b64(image_bytes)

        closed_desc = ", ".join(closed_specs) if closed_specs else "none"
        open_desc = json.dumps(open_labels, ensure_ascii=False) if open_labels else "[]"
        prompt = (
            "You are reading a photographed math exam answer sheet (e.g., BMB / Abiturient / "
            "Milliy Sertifikat sheet). Extract the student's full name, all closed (multiple-choice) "
            "bubble answers, and all written open answers.\n"
            f"Expected closed questions: {closed_desc}.\n"
            f"Expected open question labels: {open_desc}.\n"
            "Return ONLY strict JSON in this exact schema:\n"
            '{"student_name": "...", "name_confidence": 0.0-1.0, '
            '"closed_answers": {"1": {"selected": "A"|"B"|...|null, "confidence": 0.0-1.0}}, '
            '"open_answers": {"21": {"value": "...", "confidence": 0.0-1.0}}}.\n'
            "Use null/empty string and confidence 0.0 for blank questions."
        )
        fallback = {
            "student_name": "",
            "name_confidence": 0.0,
            "closed_answers": {},
            "open_answers": {},
        }
        raw = await self._vision_json(
            img_b64,
            prompt,
            fallback,
            mime_type="image/jpeg",
            max_tokens=4096,
        )

        raw_closed = raw.get("closed_answers", {}) or {}
        closed_answers: dict[str, dict] = {}
        for q in closed_map:
            entry = raw_closed.get(q, {}) or {}
            sel = entry.get("selected") if isinstance(entry, dict) else entry
            conf = _safe_float(entry.get("confidence", 0.0) or 0.0) if isinstance(entry, dict) else 0.85
            sel_str = str(sel).strip().upper() if sel is not None else ""
            closed_answers[q] = {
                "selected": sel_str if sel_str else None,
                "confidence": conf if sel_str else 0.0,
            }

        raw_open = raw.get("open_answers", {}) or {}
        open_answers: dict[str, dict] = {}
        for label in open_labels:
            entry = raw_open.get(label, {}) or {}
            val = entry.get("value", "") if isinstance(entry, dict) else entry
            conf = _safe_float(entry.get("confidence", 0.0) or 0.0) if isinstance(entry, dict) else 0.85
            val_str = "" if val is None else str(val).strip()
            open_answers[label] = {
                "value": val_str,
                "confidence": conf if val_str else 0.0,
            }

        return {
            "student_name": str(raw.get("student_name", "") or ""),
            "name_confidence": _safe_float(raw.get("name_confidence", 0.0) or 0.0),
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

            for idx in range(len(batch_labels)):
                global_idx = batch_start + idx
                row, col = divmod(global_idx, n_cols)

                gx = 30 + col * (box_w + col_gap)
                gy = 30 + row * (label_h + box_h + row_gap) + label_h
                x1, y1 = gx + inset, gy + inset
                x2 = min(gx + box_w - inset, grid_img.shape[1])
                y2 = min(gy + box_h - inset, grid_img.shape[0])

                crop_b64 = ""
                if y2 > y1 and x2 > x1:
                    crop = grid_img[y1:y2, x1:x2]
                    gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                    if self._has_ink(gray_crop):
                        ok, buf = cv2.imencode(
                            ".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90]
                        )
                        if ok:
                            crop_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                crops_b64.append(crop_b64)

            batches.append({"crops_b64": crops_b64, "labels": batch_labels})

        return batches

    async def extract_open_answers_batched(
        self,
        open_grid_bytes: bytes,
        open_labels: list[str],
        max_batch_size: int = 4,
    ) -> dict:
        """Extract open answers using batched region-cropped Vision OCR with ink check.
        
        This method:
        1. Decodes the open grid PNG
        2. Splits into individual answer box crops
        3. Filters out blank boxes using an ink-presence check
        4. Batches remaining crops (at most ``max_batch_size`` per request)
        5. Sends each batch to the Vision API with a compact prompt
        6. Returns a consolidated ``open_answers`` dict
        """
        batches = self._prepare_crop_batches(
            open_grid_bytes, open_labels, max_batch_size=max_batch_size
        )
        all_answers: dict[str, dict] = {}

        for batch in batches:
            crops_b64 = batch["crops_b64"]
            labels = batch["labels"]

            # Skip crops with no ink; never ask Vision about empty boxes.
            valid_crops = [(c, lbl) for c, lbl in zip(crops_b64, labels) if c]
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
            except Exception as exc:
                logger.warning("Batched OCR failed for labels %s: %s", labels, exc)
                for label in labels:
                    if label not in all_answers:
                        all_answers[label] = {"value": "", "confidence": 0.0, "status": "blank"}
        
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

        async with httpx.AsyncClient(
            timeout=settings.OCR_TIMEOUT_SECONDS
        ) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code in (400, 422):
                payload_no_rf = {
                    k: v for k, v in payload.items() if k != "response_format"
                }
                resp = await client.post(url, headers=headers, json=payload_no_rf)
        resp.raise_for_status()
        data = resp.json()
        message_content = data["choices"][0]["message"]["content"]
        return _parse_json_safe(message_content, fallback)

    async def _vision_json_multi(
        self,
        images_b64: list[str],
        prompt: str,
        fallback: dict,
        max_tokens: int = 4096,
    ) -> dict:
        """Multi-image Vision call with the same primary -> fallback retry chain.

        Raises ``RuntimeError`` with a clear diagnostic when both endpoints fail
        so bot/API callers can log it without crashing the polling loop.
        """
        try:
            return await self._post_vision_multi(
                base_url=self.api_base_url,
                api_key=self.api_key,
                model=self.model,
                images_b64=images_b64,
                prompt=prompt,
                fallback=fallback,
                max_tokens=max_tokens,
            )
        except Exception as primary_exc:  # noqa: BLE001
            primary_msg = self._format_ocr_error(primary_exc)
            logger.error(
                "Primary multi-image Vision OCR failed (%s, model=%s): %s",
                self.api_base_url,
                self.model,
                primary_msg,
            )
            has_fallback = bool(
                self.fallback_base_url or self.fallback_model or self.fallback_api_key
            )
            if has_fallback:
                fb_url = self.fallback_base_url or self.api_base_url
                fb_key = self.fallback_api_key or self.api_key
                fb_model = self.fallback_model or self.model
                logger.warning(
                    "Retrying multi-image Vision OCR with fallback endpoint (%s, model=%s)",
                    fb_url,
                    fb_model,
                )
                try:
                    return await self._post_vision_multi(
                        base_url=fb_url,
                        api_key=fb_key,
                        model=fb_model,
                        images_b64=images_b64,
                        prompt=prompt,
                        fallback=fallback,
                        max_tokens=max_tokens,
                    )
                except Exception as fb_exc:  # noqa: BLE001
                    fb_msg = self._format_ocr_error(fb_exc)
                    logger.error(
                        "Fallback multi-image Vision OCR failed (%s, model=%s): %s",
                        fb_url,
                        fb_model,
                        fb_msg,
                    )
                    raise RuntimeError(fb_msg) from fb_exc
            raise RuntimeError(primary_msg) from primary_exc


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
        async with httpx.AsyncClient(timeout=settings.OCR_TIMEOUT_SECONDS) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code in (400, 422):
                # Some OpenAI-compatible providers reject response_format; retry without it
                payload_no_rf = {k: v for k, v in payload.items() if k != "response_format"}
                resp = await client.post(url, headers=headers, json=payload_no_rf)
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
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
        """Send one image + prompt to primary Vision API, with fallback endpoint retry.

        Raises ``RuntimeError`` with a clear HTTP/API diagnostic message if both
        primary and fallback fail so callers can surface the real error to users.
        """
        try:
            return await self._post_vision(
                base_url=self.api_base_url,
                api_key=self.api_key,
                model=self.model,
                image_b64=image_b64,
                prompt=prompt,
                mime_type=mime_type,
                max_tokens=max_tokens,
                fallback=fallback,
            )
        except Exception as primary_exc:  # noqa: BLE001
            primary_msg = self._format_ocr_error(primary_exc)
            logger.error(
                "Primary Vision OCR failed (%s, model=%s): %s",
                self.api_base_url,
                self.model,
                primary_msg,
            )
            has_fallback = bool(
                self.fallback_base_url or self.fallback_model or self.fallback_api_key
            )
            if has_fallback:
                fb_url = self.fallback_base_url or self.api_base_url
                fb_key = self.fallback_api_key or self.api_key
                fb_model = self.fallback_model or self.model
                logger.warning(
                    "Retrying Vision OCR with fallback endpoint (%s, model=%s)",
                    fb_url,
                    fb_model,
                )
                try:
                    return await self._post_vision(
                        base_url=fb_url,
                        api_key=fb_key,
                        model=fb_model,
                        image_b64=image_b64,
                        prompt=prompt,
                        mime_type=mime_type,
                        max_tokens=max_tokens,
                        fallback=fallback,
                    )
                except Exception as fb_exc:  # noqa: BLE001
                    fb_msg = self._format_ocr_error(fb_exc)
                    logger.error(
                        "Fallback Vision OCR failed (%s, model=%s): %s",
                        fb_url,
                        fb_model,
                        fb_msg,
                    )
                    raise RuntimeError(fb_msg) from fb_exc
            raise RuntimeError(primary_msg) from primary_exc


# ---------------------------------------------------------------------------
# Mock provider (offline / dev / tests)
# ---------------------------------------------------------------------------


class MockOCRProvider:
    """Deterministic stub used when ``OCR_MODE=mock``. No network calls."""

    def __init__(self, default_name: str = "Mock O'quvchi"):
        self.default_name = default_name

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

    async def extract_full_sheet(
        self,
        image_bytes: bytes,
        sections: list[dict],
        answer_key: dict,
    ) -> dict:
        """Deterministic offline stub for non-ArUco full-sheet scanning."""
        _, closed_map, open_labels = _describe_expected_questions(sections, answer_key)
        closed_answers = {
            q: {"selected": "A", "confidence": 0.95} for q in closed_map
        }
        open_answers = {
            label: {"value": "", "confidence": 0.0} for label in open_labels
        }
        return {
            "student_name": self.default_name,
            "name_confidence": 0.99,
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
