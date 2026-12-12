"""Phase 2 — Dynamic OpenCV OMR scanner for the Titul Varaq answer sheet.

Warps a photographed answer sheet back to the canonical A4 reference using four
ArUco corner markers, normalizes uneven illumination, reads the exam QR code,
classifies closed (MCQ) bubbles into five states (filled / blank / double_mark
/ low_confidence / uncertain), crops handwriting regions for the student name
and open answers, and produces an auto-renamed annotated JPG.

All normalized coordinates come from ``app.services.sheet_generator`` so the
warp and the template_map share one canonical space:

    * W_PX x H_PX   — canonical A4 @ 150 DPI (1240 x 1754 px)
    * MARGIN_PX     — 12 mm ArUco margin (~71 px)
    * MARKER_CENTERS — {0: TL, 1: TR, 2: BR, 3: BL} pixel centers
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
from pathlib import Path

import cv2
import numpy as np

from app.db.repository import _build_renamed_filename
from app.services.sheet_generator import (
    H_PX,
    MARKER_CENTERS,
    MARKER_SIZE_PX,
    MARGIN_PX,
    W_PX,
    _aruco_array,
    _denorm_x,
    _denorm_y,
)

# ---------------------------------------------------------------------------
# Classification thresholds (calibrated on synthetic + real test sheets)
# ---------------------------------------------------------------------------

FILLED_THRESHOLD = 0.45          # single bubble clearly filled
DOUBLE_MARK_THRESHOLD = 0.40     # >= this in 2+ bubbles => double mark
BLANK_THRESHOLD = 0.18           # max fill < this => blank
LOW_CONFIDENCE_GAP = 0.15        # top-2 margin below this => low confidence
UNCERTAIN_THRESHOLD = 0.25       # fill between BLANK_THRESHOLD and this => uncertain
CORE_RADIUS_RATIO = 0.72         # inner-core radius ratio (excludes outline ring)
OPEN_BOX_BLANK_THRESHOLD = 0.008 # < 0.8% dark pixels => open box is blank

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SheetDetectionError(Exception):
    """Raised when the answer sheet cannot be reliably located/read."""


def read_image(path: str | os.PathLike) -> np.ndarray | None:
    """Read an image safely from disk (Unicode/Windows-friendly, no open handles).

    ``cv2.imread`` can fail for non-ASCII paths on Windows; reading bytes first
    and decoding with ``cv2.imdecode`` avoids that and always releases the file
    handle immediately.
    """
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


# ---------------------------------------------------------------------------
# Warp
# ---------------------------------------------------------------------------


def _detect_markers_opencv(gray: np.ndarray) -> dict[int, dict]:
    """Detect ArUco markers via OpenCV's ArucoDetector.

    Returns ``{id: {"center": (cx, cy), "corners": (4,2) float array}}``.
    Corners are ordered TL, TR, BR, BL as produced by OpenCV (rotated with the
    marker). Handles perspective-rotated markers from real phone photos.
    """
    found: dict[int, dict] = {}
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return found
    for marker_id, corner in zip(ids.flatten(), corners):
        pts = corner.reshape(4, 2).astype(np.float32)
        found[int(marker_id)] = {
            "center": (float(pts[:, 0].mean()), float(pts[:, 1].mean())),
            "corners": pts,
        }
    return found


def _canonical_marker_corners(marker_id: int) -> np.ndarray:
    """Canonical (TL, TR, BR, BL) corners of a 48 px ArUco marker in pixel units."""
    cx, cy = MARKER_CENTERS[marker_id]
    half = MARKER_SIZE_PX / 2.0
    return np.array(
        [[cx - half, cy - half], [cx + half, cy - half],
         [cx + half, cy + half], [cx - half, cy + half]],
        dtype=np.float32,
    )


def _estimate_warp_matrix(
    detected: dict[int, dict],
) -> np.ndarray | None:
    """Estimate the perspective matrix mapping detected markers to canonical.

    Uses ``cv2.findHomography`` with RANSAC over all marker corners (16 point
    pairs when all four markers are present), which is far more accurate than a
    transform fitted to only four marker centres.  That accuracy matters because
    the QR code and bubbles far from the image centre are sensitive to small
    homography errors.
    """
    required = {0, 1, 2, 3}
    if not required.issubset(detected.keys()):
        return None

    src_pts: list[list[float]] = []
    dst_pts: list[list[float]] = []
    for mid in (0, 1, 2, 3):
        d = detected[mid]
        # OpenCV returns corners ordered TL, TR, BR, BL (rotated with marker).
        src_pts.extend(d["corners"].tolist())
        dst_pts.extend(_canonical_marker_corners(mid).tolist())

    matrix, _ = cv2.findHomography(
        np.array(src_pts, dtype=np.float32),
        np.array(dst_pts, dtype=np.float32),
        cv2.RANSAC,
        3.0,
    )
    return matrix


def _template_match_marker(gray: np.ndarray, marker_id: int) -> tuple[float, float] | None:
    """Locate an upright ArUco marker by template matching (robust for synthetic sheets)."""
    marker = _aruco_array(marker_id, MARKER_SIZE_PX)
    mg = cv2.cvtColor(marker, cv2.COLOR_BGR2GRAY)
    res = cv2.matchTemplate(gray, mg, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < 0.55:
        return None
    cx = max_loc[0] + MARKER_SIZE_PX / 2.0
    cy = max_loc[1] + MARKER_SIZE_PX / 2.0
    return (cx, cy)


def _order_square_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 square corners as TL, TR, BR, BL."""
    pts = pts.reshape(4, 2).astype(np.float32)
    center = pts.mean(axis=0)
    # angle from center; sort to get TL,TR,BR,BL (starting TL, clockwise)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    # top side has negative y angle, bottom positive; left negative x, right positive
    ordered = np.zeros((4, 2), dtype=np.float32)
    # TL: top-left (angle in [-pi, -pi/2] roughly), TR: [-pi/2, 0], BR: [0, pi/2], BL: [pi/2, pi] or [-pi, -pi/2]
    # Simpler: sort by (y, x): top two then bottom two; within pair sort by x.
    s = pts[np.lexsort((pts[:, 0], pts[:, 1]))]
    top = s[:2][np.argsort(s[:2, 0])]      # left->right
    bot = s[2:][np.argsort(s[2:, 0])]      # left->right
    ordered[0] = top[0]                    # TL
    ordered[1] = top[1]                    # TR
    ordered[2] = bot[1]                    # BR
    ordered[3] = bot[0]                    # BL
    return ordered


def _detect_markers_by_contours(
    gray: np.ndarray,
) -> dict[int, tuple[float, float]]:
    """Find ArUco markers via contour + template matching.

    Robust to rotation and to OpenCV ``detectMarkers`` dropping a marker on
    content-rich sheets. Thresholds the sheet, finds square contours, warps
    each to a canonical 48x48 marker and matches against the four dictionary IDs.
    """
    norm = normalize_illumination(gray)
    _, th = cv2.threshold(
        norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    contours, _ = cv2.findContours(th, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    templates = {
        mid: cv2.cvtColor(_aruco_array(mid, MARKER_SIZE_PX), cv2.COLOR_BGR2GRAY)
        for mid in (0, 1, 2, 3)
    }

    found: dict[int, tuple[float, float]] = {}
    used: list[tuple[int, int, int, int]] = []

    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        if peri < 60 or peri > 900:
            continue
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        if len(approx) != 4:
            continue
        area = cv2.contourArea(approx)
        if area < 400 or area > 6000:
            continue
        pts = _order_square_points(approx)
        # squareness check: side lengths roughly equal
        sides = [
            np.linalg.norm(pts[0] - pts[1]),
            np.linalg.norm(pts[1] - pts[2]),
            np.linalg.norm(pts[2] - pts[3]),
            np.linalg.norm(pts[3] - pts[0]),
        ]
        if min(sides) <= 0 or max(sides) / min(sides) > 1.6:
            continue
        # skip overlapping duplicates
        x, y, w, h = cv2.boundingRect(approx)
        if any(abs(x - ux) < 15 and abs(y - uy) < 15 for ux, uy, _, _ in used):
            continue
        used.append((x, y, w, h))

        # Warp this square to an upright 48x48 marker.
        dst_pts = np.array(
            [[0, 0], [MARKER_SIZE_PX - 1, 0],
             [MARKER_SIZE_PX - 1, MARKER_SIZE_PX - 1], [0, MARKER_SIZE_PX - 1]],
            dtype=np.float32,
        )
        m = cv2.getPerspectiveTransform(pts, dst_pts)
        marker_warp = cv2.warpPerspective(gray, m, (MARKER_SIZE_PX, MARKER_SIZE_PX))

        best_id, best_val = None, -1.0
        for mid, tpl in templates.items():
            res = cv2.matchTemplate(marker_warp, tpl, cv2.TM_CCOEFF_NORMED)
            _, val, _, _ = cv2.minMaxLoc(res)
            if val > best_val:
                best_val, best_id = val, mid
        if best_val < 0.50:
            continue
        cx = float(pts[:, 0].mean())
        cy = float(pts[:, 1].mean())
        found[int(best_id)] = (cx, cy)

    return found


def _detect_marker_centers(
    gray: np.ndarray,
    pre_detected: dict[int, dict] | None = None,
) -> dict[int, tuple[float, float]]:
    """Find all four ArUco marker centers.

    Requires ``cv2.aruco.ArucoDetector`` to genuinely decode at least 3 of the
    4 exact IDs ``{0, 1, 2, 3}`` before attempting template/contour recovery
    for a single missing corner. This prevents external BMB/abiturient sheets
    with plain square corner finder marks from falsely triggering ArUco OMR.
    """
    detected = pre_detected if pre_detected is not None else _detect_markers_opencv(gray)
    required = {0, 1, 2, 3}
    genuine_ids = required.intersection(detected.keys())
    if len(genuine_ids) < 3:
        return {}

    centers: dict[int, tuple[float, float]] = {
        mid: detected[mid]["center"] for mid in genuine_ids
    }
    if required.issubset(centers.keys()):
        return centers

    # Only 1 marker missing: recover the 4th via upright template match or contours.
    for mid in required - centers.keys():
        found = _template_match_marker(gray, mid)
        if found is not None:
            ex, ey = MARKER_CENTERS[mid]
            if abs(found[0] - ex) < 60 and abs(found[1] - ey) < 60:
                centers[mid] = found
    if required.issubset(centers.keys()):
        return centers

    contour_found = _detect_markers_by_contours(gray)
    for mid, center in contour_found.items():
        if mid not in centers:
            centers[mid] = center
    return centers


def is_aruco_sheet_present(image_bgr: np.ndarray) -> bool:
    """Return True if at least 3 of 4 ArUco markers decode genuinely and all 4 locate."""
    if image_bgr is None or image_bgr.size == 0:
        return False
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    detected = _detect_markers_opencv(gray)
    required = {0, 1, 2, 3}
    if len(required.intersection(detected.keys())) < 3:
        return False
    if required.issubset(detected.keys()):
        return True
    centers = _detect_marker_centers(gray, pre_detected=detected)
    return required.issubset(centers.keys())


def warp_document_fallback(image_bgr: np.ndarray) -> np.ndarray:
    """Perspective-warp an external (non-ArUco) full-page document or enhance it.

    1. Only perspective-warps to a 4-corner contour when its area is at least
       65% (``>= 0.65 * img_area``) of the image AND its bounding box spans near
       the full page (``>= 72%`` of width and height) so inner tables (e.g.
       ``36a-45b``) are never cropped out of the page.
    2. Otherwise keeps the FULL original image intact with gentle LAB CLAHE
       contrast enhancement so the header and all questions remain visible.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise SheetDetectionError(
            "Rasm bo'sh yoki o'qib olinmadi. Iltimos, to'g'ri fayl yuboring."
        )

    h, w = image_bgr.shape[:2]
    img_area = float(h * w)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Combine Canny edges + Otsu threshold to detect outer page boundaries
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    best_quad: np.ndarray | None = None
    best_area = 0.0

    for mask in (edges, thresh):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < img_area * 0.65 or area > img_area * 0.98:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                _, _, bw, bh = cv2.boundingRect(approx)
                if bw < w * 0.75 or bh < h * 0.75:
                    continue
                # Check aspect ratio is close to A4 (1.41)
                aspect = bw / bh
                if 1.2 < aspect < 1.6:
                    if area > best_area:
                        best_area = area
                        best_quad = _order_square_points(approx)
                break

    if best_quad is not None:
        top_w = float(np.linalg.norm(best_quad[1] - best_quad[0]))
        bot_w = float(np.linalg.norm(best_quad[2] - best_quad[3]))
        left_h = float(np.linalg.norm(best_quad[3] - best_quad[0]))
        right_h = float(np.linalg.norm(best_quad[2] - best_quad[1]))
        dst_w = max(200, int(round(max(top_w, bot_w))))
        dst_h = max(200, int(round(max(left_h, right_h))))
        max_edge = max(dst_w, dst_h)
        if max_edge > 2000:
            scale = 2000.0 / max_edge
            dst_w = max(200, int(round(dst_w * scale)))
            dst_h = max(200, int(round(dst_h * scale)))

        dst_pts = np.array(
            [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(best_quad, dst_pts)
        warped = cv2.warpPerspective(image_bgr, matrix, (dst_w, dst_h))
        return warped

    # No clean 4-corner contour found: gentle contrast enhancement on original photo
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_chan)
    enhanced = cv2.cvtColor(cv2.merge((l_enh, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    return enhanced


def warp_sheet(image_bgr: np.ndarray) -> np.ndarray:
    """Perspective-warp a photographed sheet to the canonical A4 reference.

    Detects four ArUco markers (DICT_4X4_50, IDs 0=TL, 1=TR, 2=BR, 3=BL),
    computes each marker's center, and warps so that the centers land exactly on
    the canonical marker-center rectangle from ``sheet_generator.py``:

        TL -> (MARGIN_PX, MARGIN_PX)
        TR -> (W_PX - MARGIN_PX, MARGIN_PX)
        BR -> (W_PX - MARGIN_PX, H_PX - MARGIN_PX)
        BL -> (MARGIN_PX, H_PX - MARGIN_PX)

    Returns a ``np.ndarray`` of shape ``(H_PX, W_PX, 3)`` (BGR).
    Raises :class:`SheetDetectionError` if fewer than 4 markers are found or any
    required ID is missing.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise SheetDetectionError(
            "Rasm bo'sh yoki o'qib olinmadi. Iltimos, to'g'ri fayl yuboring."
        )

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    detected = _detect_markers_opencv(gray)

    required = {0, 1, 2, 3}
    if not required.issubset(detected.keys()):
        # Require at least 3 genuinely decoded ArUco IDs before attempting recovery.
        centers = _detect_marker_centers(gray, pre_detected=detected)
        if not required.issubset(centers.keys()):
            raise SheetDetectionError(
                "Titul varaqning 4 ta burchak belgisi (ArUco) to'liq ko'rinmadi. "
                "Varaqni tekis qo'yib, burchaklar kesilmasin holda qayta rasmga oling."
            )
        # Centre-based homography (less accurate, but works as a fallback).
        src = np.array(
            [centers[0], centers[1], centers[2], centers[3]], dtype=np.float32
        )
        dst = np.array(
            [MARKER_CENTERS[0], MARKER_CENTERS[1], MARKER_CENTERS[2], MARKER_CENTERS[3]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(src, dst)
    else:
        matrix = _estimate_warp_matrix(detected)
        if matrix is None:
            raise SheetDetectionError(
                "Titul varaqning 4 ta burchak belgisi (ArUco) to'liq ko'rinmadi. "
                "Varaqni tekis qo'yib, burchaklar kesilmasin holda qayta rasmga oling."
            )

    warped = cv2.warpPerspective(image_bgr, matrix, (W_PX, H_PX))
    return warped


# ---------------------------------------------------------------------------
# Illumination normalization
# ---------------------------------------------------------------------------


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Remove uneven phone-shadow / lighting gradients.

    Estimates a smooth background with morphological closing + Gaussian blur,
    then divides the original by the background so that shadows do not create
    false dark marks inside bubbles.
    """
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

    # Morphological closing captures the slow-varying illumination background.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background, (0, 0), 15)

    # Division normalization: normalized = gray / background * mean(background).
    mean_bg = float(background.mean())
    norm = cv2.divide(gray, background, scale=mean_bg)
    norm = np.clip(norm, 0, 255).astype(np.uint8)
    return norm


# ---------------------------------------------------------------------------
# QR decode
# ---------------------------------------------------------------------------


def decode_qr(warped_bgr: np.ndarray) -> dict | None:
    """Decode the QR code carrying ``{"exam_id": int, "v": int}``.

    Scans the header region first, falls back to the full image.  The warped
    sheet can carry a residual illumination gradient and slight resampling
    blur, so the image is illumination-normalized first and each region is
    tried at native size, upscaled, and Otsu-binarized.  Returns the parsed
    dict or ``None`` if unreadable.
    """
    detector = cv2.QRCodeDetector()

    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    try:
        gray = normalize_illumination(gray)
    except cv2.error:
        pass

    h, w = gray.shape

    regions = []
    # Header top region where the generator prints the QR code (top-center).
    regions.append(gray[int(h * 0.03) : int(h * 0.22), int(w * 0.30) : int(w * 0.70)])
    regions.append(gray)  # full-image fallback

    for region in regions:
        variants = [region]
        try:
            variants.append(cv2.resize(region, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC))
            _, bin_ = cv2.threshold(region, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            variants.append(bin_)
        except cv2.error:
            pass
        for variant in variants:
            try:
                data, points, _ = detector.detectAndDecode(variant)
            except cv2.error:
                continue
            if data:
                try:
                    payload = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict) and "exam_id" in payload:
                    return {"exam_id": int(payload["exam_id"]), "v": int(payload.get("v", 1))}
    return None


# ---------------------------------------------------------------------------
# Closed-question classification
# ---------------------------------------------------------------------------


def _fill_ratio(gray_norm: np.ndarray, cx: int, cy: int, r: int) -> float:
    """Fraction of dark pixels inside the bubble's inner core (radius * 0.72)."""
    if r <= 0:
        return 0.0
    core_r = max(1, int(r * CORE_RADIUS_RATIO))
    mask = np.zeros(gray_norm.shape, dtype=np.uint8)
    cv2.circle(mask, (cx, cy), core_r, 255, -1)
    core = cv2.bitwise_and(gray_norm, gray_norm, mask=mask)
    dark = int((core[mask == 255] < 120).sum())
    total = int((mask == 255).sum())
    return dark / total if total else 0.0


def classify_closed_questions(
    warped_bgr: np.ndarray, template_map: dict
) -> dict:
    """Classify every closed (MCQ) bubble from ``template_map``.

    Returns:
        {
          "answers": {
             "1": {"selected": "A"|None, "state": "filled"|"blank"|"double_mark"|"low_confidence",
                   "confidence": float, "fills": {"A": 0.82, ...}},
             ...
          },
          "anomalies": [
             {"question": "5", "type": "double_mark", ...},
             {"question": "7", "type": "low_confidence", ...},
             {"question": "9", "type": "blank", ...},
          ]
        }
    """
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    norm = normalize_illumination(gray)

    answers: dict[str, dict] = {}
    anomalies: list[dict] = []

    closed = template_map.get("closed_questions", {}) or {}
    for q, info in closed.items():
        stype = info.get("type", "mcq_4")
        bubbles = info.get("bubbles", {}) or {}

        fills: dict[str, float] = {}
        for opt, (cxn, cyn, rn) in bubbles.items():
            cx = int(_denorm_x(cxn))
            cy = int(_denorm_y(cyn))
            r = max(1, int(rn * W_PX))
            fills[opt] = _fill_ratio(norm, cx, cy, r)

        if not fills:
            answers[q] = {
                "selected": None,
                "state": "blank",
                "confidence": 0.0,
                "fills": {},
            }
            anomalies.append({"question": q, "type": "blank", "fills": {}})
            continue

        ranked = sorted(fills.items(), key=lambda kv: kv[1], reverse=True)
        best_opt, best_fill = ranked[0]
        second_fill = ranked[1][1] if len(ranked) > 1 else 0.0
        gap = best_fill - second_fill
        n_filled = sum(1 for f in fills.values() if f >= DOUBLE_MARK_THRESHOLD)

        state: str
        selected: str | None = None
        confidence = best_fill

        if n_filled >= 2:
            state = "double_mark"
            anomalies.append(
                {"question": q, "type": "double_mark", "fills": fills}
            )
        elif best_fill < BLANK_THRESHOLD:
            state = "blank"
            anomalies.append({"question": q, "type": "blank", "fills": fills})
        elif best_fill >= FILLED_THRESHOLD and gap >= LOW_CONFIDENCE_GAP:
            state = "filled"
            selected = best_opt
        elif best_fill < UNCERTAIN_THRESHOLD:
            state = "uncertain"
            selected = best_opt if best_fill >= BLANK_THRESHOLD else None
            anomalies.append(
                {
                    "question": q,
                    "type": "uncertain",
                    "best_fill": best_fill,
                    "gap": gap,
                    "fills": fills,
                }
            )
        else:
            state = "low_confidence"
            selected = best_opt if best_fill >= BLANK_THRESHOLD else None
            anomalies.append(
                {
                    "question": q,
                    "type": "low_confidence",
                    "best_fill": best_fill,
                    "gap": gap,
                    "fills": fills,
                }
            )

        answers[q] = {
            "selected": selected,
            "state": state,
            "confidence": round(confidence, 4),
            "fills": {k: round(v, 4) for k, v in fills.items()},
        }

    return {"answers": answers, "anomalies": anomalies}


# ---------------------------------------------------------------------------
# Handwriting region crops
# ---------------------------------------------------------------------------


def crop_handwriting_regions(
    warped_bgr: np.ndarray,
    template_map: dict,
    *,
    return_details: bool = False,
) -> tuple[bytes, bytes | None] | tuple[bytes, bytes | None, list[str], list[str]]:
    """Crop name box and non-blank open-answer boxes into PNG bytes.

    Applies an ink pre-filter inside each open box (ignoring border/guide lines):
    boxes with ``< 0.008`` (0.8%) dark pixels on the illumination-normalized
    interior are treated as ``"blank"`` and excluded from the stitched grid.
    If all open boxes are blank (or there are none), ``open_grid_bytes`` is
    ``None`` so Vision OCR can be skipped completely.

    When ``return_details=False`` (default), returns ``(name_png, open_grid_png)``.
    When ``return_details=True``, returns
    ``(name_png, open_grid_png, non_blank_labels, blank_labels)``.
    """
    def _crop_box_png(x1n, y1n, x2n, y2n, pad: int = 6) -> bytes:
        x1 = int(_denorm_x(x1n)) + pad
        y1 = int(_denorm_y(y1n)) + pad
        x2 = int(_denorm_x(x2n)) - pad
        y2 = int(_denorm_y(y2n)) - pad
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(warped_bgr.shape[1], x2); y2 = min(warped_bgr.shape[0], y2)
        crop = warped_bgr[y1:y2, x1:x2]
        ok, buf = cv2.imencode(".png", crop)
        if not ok:
            raise RuntimeError("Handwriting cropni kodlashda xatolik yuz berdi.")
        return buf.tobytes()

    name_box = template_map.get("name_box")
    if not name_box:
        raise SheetDetectionError(
            "Shablonda 'name_box' topilmadi. Varaq shabloni noto'g'ri."
        )
    x1n, y1n, x2n, y2n = name_box
    name_png = _crop_box_png(x1n, y1n, x2n, y2n)

    open_q = template_map.get("open_questions") or {}
    if not open_q:
        if return_details:
            return name_png, None, [], []
        return name_png, None

    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    norm = normalize_illumination(gray)

    # Ink pre-filter: measure dark pixel ratio in each open box interior (ignoring borders)
    pad_inner = 6
    non_blank_entries: list[tuple[str, list[float]]] = []
    non_blank_labels: list[str] = []
    blank_labels: list[str] = []

    for key, box in sorted(open_q.items(), key=lambda kv: kv[0]):
        ix1 = max(0, int(_denorm_x(box[0])) + pad_inner)
        iy1 = max(0, int(_denorm_y(box[1])) + pad_inner)
        ix2 = min(norm.shape[1], int(_denorm_x(box[2])) - pad_inner)
        iy2 = min(norm.shape[0], int(_denorm_y(box[3])) - pad_inner)
        inner = norm[iy1:iy2, ix1:ix2]
        if inner.size == 0:
            dark_ratio = 0.0
        else:
            dark_ratio = float((inner < 160).sum()) / float(inner.size)

        if dark_ratio < OPEN_BOX_BLANK_THRESHOLD:
            blank_labels.append(key)
        else:
            non_blank_entries.append((key, box))
            non_blank_labels.append(key)

    if not non_blank_entries:
        if return_details:
            return name_png, None, [], blank_labels
        return name_png, None

    # Stitch only non-blank open boxes into a clean 2-column grid PNG.
    entries = non_blank_entries
    box_w = 130
    box_h = 46
    col_gap = 24
    row_gap = 18
    label_h = 26
    n_cols = 2
    n_rows = max(1, math.ceil(len(entries) / n_cols))
    grid_w = n_cols * box_w + col_gap + 60
    grid_h = n_rows * (label_h + box_h) + (n_rows - 1) * row_gap + label_h + 60
    grid = np.full((grid_h, grid_w, 3), 255, dtype=np.uint8)

    for idx, (key, box) in enumerate(entries):
        col = idx % n_cols
        row = idx // n_cols
        gx = 30 + col * (box_w + col_gap)
        gy = 30 + row * (label_h + box_h + row_gap)

        # Label.
        cv2.putText(
            grid,
            f"{key}:",
            (gx, gy + label_h - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            1,
        )

        x1 = int(_denorm_x(box[0])) + 4
        y1 = int(_denorm_y(box[1])) + 4
        x2 = int(_denorm_x(box[2])) - 4
        y2 = int(_denorm_y(box[3])) - 4
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(warped_bgr.shape[1], x2); y2 = min(warped_bgr.shape[0], y2)
        crop = warped_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            crop = np.full((box_h, box_w, 3), 255, dtype=np.uint8)
        else:
            crop = cv2.resize(crop, (box_w, box_h), interpolation=cv2.INTER_AREA)
        slot_y1 = gy + label_h
        slot_y2 = min(slot_y1 + box_h, grid_h)
        slot_x2 = min(gx + box_w, grid_w)
        crop_h = slot_y2 - slot_y1
        crop_w = slot_x2 - gx
        grid[slot_y1:slot_y2, gx:slot_x2] = crop[:crop_h, :crop_w]
        cv2.rectangle(grid, (gx, slot_y1), (gx + box_w, slot_y1 + box_h), (0, 0, 0), 1)

    ok, buf = cv2.imencode(".png", grid)
    if not ok:
        raise RuntimeError("Open-jawob gridni kodlashda xatolik yuz berdi.")
    grid_bytes = buf.tobytes()
    if return_details:
        return name_png, grid_bytes, non_blank_labels, blank_labels
    return name_png, grid_bytes


def crop_uncertain_rows(
    warped_bgr: np.ndarray,
    template_map: dict,
    questions: list[str],
) -> list[dict]:
    """Crop one answer-row image per uncertain MCQ question.

    Cropping the whole row (all option bubbles of a question) gives Vision OCR
    the visual context needed to tell which bubble is actually marked. Rows are
    only included when the question exists in ``template_map``.

    Returns a list of ``{"question": str, "image_b64": str}`` dicts.
    """
    crops: list[dict] = []
    closed = (template_map or {}).get("closed_questions", {}) or {}

    for q in questions:
        info = closed.get(q)
        if not info:
            continue
        bubbles = info.get("bubbles", {}) or {}
        if not bubbles:
            continue

        xs1: list[int] = []
        ys1: list[int] = []
        xs2: list[int] = []
        ys2: list[int] = []
        for cxn, cyn, rn in bubbles.values():
            cx = int(_denorm_x(cxn))
            cy = int(_denorm_y(cyn))
            r = max(2, int(rn * W_PX))
            pad = max(8, int(r * 0.8))
            xs1.append(cx - r - pad)
            ys1.append(cy - r - pad)
            xs2.append(cx + r + pad)
            ys2.append(cy + r + pad)

        x1 = max(0, min(xs1))
        y1 = max(0, min(ys1))
        x2 = min(warped_bgr.shape[1], max(xs2))
        y2 = min(warped_bgr.shape[0], max(ys2))
        if x2 <= x1 or y2 <= y1:
            continue

        row_crop = warped_bgr[y1:y2, x1:x2]
        ok, buf = cv2.imencode(
            ".jpg", row_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92]
        )
        if not ok:
            continue
        crops.append(
            {
                "question": str(q),
                "image_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
            }
        )

    return crops


# ---------------------------------------------------------------------------
# Annotation & auto-rename save
# ---------------------------------------------------------------------------


def annotate_and_save(
    warped_bgr: np.ndarray,
    template_map: dict,
    grading_result: dict,
    student_name: str,
    output_dir: str,
) -> tuple[str, str]:
    """Draw annotations and save a JPG using the Auto-Rename filename.

    Returns ``(saved_path, renamed_filename)``.
    """
    answers = grading_result.get("answers", {}) or {}
    per_question = grading_result.get("per_question", {}) or {}
    if not answers and per_question:
        answers = {
            q: {
                "state": info.get("status", "blank"),
                "selected": info.get("student_answer"),
            }
            for q, info in per_question.items()
        }

    anomalies = grading_result.get("anomalies", []) or {}
    if isinstance(anomalies, list):
        anomaly_lookup = {a.get("question"): a for a in anomalies}
    else:
        anomaly_lookup = anomalies

    # Use pre-computed grading totals when provided (grade_submission / PATCH),
    # otherwise compute from closed OMR answers (Phase 2 standalone usage).
    if "score" in grading_result and "total" in grading_result:
        score = float(grading_result["score"])
        total = float(grading_result["total"])
        percentage = float(
            grading_result.get(
                "percentage",
                round((score / total) * 100, 2) if total > 0 else 0.0,
            )
        )
    else:
        total_questions = len(answers)
        score = sum(1 for a in answers.values() if a.get("state") == "filled")
        total = float(total_questions) if total_questions else 0.0
        percentage = round((score / total) * 100, 2) if total > 0 else 0.0

    score_str = str(int(score)) if float(score).is_integer() else f"{score:g}"
    total_str = str(int(total)) if float(total).is_integer() else f"{total:g}"

    annotated = warped_bgr.copy()

    # ---- Top banner ------------------------------------------------------
    pct_str = f"{percentage:g}"
    banner_text = f"{student_name} | {score_str}/{total_str} ({pct_str}%)"
    banner_h = 44
    font_scale = max(0.45, min(0.85, 0.75 * (annotated.shape[1] / float(W_PX))))
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], banner_h), (30, 30, 30), -1)
    cv2.putText(
        annotated,
        banner_text,
        (12, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        2,
    )

    # ---- Bubble annotations ---------------------------------------------
    # Visual verdict per question:
    #   green  -> marked answer is correct (or unverifiable, no key given)
    #   red    -> marked answer differs from the answer key
    #   amber  -> uncertain / low-confidence / double-marked / blank
    closed = (template_map or {}).get("closed_questions", {}) or {}
    for q, info in closed.items():
        stype = info.get("type", "mcq_4")
        bubbles = info.get("bubbles", {}) or {}
        ans = answers.get(q, {})
        state = ans.get("state", "blank")
        selected = ans.get("selected")
        sel_str = str(selected).strip().upper() if selected is not None else None
        true_answer = _true_answer_for(q, grading_result)
        true_str = str(true_answer).strip().upper() if true_answer is not None else None

        verdict = "neutral"
        if state == "filled" and sel_str:
            if true_str is None:
                verdict = "neutral"
            elif sel_str == true_str:
                verdict = "correct"
            else:
                verdict = "wrong"
        elif state in ("uncertain", "low_confidence", "double_mark", "blank"):
            verdict = "review"

        selected_center: tuple[int, int, int] | None = None
        for opt, (cxn, cyn, rn) in bubbles.items():
            cx = int(_denorm_x(cxn))
            cy = int(_denorm_y(cyn))
            r = max(1, int(rn * W_PX))
            opt_str = str(opt).strip().upper()

            if state == "filled" and sel_str and opt_str == sel_str:
                color = (0, 200, 0) if verdict != "wrong" else (0, 0, 255)
                selected_center = (cx, cy, r)
            elif verdict == "review":
                color = (0, 165, 255)  # amber — needs human review
            else:
                color = (120, 120, 120)  # gray — unmarked

            cv2.circle(annotated, (cx, cy), r, color, 2)

            # True-answer indicator (small green dot) when we know the key.
            if true_str is not None and opt_str == true_str:
                cv2.circle(annotated, (cx, cy), max(1, r // 3), (0, 220, 0), -1)

        # Compact tick / cross next to the selected bubble for quick review.
        if selected_center is not None and verdict in ("correct", "wrong"):
            cx, cy, r = selected_center
            mx = cx + r + 10
            if verdict == "correct":
                cv2.line(
                    annotated, (mx, cy), (mx + 5, cy + 7), (0, 200, 0), 2, cv2.LINE_AA
                )
                cv2.line(
                    annotated,
                    (mx + 5, cy + 7),
                    (mx + 16, cy - 8),
                    (0, 200, 0),
                    2,
                    cv2.LINE_AA,
                )
            else:
                cv2.line(
                    annotated, (mx, cy - 8), (mx + 14, cy + 8), (0, 0, 255), 2, cv2.LINE_AA
                )
                cv2.line(
                    annotated, (mx, cy + 8), (mx + 14, cy - 8), (0, 0, 255), 2, cv2.LINE_AA
                )

    # ---- External non-ArUco summary overlay ------------------------------
    if not closed and per_question:
        _draw_external_summary_overlay(annotated, per_question, grading_result)

    # ---- Save ------------------------------------------------------------
    os.makedirs(output_dir, exist_ok=True)
    renamed_filename = _build_renamed_filename(score, total, student_name)
    saved_path = str(Path(output_dir) / renamed_filename)

    ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError(f"Annotated rasmni saqlashda xatolik: {saved_path}")
    try:
        # Write bytes ourselves: Unicode-safe on Windows and the handle is
        # always closed before the file is uploaded or re-read.
        Path(saved_path).write_bytes(buf.tobytes())
    except OSError as exc:
        raise RuntimeError(
            f"Annotated rasmni saqlashda xatolik: {saved_path} ({exc})"
        ) from exc

    return saved_path, renamed_filename


def _draw_external_summary_overlay(
    annotated: np.ndarray, per_question: dict, grading_result: dict
) -> None:
    """Draw a semi-transparent bottom summary strip for external non-ArUco sheets."""
    h, w = annotated.shape[:2]
    items: list[tuple[str, tuple[int, int, int]]] = []
    for q, info in per_question.items():
        ans = info.get("student_answer")
        ans_str = "-" if ans is None or str(ans).strip() == "" else str(ans).strip()
        if len(ans_str) > 8:
            ans_str = ans_str[:7] + "."
        correct = info.get("correct")
        true_ans = _true_answer_for(str(q), grading_result)
        if correct is True:
            items.append((f"{q}:{ans_str} [OK]", (80, 240, 120)))
        else:
            if true_ans:
                t_str = true_ans if len(true_ans) <= 8 else true_ans[:7] + "."
                items.append((f"{q}:{ans_str} X({t_str})", (90, 90, 255)))
            else:
                items.append((f"{q}:{ans_str} [X]", (90, 90, 255)))

    if not items:
        return

    n_cols = max(3, min(6, w // 180))
    row_h = 26
    max_rows = max(2, (h // 3) // row_h)
    max_items = n_cols * max_rows
    visible = items[:max_items]
    n_rows = max(1, math.ceil(len(visible) / n_cols))

    pad_y = 12
    strip_h = min(h // 2, n_rows * row_h + pad_y * 2)
    y0 = max(44, h - strip_h)

    overlay = annotated.copy()
    cv2.rectangle(overlay, (0, y0), (w, h), (18, 22, 30), -1)
    cv2.addWeighted(overlay, 0.80, annotated, 0.20, 0, annotated)

    col_w = max(120, (w - 24) // n_cols)
    font_scale = max(0.38, min(0.55, 0.48 * (w / float(W_PX))))
    for idx, (label, color) in enumerate(visible):
        r_idx = idx // n_cols
        c_idx = idx % n_cols
        tx = 12 + c_idx * col_w
        ty = y0 + pad_y + 18 + r_idx * row_h
        if ty < h - 4:
            cv2.putText(
                annotated,
                label,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                1,
                cv2.LINE_AA,
            )


def _true_answer_for(q: str, grading_result: dict) -> str | None:
    """Best-effort lookup of the true answer from an answer key, if present."""
    key = grading_result.get("answer_key") or {}
    if not isinstance(key, dict):
        return None
    # Support {"closed": {...}, "open": {...}} and flat {"1": "A"} shapes.
    closed_key = key.get("closed", {}) or {}
    open_key = key.get("open", {}) or {}
    if q in closed_key:
        return str(closed_key[q])
    if q in open_key:
        return str(open_key[q])
    if q in key:
        return str(key[q])
    return None
