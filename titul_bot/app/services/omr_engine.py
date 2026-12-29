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

from app.db.models import parse_variant_label
from app.db.repository import _build_renamed_filename
from app.services.math_grader import is_equivalent
from app.services.sheet_generator import (
    H_PX,
    MARKER_CENTERS,
    MARKER_SIZE_PX,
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
    for marker_id, corner in zip(ids.flatten(), corners, strict=False):
        pts = corner.reshape(4, 2).astype(np.float32)
        sides = [
            float(np.linalg.norm(pts[i] - pts[(i + 1) % 4]))
            for i in range(4)
        ]
        min_s, max_s = min(sides), max(sides)
        if min_s < 12.0 or (min_s > 0 and max_s / min_s > 2.0):
            continue
        found[int(marker_id)] = {
            "center": (float(pts[:, 0].mean()), float(pts[:, 1].mean())),
            "corners": pts,
        }
    return found


def _has_valid_aruco_corner_spread(
    detected: dict[int, dict], shape: tuple[int, ...]
) -> bool:
    """Ensure >= 3 decoded IDs in ``{0,1,2,3}`` actually sit at sheet corners (not clustered noise)."""
    required = (0, 1, 2, 3)
    valid_ids = [mid for mid in required if mid in detected]
    if len(valid_ids) < 3:
        return False
    h, w = int(shape[0]), int(shape[1])
    min_dim = float(min(h, w))
    min_dist = min_dim * 0.25
    for i in range(len(valid_ids)):
        for j in range(i + 1, len(valid_ids)):
            ax, ay = detected[valid_ids[i]]["center"]
            bx, by = detected[valid_ids[j]]["center"]
            if math.hypot(bx - ax, by - ay) < min_dist:
                return False
    return True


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
    ordered = np.zeros((4, 2), dtype=np.float32)
    # Sort by (y, x): top two then bottom two; within pair sort by x.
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
    if not _has_valid_aruco_corner_spread(detected, gray.shape):
        return {}
    genuine_ids = required.intersection(detected.keys())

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


def _detect_aruco_rotation_deg(detected: dict[int, dict]) -> int:
    """Infer CW rotation needed (0, 90, 180, 270) to make detected ArUco IDs upright.

    Uses relative marker vectors compared against canonical ``MARKER_CENTERS``;
    reliable whenever at least 2 of the 4 corner IDs ``{0, 1, 2, 3}`` decode.
    """
    valid_ids = sorted(mid for mid in (0, 1, 2, 3) if mid in detected)
    if len(valid_ids) < 2:
        return 0

    def _rot_vec(dx: float, dy: float, cw_deg: int) -> tuple[float, float]:
        # Rotating an image CW by cw_deg maps (dx, dy) in screen coords (x right, y down):
        if cw_deg == 0:
            return dx, dy
        if cw_deg == 90:
            return -dy, dx
        if cw_deg == 180:
            return -dx, -dy
        return dy, -dx  # 270 CW == 90 CCW

    best_deg = 0
    best_score = -1e9
    for cand_deg in (0, 90, 180, 270):
        score = 0.0
        for i in range(len(valid_ids)):
            for j in range(i + 1, len(valid_ids)):
                a, b = valid_ids[i], valid_ids[j]
                ax, ay = detected[a]["center"]
                bx, by = detected[b]["center"]
                odx, ody = _rot_vec(bx - ax, by - ay, cand_deg)
                onorm = math.hypot(odx, ody)
                cax, cay = MARKER_CENTERS[a]
                cbx, cby = MARKER_CENTERS[b]
                cdx, cdy = cbx - cax, cby - cay
                cnorm = math.hypot(cdx, cdy)
                if onorm > 1e-3 and cnorm > 1e-3:
                    score += (odx * cdx + ody * cdy) / (onorm * cnorm)
        if score > best_score:
            best_score = score
            best_deg = cand_deg
    return best_deg


def _rotate_image_cw(image_bgr: np.ndarray, cw_deg: int) -> np.ndarray:
    if cw_deg == 90:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_CLOCKWISE)
    if cw_deg == 180:
        return cv2.rotate(image_bgr, cv2.ROTATE_180)
    if cw_deg == 270:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image_bgr


def _detect_external_upside_down(image_bgr: np.ndarray) -> bool:
    """Conservative heuristic to detect 180-degree upside-down external/BMB sheets.

    Looks for a wide horizontal header/name box (width >= 35% of page, height
    1.5%..10% of page, aspect >= 4) positioned exclusively in the bottom 28%
    of the page while absent from the top 28%. Never flips ambiguous or upright
    sheets.
    """
    h, w = image_bgr.shape[:2]
    if h < 200 or w < 150:
        return False
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    norm = normalize_illumination(gray)
    _, thresh = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    top_wide_boxes = 0
    bottom_wide_boxes = 0
    for cnt in contours:
        _, y, bw, bh = cv2.boundingRect(cnt)
        if bw < w * 0.35 or bh < h * 0.015 or bh > h * 0.12:
            continue
        if bw / float(max(bh, 1)) < 4.0:
            continue
        cy = y + bh / 2.0
        if cy < h * 0.28:
            top_wide_boxes += 1
        elif cy > h * 0.72:
            bottom_wide_boxes += 1

    return bottom_wide_boxes > 0 and top_wide_boxes == 0


def _detect_external_quarter_turn_deg(image_bgr: np.ndarray) -> int:
    """Detect 90/270-degree rotated external (non-ArUco) sheets, else return 0.

    Upright answer sheets are dominated by long horizontal table rules; a
    quarter-turned sheet is dominated by long vertical rules. Once the vertical
    dominance is established, the side (left/right) carrying the tall bordered
    name/header box decides the direction: right -> 270 CW, left -> 90 CW.
    Conservative: returns 0 when horizontal rules dominate or the header box is
    ambiguous (present on both sides or absent), so upright sheets never flip.
    """
    if image_bgr is None or image_bgr.size == 0:
        return 0
    h0, w0 = image_bgr.shape[:2]
    if h0 < 200 or w0 < 150:
        return 0
    scale = 900.0 / float(max(h0, w0))
    if scale < 1.0:
        small = cv2.resize(
            image_bgr, (max(1, int(w0 * scale)), max(1, int(h0 * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = image_bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    norm = normalize_illumination(gray)
    ink = (norm < 170).astype(np.uint8) * 255
    h, w = ink.shape[:2]

    # Cue: the bordered name/header box is a WIDE rectangle when upright, so on a
    # quarter-turned sheet it appears as a TALL rectangle confined to one side
    # (left or right). Thin table border rules are excluded by the short-side
    # minimum; upright sheets have no such tall side box and return 0.
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    long_side = 0.30 * max(h, w)
    short_min = 0.05 * max(h, w)
    short_max = 0.14 * max(h, w)
    left_boxes = 0
    right_boxes = 0
    for cnt in contours:
        x, _, bw, bh = cv2.boundingRect(cnt)
        if bh < long_side or not (short_min <= bw <= short_max):
            continue
        if bh / float(max(bw, 1)) < 3.5:
            continue
        cx = x + bw / 2.0
        if cx < w * 0.30:
            left_boxes += 1
        elif cx > w * 0.70:
            right_boxes += 1
    if right_boxes > 0 and left_boxes == 0:
        return 270
    if left_boxes > 0 and right_boxes == 0:
        return 90
    return 0


def detect_and_fix_orientation(
    image_bgr: np.ndarray,
    *,
    allow_external_heuristic: bool = True,
) -> tuple[np.ndarray, int]:
    """Detect rotated/upside-down scans and return ``(upright_bgr, cw_deg_applied)``.

    1. When 2+ ArUco corner markers decode, uses exact marker-ID geometry
       (supports 90/180/270 degree rotations).
    2. Otherwise, when ``allow_external_heuristic=True``, first corrects
       90/270-degree quarter turns via table-rule orientation + header-box side,
       then checks the external header-box heuristic for 180-degree upside-down.
    """
    if image_bgr is None or image_bgr.size == 0:
        return image_bgr, 0

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    detected = _detect_markers_opencv(gray)
    valid = {mid: detected[mid] for mid in (0, 1, 2, 3) if mid in detected}
    if len(valid) >= 2:
        rot_deg = _detect_aruco_rotation_deg(valid)
        if rot_deg != 0:
            return _rotate_image_cw(image_bgr, rot_deg), rot_deg
        return image_bgr, 0

    if allow_external_heuristic:
        quarter = _detect_external_quarter_turn_deg(image_bgr)
        if quarter:
            image_bgr = _rotate_image_cw(image_bgr, quarter)
            if _detect_external_upside_down(image_bgr):
                return cv2.rotate(image_bgr, cv2.ROTATE_180), (quarter + 180) % 360
            return image_bgr, quarter
        if _detect_external_upside_down(image_bgr):
            return cv2.rotate(image_bgr, cv2.ROTATE_180), 180

    return image_bgr, 0


def is_aruco_sheet_present(image_bgr: np.ndarray) -> bool:
    """Return True if at least 3 of 4 ArUco markers decode genuinely and all 4 locate."""
    if image_bgr is None or image_bgr.size == 0:
        return False
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    detected = _detect_markers_opencv(gray)
    required = {0, 1, 2, 3}
    if not _has_valid_aruco_corner_spread(detected, gray.shape):
        return False
    if required.issubset(detected.keys()):
        return True
    centers = _detect_marker_centers(gray, pre_detected=detected)
    return required.issubset(centers.keys())


def warp_document_fallback(image_bgr: np.ndarray) -> np.ndarray:
    """Perspective-warp an external (non-ArUco) full-page document or enhance it.

    1. Inspects the outer 3% border against the center brightness: if the image is
       already a white full-page scan (no desk/table margin), skips paper
       cropping so inner bordered tables are never mistakenly cropped.
    2. Otherwise detects the white paper quad against the desk background using
       adaptive bright-paper thresholding, Otsu, and Canny edges with an
       orientation-independent aspect-ratio check (``1.15 <= max/min <= 1.75``)
       and perspective-warps to the clean A4 sheet.
    3. Falls back to gentle LAB CLAHE enhancement when no clean quad is found.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise SheetDetectionError(
            "Rasm bo'sh yoki o'qib olinmadi. Iltimos, to'g'ri fayl yuboring."
        )

    image_bgr, _ = detect_and_fix_orientation(image_bgr, allow_external_heuristic=True)
    h, w = image_bgr.shape[:2]
    img_area = float(h * w)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Distinguish a photographed paper-on-desk from a clean full-bleed scan.
    bh_m = max(4, int(h * 0.03))
    bw_m = max(4, int(w * 0.03))
    edge_medians = [
        float(np.median(gray[:bh_m, :])),
        float(np.median(gray[-bh_m:, :])),
        float(np.median(gray[:, :bw_m])),
        float(np.median(gray[:, -bw_m:])),
    ]
    border_med = min(edge_medians) if edge_medians else 255.0
    center_px = gray[int(h * 0.25) : int(h * 0.75), int(w * 0.25) : int(w * 0.75)]
    center_med = float(np.median(center_px)) if center_px.size else 255.0
    # Require EVERY outer edge (not just overall median) to be paper-bright so a
    # single dark desk strip along the top edge still triggers paper quad detection.
    is_clean_full_scan = border_med > 220.0 and (center_med - border_med) < 15.0

    best_quad: np.ndarray | None = None
    best_area = 0.0

    if not is_clean_full_scan:
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr_val = min(230, max(120, int(border_med + max(0.0, center_med - border_med) * 0.35)))
        _, bright = cv2.threshold(blurred, thr_val, 255, cv2.THRESH_BINARY)
        edges = cv2.Canny(blurred, 40, 140)
        edges = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=1)
        close_kernel = np.ones((15, 15), np.uint8)

        candidate_masks = (
            cv2.morphologyEx(bright, cv2.MORPH_CLOSE, close_kernel),
            cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, close_kernel),
            edges,
        )
        for mask in candidate_masks:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < img_area * 0.35 or area > img_area * 0.98:
                    continue
                peri = cv2.arcLength(cnt, True)
                for eps in (0.02, 0.03, 0.04):
                    approx = cv2.approxPolyDP(cnt, eps * peri, True)
                    if len(approx) == 4 and cv2.isContourConvex(approx):
                        quad = _order_square_points(approx)
                        tw = float(np.linalg.norm(quad[1] - quad[0]))
                        bw_q = float(np.linalg.norm(quad[2] - quad[3]))
                        lh = float(np.linalg.norm(quad[3] - quad[0]))
                        rh = float(np.linalg.norm(quad[2] - quad[1]))
                        avg_w = (tw + bw_q) * 0.5
                        avg_h = (lh + rh) * 0.5
                        # Orientation-independent A4 aspect check (~1.414)
                        ratio = max(avg_w, avg_h) / max(1.0, min(avg_w, avg_h))
                        if 1.15 <= ratio <= 1.75 and area > best_area:
                            best_area = area
                            best_quad = quad
                        break

    if best_quad is not None:
        top_w = float(np.linalg.norm(best_quad[1] - best_quad[0]))
        bot_w = float(np.linalg.norm(best_quad[2] - best_quad[3]))
        left_h = float(np.linalg.norm(best_quad[3] - best_quad[0]))
        right_h = float(np.linalg.norm(best_quad[2] - best_quad[1]))
        dst_w = max(200, round(max(top_w, bot_w)))
        dst_h = max(200, round(max(left_h, right_h)))
        max_edge = max(dst_w, dst_h)
        if max_edge > 2000:
            scale = 2000.0 / max_edge
            dst_w = max(200, round(dst_w * scale))
            dst_h = max(200, round(dst_h * scale))

        dst_pts = np.array(
            [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(best_quad, dst_pts)
        warped = cv2.warpPerspective(image_bgr, matrix, (dst_w, dst_h))
        return warped

    # No clean 4-corner paper contour found: gentle contrast enhancement on original photo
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

    # Auto-orient 90/180/270-degree rotated ArUco sheets before marker recovery.
    image_bgr, _ = detect_and_fix_orientation(image_bgr, allow_external_heuristic=False)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    detected = _detect_markers_opencv(gray)

    required = {0, 1, 2, 3}
    if not _has_valid_aruco_corner_spread(detected, gray.shape):
        raise SheetDetectionError(
            "Titul varaqning 4 ta burchak belgisi (ArUco) to'liq ko'rinmadi. "
            "Varaqni tekis qo'yib, burchaklar kesilmasin holda qayta rasmga oling."
        )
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
    """Remove uneven phone shadows and enhance contrast on dim/grey scans.

    1. Estimates the smooth illumination background via morphological closing
       + Gaussian blur and flattens paper luminance to canonical bright white
       (242), eliminating dim-photo darkness and vignette shadows.
    2. Applies local CLAHE only to pixels darker than the flattened paper
       background (``< 220``) using ``min(flat, clahe)`` so pencil/pen marks
       gain crisp contrast without amplifying noise in blank bubbles.
    """
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

    if gray.size == 0 or float(gray.std()) < 1.5 or float(gray.max()) < 10.0:
        return gray.copy()

    # Morphological closing captures the slow-varying illumination background.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background, (0, 0), 15)
    bg_safe = np.maximum(background, 1)

    # Adaptive illumination flattening to canonical bright paper (~242).
    flat = cv2.divide(gray, bg_safe, scale=242.0)
    flat = np.clip(flat, 0, 255).astype(np.uint8)

    # Local contrast boost (CLAHE) applied strictly to non-white ink strokes
    # so grey office scans and light pencil marks drop cleanly below threshold
    # while blank paper stays noise-free.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(flat)
    enhanced = np.where(flat < 220, np.minimum(flat, clahe_img), flat)
    return enhanced.astype(np.uint8)


# ---------------------------------------------------------------------------
# QR decode
# ---------------------------------------------------------------------------


def decode_qr(warped_bgr: np.ndarray) -> dict | None:
    """Decode the QR code carrying ``{"exam_id": int, "v": int, "variant"?: str}``.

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
    regions.append(gray[int(h * 0.02) : int(h * 0.24), int(w * 0.30) : int(w * 0.70)])
    regions.append(gray)  # full-image fallback

    for region in regions:
        variants = [region]
        try:
            # Cap upscale factor on full A4 fallback to prevent ~6.25x memory spikes.
            scale = 2.5 if max(region.shape[:2]) <= 1000 else 1.5
            variants.append(
                cv2.resize(region, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            )
            _, bin_ = cv2.threshold(region, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            variants.append(bin_)
        except cv2.error:
            pass
        for variant in variants:
            try:
                data, _, _ = detector.detectAndDecode(variant)
            except cv2.error:
                continue
            if data:
                try:
                    payload = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict) and "exam_id" in payload:
                    decoded: dict = {
                        "exam_id": int(payload["exam_id"]),
                        "v": int(payload.get("v", 1)),
                    }
                    parsed_var = parse_variant_label(payload.get("variant"))
                    if parsed_var is not None:
                        decoded["variant"] = parsed_var
                    return decoded
    return None


# ---------------------------------------------------------------------------
# Closed-question classification
# ---------------------------------------------------------------------------


def _bubble_contrast_metrics(
    gray_norm: np.ndarray, cx: int, cy: int, r: int
) -> tuple[float, float, float]:
    """Compute ``(hard_fill, soft_cov, mean_drop)`` inside a bubble with local bg subtraction.

    * ``hard_fill`` — classic fraction of dark pixels (``< 120``) inside inner core.
    * ``soft_cov``  — fraction of inner-core pixels at least 26 gray levels darker
      than the local surrounding paper ring (captures light pen/pencil ink).
    * ``mean_drop`` — normalized mean intensity drop relative to local paper ring.
    """
    if r <= 0 or gray_norm.size == 0:
        return 0.0, 0.0, 0.0
    h, w = gray_norm.shape[:2]
    pad = r + 8
    x1, y1 = max(0, cx - pad), max(0, cy - pad)
    x2, y2 = min(w, cx + pad + 1), min(h, cy + pad + 1)
    if x2 <= x1 or y2 <= y1:
        return 0.0, 0.0, 0.0

    roi = gray_norm[y1:y2, x1:x2]
    yy, xx = np.ogrid[y1:y2, x1:x2]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2

    core_r = max(1, int(r * CORE_RADIUS_RATIO))
    core_vals = roi[dist2 <= core_r * core_r]
    if core_vals.size == 0:
        return 0.0, 0.0, 0.0

    hard_fill = float((core_vals < 120).mean())

    ring_inner = (r + 2) ** 2
    ring_outer = (r + 7) ** 2
    ring_vals = roi[(dist2 >= ring_inner) & (dist2 <= ring_outer)]
    local_bg = float(np.percentile(ring_vals, 85)) if ring_vals.size >= 8 else 242.0
    local_bg = max(local_bg, 120.0)

    core_f = core_vals.astype(np.float32)
    soft_cov = float(((local_bg - core_f) >= 26.0).mean())
    mean_drop = max(0.0, (local_bg - float(core_f.mean())) / local_bg)
    return hard_fill, soft_cov, mean_drop


def _fill_ratio(gray_norm: np.ndarray, cx: int, cy: int, r: int) -> float:
    """Fraction of dark pixels inside the bubble's inner core (radius * 0.72)."""
    hard_fill, _, _ = _bubble_contrast_metrics(gray_norm, cx, cy, r)
    return hard_fill


def detect_variant_bubbles(
    warped_bgr: np.ndarray, template_map: dict | None
) -> str | None:
    """Lock 1 (OMR complement): read optional variant bubbles if present in ``template_map``."""
    vbubbles = (template_map or {}).get("variant_bubbles") or {}
    if not isinstance(vbubbles, dict) or not vbubbles:
        return None
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    norm = normalize_illumination(gray)
    scores: dict[str, float] = {}
    for var_key, coords in vbubbles.items():
        parsed = parse_variant_label(var_key)
        if parsed is None or not isinstance(coords, (list, tuple)) or len(coords) < 3:
            continue
        cx = int(_denorm_x(float(coords[0])))
        cy = int(_denorm_y(float(coords[1])))
        r = max(1, int(float(coords[2]) * W_PX))
        hard_fill, soft_cov, mean_drop = _bubble_contrast_metrics(norm, cx, cy, r)
        scores[parsed] = max(hard_fill, soft_cov * 0.85 if mean_drop >= 0.14 else 0.0)
    if not scores:
        return None
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_v, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    if best_score >= 0.42 and (best_score - second_score) >= 0.15:
        return best_v
    return None


def _extract_closed_key_map(answer_key: dict | None) -> dict[str, str]:
    """Return ``{q_str: UPPER_OPTION}`` for closed MCQ items in ``answer_key``."""
    ak = answer_key or {}
    if not isinstance(ak, dict):
        return {}
    if "closed" in ak or "open" in ak:
        raw = ak.get("closed") or {}
        return {
            str(q).strip(): str(v).strip().upper()
            for q, v in raw.items()
            if str(v).strip()
        }
    out: dict[str, str] = {}
    for k, v in ak.items():
        ks, vs = str(k).strip(), str(v).strip()
        if re.match(r"^\d+$", ks) and re.match(r"^[A-Fa-f]$", vs, re.IGNORECASE):
            out[ks] = vs.upper()
    return out


def _extract_open_key_map(answer_key: dict | None) -> dict[str, str]:
    """Return ``{label_str: expected_str}`` for open-ended items in ``answer_key``."""
    ak = answer_key or {}
    if not isinstance(ak, dict):
        return {}
    if "closed" in ak or "open" in ak:
        raw = ak.get("open") or {}
        return {
            str(q).strip(): str(v).strip()
            for q, v in raw.items()
            if str(v).strip()
        }
    out: dict[str, str] = {}
    for k, v in ak.items():
        ks, vs = str(k).strip(), str(v).strip()
        if vs and not (
            re.match(r"^\d+$", ks) and re.match(r"^[A-Fa-f]$", vs, re.IGNORECASE)
        ):
            out[ks] = vs
    return out


def cross_check_variant_scores(
    closed_result: dict,
    variants_map: dict[str, dict] | None,
    *,
    open_result: dict | None = None,
    detected_variant: str | None = None,
    detected_source: str = "none",
    detection_confidence: float = 1.0,
) -> dict:
    """Lock 3 — Cross-Variant Auto-Check & Auto-Mismatch Guard.

    Evaluates both closed-MCQ answers and (when provided) open-ended answers
    (via ``math_grader.is_equivalent``) against every configured variant in
    ``variants_map``:
      * If ``detected_variant`` is undetected, automatically selects the best
        variant when it leads the runner-up by ``>= 4`` correct answers OR
        ``>= 20%`` (``variant_source="auto_matched"``).
      * If ``detected_variant`` WAS detected (e.g. V1), but another variant
        scores drastically higher (``detected_pct <= 30%`` and
        ``other_pct >= detected_pct + 25%``):
          - auto-switches when detection came from low-confidence OCR
            (``detected_source != "qr"`` and ``detection_confidence < 0.75``);
          - otherwise keeps the detected variant and attaches a clear warning
            ``"⚠️ Ehtimol Variant X (V1: a/N vs V2: b/N)"`` for the review card.
    """
    if not isinstance(variants_map, dict) or len(variants_map) < 2:
        norm_det = parse_variant_label(detected_variant) or "1"
        return {
            "selected_variant": norm_det,
            "variant_source": detected_source if detected_variant else "default",
            "variant_undetected": False,
            "mismatch_warning": None,
            "auto_switched_from": None,
            "scores": {},
        }

    answers = (closed_result or {}).get("answers", {}) or {}
    has_open_input = open_result is not None
    if isinstance(open_result, dict) and "open_answers" in open_result:
        open_answers = open_result.get("open_answers") or {}
    elif isinstance(open_result, dict):
        open_answers = open_result
    else:
        open_answers = {}

    scores: dict[str, dict[str, float | int]] = {}
    for raw_v, vkey in variants_map.items():
        vk = parse_variant_label(raw_v)
        if vk is None:
            continue
        closed_key = _extract_closed_key_map(vkey)
        open_key = _extract_open_key_map(vkey) if has_open_input else {}
        total = len(closed_key) + len(open_key)
        correct = 0
        for q, expected in closed_key.items():
            entry = answers.get(q)
            if isinstance(entry, dict):
                sel = entry.get("selected")
            else:
                sel = entry
            if sel is not None and str(sel).strip().upper() == expected:
                correct += 1
        for label, expected in open_key.items():
            entry = open_answers.get(label)
            if isinstance(entry, dict):
                val = entry.get("value")
            else:
                val = entry
            if val is not None and str(val).strip() and is_equivalent(val, expected):
                correct += 1
        pct = round((correct / float(total)) * 100.0, 2) if total > 0 else 0.0
        scores[vk] = {"score": correct, "total": total, "pct": pct}

    if len(scores) < 2 or all(int(s["total"]) == 0 for s in scores.values()):
        norm_det = parse_variant_label(detected_variant)
        if norm_det and norm_det in scores:
            return {
                "selected_variant": norm_det,
                "variant_source": detected_source,
                "variant_undetected": False,
                "mismatch_warning": None,
                "auto_switched_from": None,
                "scores": scores,
            }
        default_v = "1" if "1" in scores else min(scores, key=int)
        return {
            "selected_variant": default_v,
            "variant_source": "fallback",
            "variant_undetected": True,
            "mismatch_warning": None,
            "auto_switched_from": None,
            "scores": scores,
        }

    ranked = sorted(
        scores.items(),
        key=lambda kv: (float(kv[1]["pct"]), int(kv[1]["score"]), -int(kv[0])),
        reverse=True,
    )
    best_v, best_stats = ranked[0]
    _, runner_stats = ranked[1]

    norm_det = parse_variant_label(detected_variant)
    if norm_det is None or norm_det not in scores:
        margin_correct = int(best_stats["score"]) - int(runner_stats["score"])
        margin_pct = float(best_stats["pct"]) - float(runner_stats["pct"])
        if margin_correct >= 4 or margin_pct >= 20.0:
            return {
                "selected_variant": best_v,
                "variant_source": "auto_matched",
                "variant_undetected": False,
                "mismatch_warning": None,
                "auto_switched_from": None,
                "scores": scores,
            }
        default_v = "1" if "1" in scores else min(scores, key=int)
        return {
            "selected_variant": default_v,
            "variant_source": "fallback",
            "variant_undetected": True,
            "mismatch_warning": None,
            "auto_switched_from": None,
            "scores": scores,
        }

    # Variant WAS detected: check whether another variant scores drastically higher.
    det_stats = scores[norm_det]
    others = [(v, s) for v, s in ranked if v != norm_det]
    other_v, other_stats = others[0]
    det_pct = float(det_stats["pct"])
    other_pct = float(other_stats["pct"])

    drastic_mismatch = det_pct <= 30.0 and other_pct >= (det_pct + 25.0)
    if drastic_mismatch:
        if detected_source != "qr" and float(detection_confidence) < 0.75:
            return {
                "selected_variant": other_v,
                "variant_source": "auto_switched",
                "variant_undetected": False,
                "mismatch_warning": None,
                "auto_switched_from": norm_det,
                "scores": scores,
            }
        warning = (
            f"⚠️ Ehtimol Variant {other_v} "
            f"(V{norm_det}: {int(det_stats['score'])}/{int(det_stats['total'])} "
            f"vs V{other_v}: {int(other_stats['score'])}/{int(other_stats['total'])})"
        )
        return {
            "selected_variant": norm_det,
            "variant_source": detected_source,
            "variant_undetected": False,
            "mismatch_warning": warning,
            "auto_switched_from": None,
            "scores": scores,
        }

    return {
        "selected_variant": norm_det,
        "variant_source": detected_source,
        "variant_undetected": False,
        "mismatch_warning": None,
        "auto_switched_from": None,
        "scores": scores,
    }


def classify_closed_questions(
    warped_bgr: np.ndarray, template_map: dict
) -> dict:
    """Classify every closed (MCQ) bubble from ``template_map``.

    Uses both absolute dark-pixel fill ratio and **row-relative contrast gap**
    (local background subtraction per bubble compared against the row's
    unmarked baseline) so light pen/pencil ink and dim/uneven lighting still
    grade accurately while preserving ``double_mark`` and partial-dot
    ``low_confidence`` detection.
    """
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)
    norm = normalize_illumination(gray)

    answers: dict[str, dict] = {}
    anomalies: list[dict] = []

    closed = template_map.get("closed_questions", {}) or {}
    for q, info in closed.items():
        bubbles = info.get("bubbles", {}) or {}

        fills: dict[str, float] = {}
        soft_covs: dict[str, float] = {}
        mean_drops: dict[str, float] = {}
        for opt, (cxn, cyn, rn) in bubbles.items():
            cx = int(_denorm_x(cxn))
            cy = int(_denorm_y(cyn))
            r = max(1, int(rn * W_PX))
            hard_f, soft_c, m_drop = _bubble_contrast_metrics(norm, cx, cy, r)
            fills[opt] = hard_f
            soft_covs[opt] = soft_c
            mean_drops[opt] = m_drop

        if not fills:
            answers[q] = {
                "selected": None,
                "state": "blank",
                "confidence": 0.0,
                "fills": {},
            }
            anomalies.append({"question": q, "type": "blank", "fills": {}})
            continue

        # Row-relative contrast calibration (subtract row baseline darkness).
        row_baseline = min(mean_drops.values())
        rel_contrast = {
            opt: max(0.0, mean_drops[opt] - row_baseline) for opt in fills
        }
        rel_ranked = sorted(
            rel_contrast.items(), key=lambda kv: (kv[1], soft_covs[kv[0]]), reverse=True
        )
        best_rel_opt, best_rel = rel_ranked[0]
        second_rel_opt, second_rel = (
            rel_ranked[1] if len(rel_ranked) > 1 else (None, 0.0)
        )
        rel_gap = best_rel - second_rel

        ranked = sorted(fills.items(), key=lambda kv: kv[1], reverse=True)
        best_opt, best_fill = ranked[0]
        second_fill = ranked[1][1] if len(ranked) > 1 else 0.0
        gap = best_fill - second_fill
        n_filled = sum(1 for f in fills.values() if f >= DOUBLE_MARK_THRESHOLD)
        n_soft_filled = sum(
            1
            for opt in fills
            if soft_covs[opt] >= 0.58 and mean_drops[opt] >= 0.14
        )

        # Row-relative light-ink full-bubble fill:
        # Full bubble shaded lightly (high soft coverage across core + clear
        # row-relative contrast gap vs runner-up, while runner-up stays clean).
        second_soft = soft_covs[second_rel_opt] if second_rel_opt is not None else 0.0
        second_hard_rel = fills[second_rel_opt] if second_rel_opt is not None else 0.0
        is_row_relative_fill = (
            soft_covs[best_rel_opt] >= 0.58
            and mean_drops[best_rel_opt] >= 0.14
            and rel_gap >= 0.11
            and second_soft < 0.35
            and second_hard_rel < DOUBLE_MARK_THRESHOLD
        )

        state: str
        selected: str | None = None
        confidence = best_fill

        if n_filled >= 2 or n_soft_filled >= 2:
            state = "double_mark"
            anomalies.append(
                {"question": q, "type": "double_mark", "fills": fills}
            )
        elif best_fill >= FILLED_THRESHOLD and gap >= LOW_CONFIDENCE_GAP:
            state = "filled"
            selected = best_opt
        elif is_row_relative_fill:
            state = "filled"
            selected = best_rel_opt
            confidence = min(
                0.95,
                max(best_fill, 0.50 * soft_covs[best_rel_opt] + 1.25 * rel_gap),
            )
        elif best_fill < BLANK_THRESHOLD:
            state = "blank"
            anomalies.append({"question": q, "type": "blank", "fills": fills})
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


def crop_header_variant_box(warped_bgr: np.ndarray) -> bytes | None:
    """Crop only the top-right Variant badge region for low-token Vision OCR fallback."""
    if warped_bgr is None or warped_bgr.size == 0:
        return None
    h, w = warped_bgr.shape[:2]
    x1 = max(0, int(w * 0.72))
    x2 = min(w, int(w * 0.94))
    y1 = max(0, int(h * 0.04))
    y2 = min(h, int(h * 0.11))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = warped_bgr[y1:y2, x1:x2]
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return buf.tobytes() if ok else None


def _enhance_header_for_ocr(crop_bgr: np.ndarray) -> np.ndarray:
    """Trim dark outer table margins and apply fast LAB CLAHE for crisp name OCR.

    Lightweight (<5 ms on CPU): keeps at least 55% of width/height so printed
    headers and handwritten names are never clipped even on dark scans.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return crop_bgr
    h, w = crop_bgr.shape[:2]
    if h < 40 or w < 40:
        return crop_bgr

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    inner = gray[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)]
    paper_med = float(np.median(inner)) if inner.size else 200.0

    # Trim dark desk/table border bands when paper is noticeably brighter than border.
    dark_thr = paper_med - 40.0
    if paper_med >= 130.0 and dark_thr > 40.0:
        col_bright = np.percentile(gray, 70, axis=0) >= dark_thr
        row_bright = np.percentile(gray, 70, axis=1) >= dark_thr
        xs = np.flatnonzero(col_bright)
        ys = np.flatnonzero(row_bright)
        x1, x2 = (int(xs[0]), int(xs[-1]) + 1) if xs.size else (0, w)
        y1, y2 = (int(ys[0]), int(ys[-1]) + 1) if ys.size else (0, h)
        # Only crop when trimmed area still retains the majority of the header strip.
        if (x2 - x1) >= int(w * 0.55) and (y2 - y1) >= int(h * 0.55):
            crop_bgr = crop_bgr[y1:y2, x1:x2]

    # Gentle local contrast enhancement helps faint pencil/pen names on shadowed paper.
    if float(gray.std()) >= 3.0 and float(gray.min()) < float(gray.max()):
        lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        l_enh = clahe.apply(l_chan)
        crop_bgr = cv2.cvtColor(cv2.merge((l_enh, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    return crop_bgr


def crop_external_header_variant(
    image_bgr: np.ndarray, *, top_ratio: float = 0.45
) -> bytes | None:
    """Lock 2: top header strip crop for external/BMB Variant & Name OCR.

    Uses ``top_ratio=0.45`` by default to capture the ``ISM VA FAMILIYA`` row
    across BMB layout variations, with lightweight dark-table margin trimming
    and LAB CLAHE contrast enhancement.
    """
    if image_bgr is None or image_bgr.size == 0:
        return None
    h, w = image_bgr.shape[:2]
    ratio = max(0.05, min(1.0, float(top_ratio)))
    y2 = max(1, int(h * ratio))
    crop = image_bgr[0:y2, 0:w]
    if crop.size == 0:
        return None
    if crop.shape[1] > 1400:
        scale = 1400.0 / float(crop.shape[1])
        crop = cv2.resize(
            crop,
            (1400, max(1, round(crop.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    crop = _enhance_header_for_ocr(crop)
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return buf.tobytes() if ok else None


def detect_bubble_grid_bbox(
    image_bgr: np.ndarray,
) -> tuple[int, int, int, int, int] | None:
    """Locate the closed-MCQ bubble grid on any external sheet layout.

    Returns ``(x1, y1, x2, y2, split_x)`` in original pixel coords, where
    ``split_x`` is the widest white vertical gap between bubble column groups
    (a safe left/right split that never cuts a column). Returns ``None`` when no
    convincing bubble grid (>= 24 row-aligned round marks) is found, so callers
    can fall back to percentage crops.

    Layout-independent: works for 4-column x 9-row BMB (45q), 2-column x 15-row
    (30q) and 3-column generated sheets alike, because it measures the actual
    bubble positions instead of assuming fixed page percentages.
    """
    if image_bgr is None or image_bgr.size == 0:
        return None
    h0, w0 = image_bgr.shape[:2]
    if h0 < 200 or w0 < 150:
        return None
    scale = 1200.0 / float(max(h0, w0))
    if scale < 1.0:
        small = cv2.resize(
            image_bgr, (max(1, int(w0 * scale)), max(1, int(h0 * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = image_bgr
        scale = 1.0
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    norm = normalize_illumination(gray)
    ink = (norm < 170).astype(np.uint8) * 255
    sh, sw = ink.shape[:2]
    img_area = float(sh * sw)
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    cands: list[tuple[float, float, float]] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < img_area * 0.00003 or area > img_area * 0.0015:
            continue
        peri = float(cv2.arcLength(cnt, True))
        if peri <= 0:
            continue
        circularity = 4.0 * math.pi * area / (peri * peri)
        if not (0.55 <= circularity <= 1.35):
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bh <= 0 or not (0.7 <= bw / float(bh) <= 1.4):
            continue
        cands.append((x + bw / 2.0, y + bh / 2.0, math.sqrt(area / math.pi)))
    if len(cands) < 24:
        return None
    rmed = float(np.median([c[2] for c in cands]))
    cands = [c for c in cands if 0.6 * rmed <= c[2] <= 1.6 * rmed]
    if len(cands) < 24:
        return None

    # Keep only marks that sit in a horizontal row of >= 4 similar marks
    # (bubble rows); isolated round handwriting digits are rejected.
    kept: list[tuple[float, float, float]] = []
    for cx, cy, r in cands:
        neighbours = 0
        for ox, oy, _ in cands:
            if ox == cx and oy == cy:
                continue
            # Bubble pitch is ~2-6 radii; QR-module pitch (~1 radius) is rejected.
            if abs(oy - cy) <= rmed * 0.9 and rmed * 2.0 <= abs(ox - cx) <= rmed * 6.0:
                neighbours += 1
                if neighbours >= 3:
                    break
        if neighbours >= 3:
            kept.append((cx, cy, r))
    if len(kept) < 24:
        return None
    row_ys = sorted({round(cy / (rmed * 1.5)) for _, cy, _ in kept})
    if len(row_ys) < 4:
        return None

    xs = [c[0] for c in kept]
    ys = [c[1] for c in kept]
    pad = rmed * 1.8
    x1 = max(0.0, min(xs) - pad)
    y1 = max(0.0, min(ys) - pad)
    x2 = min(float(sw), max(xs) + pad)
    y2 = min(float(sh), max(ys) + pad)

    # Cluster bubble x centres into columns; split at the widest inter-column gap.
    col_centers: list[float] = []
    for cx in sorted(xs):
        if col_centers and cx - col_centers[-1] <= rmed * 2.0:
            col_centers[-1] = (col_centers[-1] + cx) / 2.0
        else:
            col_centers.append(cx)
    split = (x1 + x2) / 2.0
    if len(col_centers) >= 2:
        best_gap = -1.0
        for i in range(len(col_centers) - 1):
            gap = col_centers[i + 1] - col_centers[i]
            mid = (col_centers[i] + col_centers[i + 1]) / 2.0
            # prefer widest gap; tie-break towards the page centre
            score = gap - abs(mid - (x1 + x2) / 2.0) * 0.01
            if score > best_gap:
                best_gap = score
                split = mid
    inv = 1.0 / scale
    return (
        int(x1 * inv), int(y1 * inv), int(x2 * inv), int(y2 * inv), int(split * inv),
    )


def crop_external_bmb_regions(
    image_bgr: np.ndarray, *, max_edge: int = 1800
) -> dict[str, bytes]:
    """Split an external BMB/abiturient sheet into focused high-resolution regions.

    When the bubble grid is detectable (any column/row layout), crops are derived
    from the measured grid so no question row is ever cut off:

    1. ``"header"``    — page top .. just above the bubble grid (Name + Variant)
    2. ``"mcq_left"``  — bubble grid band, left of the widest column gap
    3. ``"mcq_right"`` — bubble grid band, right of the widest column gap
    4. ``"open"``      — just below the bubble grid .. page bottom (handwritten)

    Falls back to the legacy percentage bands (header 0-36%, mcq 14-66% split
    54%/46%, open 38-97%) only when no bubble grid is found.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {}
    h, w = image_bgr.shape[:2]
    if h < 100 or w < 100:
        return {}

    def _encode(crop: np.ndarray, min_edge: int = 0) -> bytes:
        if crop.size == 0:
            return b""
        ch, cw = crop.shape[:2]
        m = max(ch, cw)
        if m > max_edge:
            scale = float(max_edge) / float(m)
            crop = cv2.resize(
                crop,
                (max(1, round(cw * scale)), max(1, round(ch * scale))),
                interpolation=cv2.INTER_AREA,
            )
        elif min_edge and m < min_edge:
            scale = min(2.0, float(min_edge) / float(m))
            crop = cv2.resize(
                crop,
                (max(1, round(cw * scale)), max(1, round(ch * scale))),
                interpolation=cv2.INTER_CUBIC,
            )
        ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        return buf.tobytes() if ok else b""

    grid = detect_bubble_grid_bbox(image_bgr)
    if grid is not None:
        _, gy1, _, gy2, split_x = grid
        vpad = max(6, int(h * 0.015))
        header_bottom = max(int(h * 0.12), gy1 - int(h * 0.03))
        mcq_top = max(0, gy1 - vpad)
        mcq_bottom = min(h, gy2 + vpad)
        overlap = max(8, int(w * 0.02))
        left_x2 = min(w, split_x + overlap)
        right_x1 = max(0, split_x - overlap)
        open_top = min(h - 1, gy2 + max(4, int(h * 0.008)))
        specs = {
            "header": image_bgr[0 : max(1, header_bottom), 0:w],
            "mcq_left": image_bgr[mcq_top:mcq_bottom, 0:left_x2],
            "mcq_right": image_bgr[mcq_top:mcq_bottom, right_x1:w],
            "open": image_bgr[open_top : max(open_top + 1, int(h * 0.98)), 0:w],
        }
        return {
            "header": _encode(specs["header"]),
            "mcq_left": _encode(specs["mcq_left"], min_edge=1400),
            "mcq_right": _encode(specs["mcq_right"], min_edge=1400),
            "open": _encode(specs["open"]),
        }

    specs = {
        "header": image_bgr[0 : max(1, int(h * 0.36)), 0:w],
        "mcq_left": image_bgr[
            int(h * 0.14) : max(int(h * 0.14) + 1, int(h * 0.66)),
            0 : max(1, int(w * 0.54)),
        ],
        "mcq_right": image_bgr[
            int(h * 0.14) : max(int(h * 0.14) + 1, int(h * 0.66)),
            int(w * 0.46) : w,
        ],
        "open": image_bgr[
            int(h * 0.38) : max(int(h * 0.38) + 1, int(h * 0.97)),
            0:w,
        ],
    }
    return {k: _encode(crop) for k, crop in specs.items()}


def upscale_and_sharpen_crop(crop_bgr: np.ndarray, scale: int = 2) -> bytes:
    """Upscale (default 2x cubic) and apply unsharp mask sharpening for second-pass OCR."""
    if crop_bgr is None or crop_bgr.size == 0:
        return b""
    s = max(1, int(scale))
    h, w = crop_bgr.shape[:2]
    up = (
        cv2.resize(crop_bgr, (w * s, h * s), interpolation=cv2.INTER_CUBIC)
        if s > 1
        else crop_bgr.copy()
    )
    blurred = cv2.GaussianBlur(up, (0, 0), 1.2)
    sharpened = cv2.addWeighted(up, 1.6, blurred, -0.6, 0)
    ok, buf = cv2.imencode(".jpg", sharpened, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return buf.tobytes() if ok else b""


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
    *,
    variant: str | None = None,
    is_external: bool = False,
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
    raw_variant = variant if variant is not None else grading_result.get("variant")
    variant_str = parse_variant_label(raw_variant)
    if variant_str:
        banner_text = (
            f"{student_name} | Variant: {variant_str} | "
            f"{score_str}/{total_str} ({pct_str}%)"
        )
    else:
        banner_text = f"{student_name} | {score_str}/{total_str} ({pct_str}%)"
    banner_h = 44
    font_scale = max(0.45, min(0.85, 0.75 * (annotated.shape[1] / float(W_PX))))
    max_text_w = max(120, annotated.shape[1] - 24)
    (tw, _), _ = cv2.getTextSize(banner_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
    if tw > max_text_w and tw > 0:
        font_scale = max(0.38, font_scale * (max_text_w / float(tw)))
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

    # ---- Bubble annotations (strictly ONLY for genuine ArUco sheets) -----
    # Visual verdict per question:
    #   green  -> marked answer is correct (or unverifiable, no key given)
    #   red    -> marked answer differs from the answer key
    #   amber  -> uncertain / low-confidence / double-marked / blank
    closed = {} if is_external else ((template_map or {}).get("closed_questions", {}) or {})
    for q, info in closed.items():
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

    # ---- External non-ArUco summary footer (non-overlapping below sheet) --
    if (is_external or not closed) and per_question:
        annotated = _draw_external_summary_overlay(annotated, per_question, grading_result)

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
) -> np.ndarray:
    """Append a crisp non-overlapping dark summary footer panel below an external sheet."""
    _, w = annotated.shape[:2]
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
        return annotated

    n_cols = max(3, min(6, w // 175))
    row_h = 26
    n_rows = max(1, math.ceil(len(items) / n_cols))
    max_rows = 12
    visible = items[: n_cols * max_rows]
    n_rows = max(1, math.ceil(len(visible) / n_cols))

    pad_y = 14
    strip_h = n_rows * row_h + pad_y * 2
    footer = np.full((strip_h, w, 3), (20, 25, 35), dtype=np.uint8)
    # Subtle top divider line between sheet and footer
    cv2.line(footer, (0, 0), (w, 0), (56, 189, 248), 2)

    col_w = max(120, (w - 24) // n_cols)
    font_scale = max(0.38, min(0.54, 0.46 * (w / float(W_PX))))
    for idx, (label, color) in enumerate(visible):
        r_idx = idx // n_cols
        c_idx = idx % n_cols
        tx = 12 + c_idx * col_w
        ty = pad_y + 18 + r_idx * row_h
        if ty < strip_h - 4:
            cv2.putText(
                footer,
                label,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                1,
                cv2.LINE_AA,
            )

    return np.vstack([annotated, footer])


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
