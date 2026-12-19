"""Phase 1 — Dynamic A4 answer-sheet ("Titul Varaq") PDF generator.

Produces a printable A4 answer sheet for any dynamic ``sections`` layout, embeds
four ArUco corner markers (DICT_4X4_50) for perspective-warping, a QR code
carrying the exam id, an "ISM VA FAMILIYA:" handwriting box, and bubble /
handwriting boxes for every question. Returns a normalized ``template_map``
(``[0.0 .. 1.0]`` relative to the ArUco marker-center rectangle) that OpenCV
can use to warp scanned sheets back to the canonical 1240 x 1754 px reference.

Canonical warp reference: A4 = 210 mm x 297 mm rendered at 150 DPI =
1240 x 1754 px.  All drawing is done in pixel units then scaled to PDF points
(1 px = 72/150 pt).
"""

from __future__ import annotations

import io
import json
import math
import re

import cv2
import numpy as np
import qrcode
from PIL import Image
from reportlab.lib.colors import HexColor, black, white
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

# ---------------------------------------------------------------------------
# Canonical A4 reference (150 DPI)
# ---------------------------------------------------------------------------

DPI = 150
MM_PER_INCH = 25.4

W_PX, H_PX = 1240, 1754                # A4 @ 150 DPI
SCALE = 72.0 / DPI                     # PDF points per pixel
W_PT, H_PT = W_PX * SCALE, H_PX * SCALE

MARGIN_MM = 12
MARGIN_PX = int(round(MARGIN_MM * DPI / MM_PER_INCH))   # ~71 px

MARKER_SIZE_PX = 48
MARKER_HALF = MARKER_SIZE_PX // 2

# ArUco marker IDs -> corner (top-down pixel center).
# Marker-centre rectangle defines the normalized [0,1] coordinate space.
MARKER_CENTERS = {
    0: (MARGIN_PX, MARGIN_PX),                            # top-left
    1: (W_PX - MARGIN_PX, MARGIN_PX),                     # top-right
    2: (W_PX - MARGIN_PX, H_PX - MARGIN_PX),              # bottom-right
    3: (MARGIN_PX, H_PX - MARGIN_PX),                     # bottom-left
}

SECTION_TYPES = {"mcq_4", "mcq_6", "open_single", "open_ab"}
MCQ4_OPTS = ["A", "B", "C", "D"]
MCQ6_OPTS = ["A", "B", "C", "D", "E", "F"]

# Section layout constants (pixel units).
SECTION_GAP = 16
ROW_HEIGHT = {"mcq_4": 44, "mcq_6": 44, "open_single": 36, "open_ab": 46}
COLUMNS = {"mcq_4": 3, "mcq_6": 2, "open_single": 2, "open_ab": 2}

CONTENT_X0 = MARGIN_PX
CONTENT_X1 = W_PX - MARGIN_PX
CONTENT_WIDTH = CONTENT_X1 - CONTENT_X0
HEADER_BOTTOM = 220          # top-down px; sections start below this
PAGE_BOTTOM_LIMIT = H_PX - MARGIN_PX - 30


def _pt(px: float) -> float:
    return px * SCALE


def _ry(y_top_px: float) -> float:
    """Convert a top-down pixel y to reportlab's bottom-up point y."""
    return H_PT - y_top_px * SCALE


def _norm_x(px: float) -> float:
    return (px - MARGIN_PX) / (W_PX - 2 * MARGIN_PX)


def _norm_y(py: float) -> float:
    return (py - MARGIN_PX) / (H_PX - 2 * MARGIN_PX)


def _denorm_x(xn: float) -> float:
    return MARGIN_PX + xn * (W_PX - 2 * MARGIN_PX)


def _denorm_y(yn: float) -> float:
    return MARGIN_PX + yn * (H_PX - 2 * MARGIN_PX)


# ---------------------------------------------------------------------------
# Image assets (ArUco markers, QR code)
# ---------------------------------------------------------------------------

_ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def _aruco_array(marker_id: int, size_px: int = MARKER_SIZE_PX) -> np.ndarray:
    """Return a BGR ArUco marker (black modules on white background)."""
    marker = cv2.aruco.generateImageMarker(
        _ARUCO_DICT, marker_id, size_px, borderBits=1
    )
    if marker.ndim == 2:
        marker = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    return marker


def _aruco_png_bytes(marker_id: int, size_px: int = MARKER_SIZE_PX) -> io.BytesIO:
    arr = _aruco_array(marker_id, size_px)
    pil = Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    buf.seek(0)
    return buf


def _qr_array(data: str, size_px: int = 70) -> np.ndarray:
    qr = qrcode.QRCode(version=1, box_size=4, border=2)
    qr.add_data(data)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    img = img.resize((size_px, size_px), Image.Resampling.LANCZOS)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# Drawing helpers (reportlab vector canvas)
# ---------------------------------------------------------------------------

def _draw_text(c, x_px: float, y_top_px: float, text: str, font: str = "Helvetica",
               size: int = 11, color=black, centre: bool = False) -> None:
    c.setFont(font, size)
    c.setFillColor(color)
    x_pt = _pt(x_px)
    y_pt = _ry(y_top_px + size * 0.35)   # nudge baseline so text sits near y_top
    if centre:
        c.drawCentredString(x_pt, y_pt, text)
    else:
        c.drawString(x_pt, y_pt, text)


def _draw_rect(c, x1: float, y1_top: float, x2: float, y2_top: float,
               stroke=black, fill=None, lw: float = 1.0) -> None:
    c.setStrokeColor(stroke)
    c.setLineWidth(lw)
    if fill is not None:
        c.setFillColor(fill)
    else:
        c.setFillColor(white)
    x_pt = _pt(x1)
    y_pt = _ry(y2_top)                       # bottom edge (top-down y2 is lower)
    c.rect(x_pt, y_pt, _pt(x2 - x1), _pt(y2_top - y1_top), stroke=1, fill=1)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _normalize_sheet_variant(variant: str | int | None) -> str:
    raw = str(variant or "1").strip()
    if raw.lower().startswith("v") and raw[1:].isdigit():
        raw = raw[1:]
    return raw if raw else "1"


def _validate_sections(sections: list[dict]) -> None:
    for section in sections:
        stype = section.get("type")
        if stype not in SECTION_TYPES:
            raise ValueError(
                f"Noto'g'ri bo'lim turi: {stype!r}. "
                f"Qabul qilinadiganlar: {sorted(SECTION_TYPES)}"
            )
        if "start" not in section or "end" not in section:
            raise ValueError(f"Bo'limda 'start'/'end' yo'q: {section!r}")


def _draw_exam_sheet_page(
    c: canvas.Canvas,
    exam_id: int,
    title: str,
    group_name: str | None,
    sections: list[dict],
    variant: str | int = "1",
) -> dict:
    """Render one A4 answer-sheet page onto ``c`` and return ``template_map``."""
    variant_str = _normalize_sheet_variant(variant)

    c.setFillColor(white)
    c.rect(0, 0, W_PT, H_PT, stroke=0, fill=1)

    template_map: dict = {
        "name_box": None,
        "closed_questions": {},
        "open_questions": {},
    }

    # ---- ArUco markers at the four corners ------------------------------
    for mid, (mx, my) in MARKER_CENTERS.items():
        buf = _aruco_png_bytes(mid, MARKER_SIZE_PX)
        x_pt = _pt(mx - MARKER_HALF)
        y_pt = _ry(my + MARKER_HALF)   # bottom edge of the marker image
        w_pt = _pt(MARKER_SIZE_PX)
        c.drawImage(ImageReader(buf), x_pt, y_pt, w_pt, w_pt)

    # ---- Header ----------------------------------------------------------
    title_x = MARGIN_PX + 70
    _draw_text(c, title_x, 108, title, font="Helvetica-Bold", size=16)
    if group_name:
        _draw_text(c, title_x, 134, f"Guruh: {group_name}", font="Helvetica", size=11)

    qr_size = 94
    qr_x = (W_PX - qr_size) // 2
    qr_y = 54
    qr_payload = json.dumps({"exam_id": exam_id, "v": 1, "variant": variant_str})
    qr_img = _qr_array(qr_payload, qr_size)
    qr_pil = Image.fromarray(cv2.cvtColor(qr_img, cv2.COLOR_BGR2RGB))
    qr_buf = io.BytesIO()
    qr_pil.save(qr_buf, format="PNG")
    qr_buf.seek(0)
    c.drawImage(
        ImageReader(qr_buf),
        _pt(qr_x),
        _ry(qr_y + qr_size),
        _pt(qr_size),
        _pt(qr_size),
    )
    _draw_text(c, qr_x, qr_y - 8, "QR", font="Helvetica", size=7, color=HexColor("#888888"))

    # Bold, unmistakable Variant badge in the top-right header.
    badge_x1 = W_PX - MARGIN_PX - 230
    badge_x2 = W_PX - MARGIN_PX - 60
    badge_y1, badge_y2 = 96, 142
    _draw_rect(
        c,
        badge_x1,
        badge_y1,
        badge_x2,
        badge_y2,
        stroke=black,
        fill=HexColor("#EFEFEF"),
        lw=2.4,
    )
    _draw_text(
        c,
        (badge_x1 + badge_x2) / 2.0,
        badge_y1 + 21,
        f"Variant: {variant_str}",
        font="Helvetica-Bold",
        size=16,
        color=black,
        centre=True,
    )

    # Name box: wide bordered box with drop-out baseline.
    name_x1 = MARGIN_PX + 60
    name_x2 = W_PX - MARGIN_PX - 60
    name_y1, name_y2 = 152, 202
    _draw_rect(c, name_x1, name_y1, name_x2, name_y2,
               stroke=HexColor("#444444"), fill=white, lw=1.4)
    _draw_text(c, name_x1 + 10, name_y1 + 8, "ISM VA FAMILIYA:",
               font="Helvetica-Bold", size=11)
    # light-gray drop-out baseline inside the box
    c.setStrokeColor(HexColor("#cccccc"))
    c.setLineWidth(1.0)
    c.line(_pt(name_x1 + 12), _ry(name_y2 - 14), _pt(name_x2 - 12), _ry(name_y2 - 14))

    template_map["name_box"] = [
        _norm_x(name_x1), _norm_y(name_y1), _norm_x(name_x2), _norm_y(name_y2),
    ]

    # ---- Sections --------------------------------------------------------
    y_cursor = HEADER_BOTTOM

    for section in sections:
        stype = section["type"]
        start = int(section["start"])
        end = int(section["end"])
        cols = COLUMNS[stype]
        row_h = ROW_HEIGHT[stype]
        col_w = CONTENT_WIDTH / cols
        questions = list(range(start, end + 1))
        n_rows = math.ceil(len(questions) / cols)

        section_h = n_rows * row_h + SECTION_GAP
        if y_cursor + section_h > PAGE_BOTTOM_LIMIT:
            raise ValueError(
                "Sahifadan oshib ketdi: bo'limlar bironta A4 sahifaga sig'maydi. "
                f"Yetadigan joy tugadi {y_cursor}pxda."
            )

        qi = 0
        for _row in range(n_rows):
            row_top = y_cursor
            for _col in range(cols):
                if qi >= len(questions):
                    break
                q = questions[qi]
                qi += 1
                cx0 = CONTENT_X0 + _col * col_w

                if stype == "mcq_4":
                    _render_mcq(c, template_map, cx0, row_top, row_h, q, MCQ4_OPTS)
                elif stype == "mcq_6":
                    _render_mcq(c, template_map, cx0, row_top, row_h, q, MCQ6_OPTS)
                elif stype == "open_single":
                    _render_open_single(c, template_map, cx0, row_top, row_h, q, col_w)
                elif stype == "open_ab":
                    _render_open_ab(c, template_map, cx0, row_top, row_h, q, col_w)

            y_cursor += row_h
        y_cursor += SECTION_GAP

    c.showPage()
    return template_map


def generate_exam_sheet(
    exam_id: int,
    title: str,
    group_name: str | None,
    sections: list[dict],
    output_pdf_path: str,
    *,
    variant: str | int = "1",
) -> dict:
    """Generate a single-page dynamic A4 answer sheet PDF for ``variant``.

    Returns the normalized ``template_map``:
        {
          "name_box": [x1, y1, x2, y2],
          "closed_questions": {"1": {"type": "mcq_4", "bubbles": {"A": [cx, cy, r], ...}}},
          "open_questions": {"36a": [x1, y1, x2, y2], ...},
        }
    All coordinates are normalized to [0.0, 1.0] relative to the ArUco
    marker-centre rectangle.
    """
    _validate_sections(sections)
    c = canvas.Canvas(output_pdf_path, pagesize=(W_PT, H_PT))
    try:
        template_map = _draw_exam_sheet_page(
            c, exam_id, title, group_name, sections, variant=variant
        )
    except ValueError:
        c.save()
        raise
    c.save()
    return template_map


def generate_multi_variant_sheets(
    exam_id: int,
    title: str,
    group_name: str | None,
    sections: list[dict],
    output_pdf_path: str,
    variants: list[str] | tuple[str, ...] = ("1", "2"),
) -> dict:
    """Generate a multi-page A4 PDF with one page per requested variant.

    Each page embeds its own ``{"exam_id", "v", "variant"}`` QR code and a bold
    ``Variant: N`` header badge. Returns the shared normalized ``template_map``.
    """
    _validate_sections(sections)
    variant_list = [_normalize_sheet_variant(v) for v in (variants or ("1", "2"))]
    if not variant_list:
        variant_list = ["1"]

    c = canvas.Canvas(output_pdf_path, pagesize=(W_PT, H_PT))
    template_map: dict = {}
    try:
        for v in variant_list:
            template_map = _draw_exam_sheet_page(
                c, exam_id, title, group_name, sections, variant=v
            )
    except ValueError:
        c.save()
        raise
    c.save()
    return template_map


def _render_mcq(c, template_map, cx0, row_top, row_h, q, options) -> None:
    by = row_top + row_h / 2.0            # bubble centre y (top-down)
    _draw_text(c, cx0 + 6, by - 3, str(q), font="Helvetica-Bold", size=10)
    template_map["closed_questions"][str(q)] = {"type": f"mcq_{len(options)}", "bubbles": {}}

    bx_start = cx0 + 46
    pitch = 30.0
    r = 9.0
    for i, opt in enumerate(options):
        bx = bx_start + i * pitch
        c.circle(_pt(bx), _ry(by), _pt(r), stroke=1, fill=0)
        # small option letter centred inside the bubble
        c.setFont("Helvetica", 8)
        c.setFillColor(black)
        c.drawCentredString(_pt(bx), _ry(by + 2.5), opt)
        template_map["closed_questions"][str(q)]["bubbles"][opt] = [
            _norm_x(bx), _norm_y(by), r / W_PX,
        ]


def _render_open_single(c, template_map, cx0, row_top, row_h, q, col_w) -> None:
    _draw_text(c, cx0 + 6, row_top + row_h / 2.0 - 3, str(q),
               font="Helvetica-Bold", size=10)
    box_w = 120.0
    box_h = 22.0
    x2 = cx0 + col_w - 8
    x1 = x2 - box_w
    y1 = row_top + 6
    y2 = y1 + box_h
    _draw_rect(c, x1, y1, x2, y2, stroke=HexColor("#666666"), fill=white, lw=1.0)
    key = str(q)
    template_map["open_questions"][key] = [
        _norm_x(x1), _norm_y(y1), _norm_x(x2), _norm_y(y2),
    ]


def _render_open_ab(c, template_map, cx0, row_top, row_h, q, col_w) -> None:
    _draw_text(c, cx0 + 6, row_top + row_h / 2.0 - 6, str(q),
               font="Helvetica-Bold", size=10)
    box_w = 62.0
    box_h = 20.0
    gap = 8.0
    y1 = row_top + 6
    y2 = y1 + box_h
    # b) box on the far right, a) box just to its left
    x2b = cx0 + col_w - 8
    x1b = x2b - box_w
    x2a = x1b - gap
    x1a = x2a - box_w
    _draw_rect(c, x1a, y1, x2a, y2, stroke=HexColor("#666666"), fill=white, lw=1.0)
    _draw_rect(c, x1b, y1, x2b, y2, stroke=HexColor("#666666"), fill=white, lw=1.0)
    _draw_text(c, x1a - 16, y1 + 2, "a)", font="Helvetica", size=8,
               color=HexColor("#555555"))
    _draw_text(c, x1b - 16, y1 + 2, "b)", font="Helvetica", size=8,
               color=HexColor("#555555"))
    key = str(q)
    template_map["open_questions"][f"{key}a"] = [
        _norm_x(x1a), _norm_y(y1), _norm_x(x2a), _norm_y(y2),
    ]
    template_map["open_questions"][f"{key}b"] = [
        _norm_x(x1b), _norm_y(y1), _norm_x(x2b), _norm_y(y2),
    ]


def render_synthetic_sheet(
    exam_id: int,
    sections: list[dict],
    template_map: dict,
    filled_answers: dict,
    student_name_text: str,
    defects: list[dict] | None = None,
    *,
    variant: str | int = "1",
) -> np.ndarray:
    """Draw a synthetic 1240 x 1754 BGR answer-sheet image for Phase 2 OMR tests.

    Draws the ArUco markers, QR code (with ``variant``), Variant badge,
    bubbles/boxes, fills the provided answers, writes the student name into
    ``name_box`` and applies optional defects. Returns a ``np.ndarray`` of
    shape ``(1754, 1240, 3)``.
    """
    variant_str = _normalize_sheet_variant(variant)
    defects = defects or []
    img = np.full((H_PX, W_PX, 3), 255, dtype=np.uint8)

    # ArUco markers at the corners.
    for mid, (mx, my) in MARKER_CENTERS.items():
        marker = _aruco_array(mid, MARKER_SIZE_PX)
        y0, x0 = my - MARKER_HALF, mx - MARKER_HALF
        img[y0:y0 + MARKER_SIZE_PX, x0:x0 + MARKER_SIZE_PX] = marker

    # Bold Variant badge in the top-right header.
    badge_x1 = W_PX - MARGIN_PX - 230
    badge_x2 = W_PX - MARGIN_PX - 60
    badge_y1, badge_y2 = 96, 142
    cv2.rectangle(img, (badge_x1, badge_y1), (badge_x2, badge_y2), (239, 239, 239), -1)
    cv2.rectangle(img, (badge_x1, badge_y1), (badge_x2, badge_y2), (0, 0, 0), 3)
    cv2.putText(
        img,
        f"Variant: {variant_str}",
        (badge_x1 + 14, badge_y1 + 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 0, 0),
        2,
    )

    # Name box + student name.
    if template_map.get("name_box"):
        x1n, y1n, x2n, y2n = template_map["name_box"]
        x1, y1 = int(_denorm_x(x1n)), int(_denorm_y(y1n))
        x2, y2 = int(_denorm_x(x2n)), int(_denorm_y(y2n))
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 2)
        cv2.line(img, (x1 + 12, y2 - 14), (x2 - 12, y2 - 14), (204, 204, 204), 1)
        cv2.putText(img, student_name_text, (x1 + 14, y1 + 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

    # Closed bubbles.
    for q, info in template_map.get("closed_questions", {}).items():
        for opt, (cxn, cyn, rn) in info["bubbles"].items():
            cx, cy = int(_denorm_x(cxn)), int(_denorm_y(cyn))
            r = max(1, int(rn * W_PX))
            cv2.circle(img, (cx, cy), r, (0, 0, 0), 2)
            if filled_answers.get(q) == opt:
                cv2.circle(img, (cx, cy), r, (0, 0, 0), -1)

    # Open handwriting boxes.
    for key, (x1n, y1n, x2n, y2n) in template_map.get("open_questions", {}).items():
        x1, y1 = int(_denorm_x(x1n)), int(_denorm_y(y1n))
        x2, y2 = int(_denorm_x(x2n)), int(_denorm_y(y2n))
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 2)
        if key in filled_answers:
            cv2.putText(img, str(filled_answers[key]), (x1 + 8, y1 + 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    # ---- Defects -------------------------------------------------------
    for defect in defects:
        dtype = defect.get("type")
        if dtype == "double_mark":
            q = str(defect.get("question"))
            info = template_map.get("closed_questions", {}).get(q)
            if info:
                opts = list(info["bubbles"].items())[:2]
                for opt, (cxn, cyn, rn) in opts:
                    cx, cy = int(_denorm_x(cxn)), int(_denorm_y(cyn))
                    r = max(1, int(rn * W_PX))
                    cv2.circle(img, (cx, cy), r, (0, 0, 0), -1)
        elif dtype == "faint_mark":
            q = str(defect.get("question"))
            opt = defect.get("option")
            info = template_map.get("closed_questions", {}).get(q)
            if info and opt in info["bubbles"]:
                cxn, cyn, rn = info["bubbles"][opt]
                cx, cy = int(_denorm_x(cxn)), int(_denorm_y(cyn))
                r = max(1, int(rn * W_PX))
                cv2.circle(img, (cx, cy), r, (120, 120, 120), -1)
        elif dtype == "margin_smudge":
            cv2.circle(img, (MARGIN_PX // 2, MARGIN_PX // 2), 18, (60, 60, 60), -1)

    # ---- QR code (drawn last so nothing overlaps it) ----------------------
    qr_payload = json.dumps({"exam_id": exam_id, "v": 1, "variant": variant_str})
    qr_img = _qr_array(qr_payload, 100)
    q_h, q_w = qr_img.shape[:2]
    q_x0, q_y0 = (W_PX - q_w) // 2, MARGIN_PX
    img[q_y0:q_y0 + q_h, q_x0:q_x0 + q_w] = qr_img

    return img


# ---------------------------------------------------------------------------
# Dynamic section builders (custom counts & auto-detect from pasted key)
# ---------------------------------------------------------------------------


def parse_custom_question_spec(raw: str) -> tuple[list[dict], int, int]:
    """Parse a flexible question-count string into ``(sections, closed_count, open_count)``.

    Supported forms:
      * ``"35"`` -> 35 closed A–D (``mcq_4`` 1..35), 0 open
      * ``"25+5"`` -> 25 closed A–D (``mcq_4`` 1..25) + 5 open (``open_single`` 26..30)
      * ``"32+3+10"`` -> 32 ``mcq_4`` + 3 ``mcq_6`` + 10 ``open_single``

    Raises ``ValueError`` if invalid or outside A4 capacity (1..90 questions).
    """
    text = (raw or "").strip()
    if not text:
        raise ValueError("Savollar sonini kiriting.")

    parts = [p.strip() for p in re.split(r"\+", text) if p.strip()]
    if not parts or len(parts) > 3:
        raise ValueError("Noto'g'ri format. Masalan: 35 yoki 25+5")

    nums: list[int] = []
    for p in parts:
        if not p.isdigit():
            raise ValueError("Faqat musbat butun son kiriting (masalan: 35 yoki 25+5).")
        nums.append(int(p))

    sections: list[dict] = []
    cursor = 1
    if len(nums) == 1:
        closed_n, af_n, open_n = nums[0], 0, 0
    elif len(nums) == 2:
        closed_n, af_n, open_n = nums[0], 0, nums[1]
    else:
        closed_n, af_n, open_n = nums[0], nums[1], nums[2]

    total = closed_n + af_n + open_n
    if total <= 0:
        raise ValueError("Kamida 1 ta savol bo'lishi kerak.")
    if total > 90:
        raise ValueError("Bitta A4 varaqda ko'pi bilan 90 ta savol sig'adi.")

    if closed_n > 0:
        sections.append({"type": "mcq_4", "start": cursor, "end": cursor + closed_n - 1})
        cursor += closed_n
    if af_n > 0:
        sections.append({"type": "mcq_6", "start": cursor, "end": cursor + af_n - 1})
        cursor += af_n
    if open_n > 0:
        sections.append({"type": "open_single", "start": cursor, "end": cursor + open_n - 1})

    return sections, closed_n + af_n, open_n


def _contiguous_runs(sorted_nums: list[int]) -> list[tuple[int, int]]:
    if not sorted_nums:
        return []
    runs: list[tuple[int, int]] = []
    start = prev = sorted_nums[0]
    for n in sorted_nums[1:]:
        if n == prev + 1:
            prev = n
        else:
            runs.append((start, prev))
            start = prev = n
    runs.append((start, prev))
    return runs


def infer_sections_from_answer_key(answer_key: dict | None) -> tuple[list[dict], int, int]:
    """Infer exact ``(sections_json, closed_count, open_count)`` from a parsed answer key.

    Automatically distinguishes ``mcq_4`` (A–D), ``mcq_6`` (A–F), ``open_single``
    (``26``, ``27``), and ``open_ab`` (``36a``, ``36b``).
    """
    ak = answer_key if isinstance(answer_key, dict) else {}
    closed_dict = ak.get("closed") if isinstance(ak.get("closed"), dict) else {}
    open_dict = ak.get("open") if isinstance(ak.get("open"), dict) else {}

    closed_nums = sorted({int(q) for q in closed_dict if str(q).isdigit()})
    open_ab_nums: set[int] = set()
    open_single_nums: set[int] = set()
    for q in open_dict:
        qs = str(q).strip().lower()
        m_ab = re.match(r"^(\d+)[ab]$", qs)
        if m_ab:
            open_ab_nums.add(int(m_ab.group(1)))
        elif qs.isdigit():
            open_single_nums.add(int(qs))
    open_single_nums -= open_ab_nums

    sections: list[dict] = []
    if closed_nums:
        has_ef = any(
            str(closed_dict.get(str(n), "")).strip().upper() in ("E", "F")
            for n in closed_nums
        )
        # Canonical Milliy Sertifikat split: 1..32 A-D, 33..35 A-F
        if (
            closed_nums == list(range(1, 36))
            and open_ab_nums == set(range(36, 46))
        ):
            sections.append({"type": "mcq_4", "start": 1, "end": 32})
            sections.append({"type": "mcq_6", "start": 33, "end": 35})
        elif has_ef:
            # Split into A-D prefix and A-F tail if E/F starts later (e.g. Q33..35)
            first_ef = min(
                n
                for n in closed_nums
                if str(closed_dict.get(str(n), "")).strip().upper() in ("E", "F")
            )
            prefix = [n for n in closed_nums if n < first_ef]
            tail = [n for n in closed_nums if n >= first_ef]
            for s, e in _contiguous_runs(prefix):
                sections.append({"type": "mcq_4", "start": s, "end": e})
            for s, e in _contiguous_runs(tail):
                sections.append({"type": "mcq_6", "start": s, "end": e})
        else:
            for s, e in _contiguous_runs(closed_nums):
                sections.append({"type": "mcq_4", "start": s, "end": e})

    for s, e in _contiguous_runs(sorted(open_single_nums)):
        sections.append({"type": "open_single", "start": s, "end": e})
    for s, e in _contiguous_runs(sorted(open_ab_nums)):
        sections.append({"type": "open_ab", "start": s, "end": e})

    return sections, len(closed_nums), len(open_single_nums) + len(open_ab_nums)
