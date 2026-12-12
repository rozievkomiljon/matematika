"""Phase 2 tests for the dynamic OpenCV OMR scanner (app/services/omr_engine.py).

Uses ``render_synthetic_sheet`` from Phase 1 to build photorealistic answer
sheets, applies phone-photo distortion (perspective tilt + uneven shadow +
margin smudges), and asserts the full OMR pipeline:

  warp_sheet -> decode_qr -> classify_closed_questions ->
  crop_handwriting_regions -> annotate_and_save

Two layouts are covered:
  (1) 20 x mcq_4 + 5 x open_single
  (2) Milliy Sertifikat 45 (1-32 mcq_4, 33-35 mcq_6, 36-45 open_ab)

Plus a closed-only layout to assert the open grid returns None, and a
SheetDetectionError case for a marker-less image.
"""

import os

import cv2
import numpy as np
import pytest

from app.services.sheet_generator import (
    W_PX,
    H_PX,
    MARGIN_PX,
    generate_exam_sheet,
    render_synthetic_sheet,
    _denorm_x,
    _denorm_y,
)
from app.services.omr_engine import (
    SheetDetectionError,
    annotate_and_save,
    classify_closed_questions,
    crop_handwriting_regions,
    decode_qr,
    is_aruco_sheet_present,
    normalize_illumination,
    warp_document_fallback,
    warp_sheet,
)
from app.services.ocr_service import (
    OpenAICompatibleVisionOCR,
    _parse_json_safe,
)

# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------

def sections_20_mcq4_5_open():
    return [
        {"type": "mcq_4", "start": 1, "end": 20},
        {"type": "open_single", "start": 21, "end": 25},
    ]


def sections_ms45():
    return [
        {"type": "mcq_4", "start": 1, "end": 32},
        {"type": "mcq_6", "start": 33, "end": 35},
        {"type": "open_ab", "start": 36, "end": 45},
    ]


def sections_closed_only_15():
    return [{"type": "mcq_4", "start": 1, "end": 15}]


def _filled_for(sections, skip_qs=None):
    """Build filled_answers cycling options per section, skipping blanks."""
    skip_qs = skip_qs or set()
    filled = {}
    for section in sections:
        stype = section["type"]
        opts = ["A", "B", "C", "D"] if stype == "mcq_4" else ["A", "B", "C", "D", "E", "F"]
        for q in range(section["start"], section["end"] + 1):
            qs = str(q)
            if qs in skip_qs:
                continue
            if stype in ("mcq_4", "mcq_6"):
                filled[qs] = opts[q % len(opts)]
            elif stype == "open_single":
                filled[qs] = "1/2"
            elif stype == "open_ab":
                if f"{qs}a" not in skip_qs:
                    filled[f"{qs}a"] = "1/2"
                if f"{qs}b" not in skip_qs:
                    filled[f"{qs}b"] = "2"
    return filled


def _apply_phone_distortion(img: np.ndarray) -> np.ndarray:
    """Perspective tilt + uneven shadow gradient + margin smudges.

    The lighting gradient is applied to the sheet first (on the paper), then
    the perspective homography (camera projection) -- matching how a real phone
    photo is formed.  Both are gentle enough that the ArUco markers survive and
    the QR code remains decodable after warping back.
    """
    h, w = img.shape[:2]

    # Uneven shadow/lighting gradient (milder, realistic phone photo).
    Y = np.linspace(0.90, 1.0, h)[:, None].astype(np.float32)
    X = np.linspace(0.90, 1.0, w)[None, :].astype(np.float32)
    gradient = (Y * X)
    shaded = (img.astype(np.float32) * gradient[..., None]).astype(np.uint8)

    # Perspective tilt (mild, realistic hand-held phone photo).
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[15, 10], [w - 15, 20], [w - 10, h - 40], [20, h - 30]])
    M = cv2.getPerspectiveTransform(src, dst)
    distorted = cv2.warpPerspective(shaded, M, (w, h), borderValue=255)

    # Margin smudges well outside any bubble.
    cv2.circle(distorted, (w // 10, h // 10), 22, (55, 55, 55), -1)
    cv2.circle(distorted, (w - w // 10, h // 10), 18, (70, 70, 70), -1)
    return distorted


def _add_double_mark(img, template_map, q):
    info = template_map["closed_questions"][q]
    for opt, (cxn, cyn, rn) in list(info["bubbles"].items())[:2]:
        cx = int(_denorm_x(cxn)); cy = int(_denorm_y(cyn)); r = max(1, int(rn * W_PX))
        cv2.circle(img, (cx, cy), r, (0, 0, 0), -1)


def _add_faint_mark(img, template_map, q):
    """Partial fill inside core -> low_confidence (0.18..0.44)."""
    info = template_map["closed_questions"][q]
    opt, (cxn, cyn, rn) = list(info["bubbles"].items())[0]
    cx = int(_denorm_x(cxn)); cy = int(_denorm_y(cyn))
    r = max(1, int(rn * W_PX * 0.4))
    cv2.circle(img, (cx, cy), r, (0, 0, 0), -1)


# ---------------------------------------------------------------------------
# Shared scenario runner
# ---------------------------------------------------------------------------

def _run_scenario(sections, student_name, exam_id, tmp_path):
    out_pdf = str(tmp_path / "sheet.pdf")
    tm = generate_exam_sheet(exam_id, "Test Exam", "G-1", sections, out_pdf)

    filled = _filled_for(sections, skip_qs={"7", "9"})
    clean = render_synthetic_sheet(
        exam_id, sections, tm, filled, student_name, defects=[]
    )
    # q5 double mark, q7 faint mark (on an otherwise-blank question), q9 blank.
    _add_double_mark(clean, tm, "5")
    _add_faint_mark(clean, tm, "7")

    distorted = _apply_phone_distortion(clean)

    # 1. Warp + QR.
    warped = warp_sheet(distorted)
    assert warped.shape == (H_PX, W_PX, 3)
    qr = decode_qr(warped)
    assert qr is not None
    assert qr["exam_id"] == exam_id

    # 2. Classify closed questions.
    result = classify_closed_questions(warped, tm)
    answers = result["answers"]
    anomalies = result["anomalies"]

    closed_count = len(tm["closed_questions"])
    assert len(answers) == closed_count

    # Margin smudges ignored: every non-anomaly question is 'filled'.
    filled_states = [a for a in answers.values() if a["state"] == "filled"]
    anomaly_qs = {a["question"] for a in anomalies}
    assert "5" in anomaly_qs
    assert any(a["type"] == "double_mark" for a in anomalies if a["question"] == "5")
    assert "7" in anomaly_qs
    assert any(a["type"] == "low_confidence" for a in anomalies if a["question"] == "7")
    assert "9" in anomaly_qs
    assert any(a["type"] == "blank" for a in anomalies if a["question"] == "9")

    # All other questions filled correctly.
    expected_filled = closed_count - 3
    assert len(filled_states) == expected_filled, (
        f"expected {expected_filled} filled, got {len(filled_states)}; "
        f"anomalies={anomaly_qs}"
    )

    # Verify selected answers match the filled key for filled questions.
    for q, ans in answers.items():
        if ans["state"] == "filled":
            assert ans["selected"] == filled[q], f"q{q}: {ans['selected']} != {filled[q]}"

    # 3. Handwriting crops.
    name_png, open_png = crop_handwriting_regions(warped, tm)
    assert isinstance(name_png, bytes) and len(name_png) > 100
    assert open_png is not None and len(open_png) > 100

    # 4. Annotate + auto-rename save.
    out_dir = str(tmp_path / "annotated")
    saved_path, renamed = annotate_and_save(
        warped, tm, result, student_name, out_dir
    )
    assert os.path.exists(saved_path)
    data = open(saved_path, "rb").read()
    assert data[:3] == b"\xff\xd8\xff", "saved file is not a valid JPG"
    assert len(data) > 2000
    total_str = str(closed_count)
    score_str = str(len(filled_states))
    assert renamed == f"{score_str}_{total_str} - {student_name.replace(' ', '_')}.jpg"
    assert os.path.basename(saved_path) == renamed

    return result


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_layout_20_mcq4_5_open_single(tmp_path):
    sections = sections_20_mcq4_5_open()
    result = _run_scenario(sections, "Karimov Alisher", 10, tmp_path)
    answers = result["answers"]
    assert len(answers) == 20
    assert all(str(q) in answers for q in range(1, 21))


def test_layout_milliy_sertifikat_45(tmp_path):
    sections = sections_ms45()
    result = _run_scenario(sections, "Vali Olimov", 101, tmp_path)
    answers = result["answers"]
    assert len(answers) == 35
    # mcq_6 questions A-F present.
    q33 = answers["33"]
    assert set(q33["fills"].keys()) == {"A", "B", "C", "D", "E", "F"}


def test_closed_only_layout_open_grid_none(tmp_path):
    sections = sections_closed_only_15()
    out_pdf = str(tmp_path / "sheet_closed.pdf")
    tm = generate_exam_sheet(7, "Closed only", None, sections, out_pdf)
    filled = _filled_for(sections)
    clean = render_synthetic_sheet(7, sections, tm, filled, "Nomalum", defects=[])
    distorted = _apply_phone_distortion(clean)
    warped = warp_sheet(distorted)
    name_png, open_png = crop_handwriting_regions(warped, tm)
    assert isinstance(name_png, bytes) and len(name_png) > 100
    assert open_png is None  # no open questions


def test_normalize_illumination_removes_gradient():
    h, w = 200, 300
    Y = np.linspace(0.5, 1.0, h)[:, None].astype(np.float32)
    gray = (255 * Y).astype(np.uint8)
    norm = normalize_illumination(gray)
    # After normalization the gradient should be flattened (low variance).
    assert norm.std() < gray.std()


def test_missing_arucos_raises_sheet_detection_error(tmp_path):
    blank = np.full((H_PX, W_PX, 3), 255, dtype=np.uint8)
    with pytest.raises(SheetDetectionError):
        warp_sheet(blank)


def test_all_empty_open_boxes_skips_ocr_grid(tmp_path):
    """When all open boxes are blank (< 0.8% dark pixels), open_grid_bytes is None."""
    sections = [
        {"type": "mcq_4", "start": 1, "end": 5},
        {"type": "open_single", "start": 6, "end": 8},
    ]
    out_pdf = str(tmp_path / "sheet_empty_open.pdf")
    tm = generate_exam_sheet(12, "Empty Open", None, sections, out_pdf)
    # Fill ONLY closed questions; leave all open boxes (6, 7, 8) blank
    filled = {str(q): "A" for q in range(1, 6)}
    clean = render_synthetic_sheet(12, sections, tm, filled, "Ali Valiyev", defects=[])
    distorted = _apply_phone_distortion(clean)
    warped = warp_sheet(distorted)

    name_png, open_png, non_blank, blank = crop_handwriting_regions(
        warped, tm, return_details=True
    )
    assert isinstance(name_png, bytes) and len(name_png) > 100
    assert open_png is None
    assert non_blank == []
    assert blank == ["6", "7", "8"]


def test_partial_empty_open_boxes_excludes_blanks_from_grid(tmp_path):
    """Only non-blank open boxes are stitched into the OCR grid."""
    sections = [
        {"type": "mcq_4", "start": 1, "end": 5},
        {"type": "open_single", "start": 6, "end": 8},
    ]
    out_pdf = str(tmp_path / "sheet_partial_open.pdf")
    tm = generate_exam_sheet(13, "Partial Open", None, sections, out_pdf)
    filled = {str(q): "A" for q in range(1, 6)}
    filled["6"] = "1/2"
    filled["8"] = "x=5"
    # Question 7 is left blank
    clean = render_synthetic_sheet(13, sections, tm, filled, "Ali Valiyev", defects=[])
    distorted = _apply_phone_distortion(clean)
    warped = warp_sheet(distorted)

    name_png, open_png, non_blank, blank = crop_handwriting_regions(
        warped, tm, return_details=True
    )
    assert isinstance(name_png, bytes) and len(name_png) > 100
    assert open_png is not None and len(open_png) > 100
    assert non_blank == ["6", "8"]
    assert blank == ["7"]


def test_is_aruco_sheet_present_and_fallback_warper():
    """External BMB-like sheet without ArUcos triggers fallback contour/enhancement warp."""
    # Create a dark desk background with a tilted white paper sheet + table lines (no ArUco)
    canvas = np.full((1200, 900, 3), 40, dtype=np.uint8)
    paper_pts = np.array([[100, 80], [800, 110], [780, 1100], [90, 1080]], dtype=np.int32)
    cv2.fillPoly(canvas, [paper_pts], (245, 245, 245))
    cv2.putText(canvas, "BMB TITUL VARAQ", (220, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
    cv2.rectangle(canvas, (180, 260), (700, 950), (0, 0, 0), 2)

    assert is_aruco_sheet_present(canvas) is False
    warped = warp_document_fallback(canvas)
    assert warped.ndim == 3 and warped.shape[2] == 3
    assert warped.shape[0] >= 200 and warped.shape[1] >= 200

    # Clean flat sheet with no outer border contour also succeeds via CLAHE fallback
    flat_clean = np.full((1000, 750, 3), 255, dtype=np.uint8)
    cv2.putText(flat_clean, "1. A  2. B", (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    enhanced = warp_document_fallback(flat_clean)
    assert enhanced.shape == flat_clean.shape


def test_annotate_and_save_empty_template_map_draws_overlay(tmp_path):
    """External non-ArUco sheets (empty template_map) render visual summary overlay."""
    bmb_img = np.full((1000, 800, 3), 255, dtype=np.uint8)
    grading_result = {
        "score": 2.0,
        "total": 3.0,
        "percentage": 66.67,
        "per_question": {
            "1": {"status": "filled", "correct": True, "student_answer": "A"},
            "2": {"status": "filled", "correct": False, "student_answer": "B"},
            "36a": {"status": "filled", "correct": True, "student_answer": "0.5"},
        },
        "anomalies": [],
        "answer_key": {"closed": {"1": "A", "2": "C"}, "open": {"36a": "1/2"}},
    }
    saved_path, renamed = annotate_and_save(
        bmb_img, {}, grading_result, "Karimov Alisher", str(tmp_path)
    )
    assert os.path.exists(saved_path)
    assert renamed == "2_3 - Karimov_Alisher.jpg"

    rendered = cv2.imread(saved_path)
    assert rendered is not None
    # Bottom overlay strip was drawn (not solid white 255)
    assert rendered[-40:, :, :].mean() < 200


def test_plain_square_corner_marks_raise_sheet_detection_error():
    """External BMB sheets with 4 plain square corner marks must NOT pass as ArUco."""
    from app.services.sheet_generator import MARKER_CENTERS, MARKER_SIZE_PX

    bmb = np.full((H_PX, W_PX, 3), 255, dtype=np.uint8)
    half = MARKER_SIZE_PX // 2
    for cx, cy in MARKER_CENTERS.values():
        # Draw nested square BMB-style corner finder marks (not ArUco dictionary IDs)
        cv2.rectangle(bmb, (cx - half, cy - half), (cx + half, cy + half), (0, 0, 0), -1)
        cv2.rectangle(
            bmb,
            (cx - half + 8, cy - half + 8),
            (cx + half - 8, cy + half - 8),
            (255, 255, 255),
            -1,
        )
        cv2.rectangle(
            bmb,
            (cx - half + 16, cy - half + 16),
            (cx + half - 16, cy + half - 16),
            (0, 0, 0),
            -1,
        )

    assert is_aruco_sheet_present(bmb) is False
    with pytest.raises(SheetDetectionError):
        warp_sheet(bmb)


def test_warp_document_fallback_does_not_crop_inner_table():
    """An inner ~40% bordered box must NOT trigger cropping that loses header/questions."""
    h, w = 1400, 1000
    page = np.full((h, w, 3), 255, dtype=np.uint8)
    # Header text near the top of the page (outside the inner table)
    cv2.putText(page, "ISM VA FAMILIYA", (80, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
    # Large inner bordered rectangle (~40% area: 800x700 = 560,000 / 1,400,000 = 40%)
    cv2.rectangle(page, (100, 620), (900, 1320), (0, 0, 0), 3)

    out = warp_document_fallback(page)
    assert out.shape == page.shape
    # Verify header pixels at top are still intact (not cropped away)
    assert out[60:140, 60:550].min() < 50


# ---------------------------------------------------------------------------
# Hybrid CV + region-cropped OCR helpers
# ---------------------------------------------------------------------------


def test_parse_json_safe_handles_fences_text_and_latex():
    assert _parse_json_safe('{"a": 1}', {}) == {"a": 1}

    fenced = "```json\n{\"b\": 2}\n```"
    assert _parse_json_safe(fenced, {}) == {"b": 2}

    with_prose = 'Here you go: {"c": 3} — done.'
    assert _parse_json_safe(with_prose, {}) == {"c": 3}

    trailing = '{"d": 4, "items": [1, 2,],}'
    assert _parse_json_safe(trailing, {}) == {"d": 4, "items": [1, 2]}

    latex = '{"value": "\\sqrt{2} + \\frac{1}{2}"}'
    parsed = _parse_json_safe(latex, {})
    assert parsed["value"] == "\\sqrt{2} + \\frac{1}{2}"

    escaped_latex = '{"value": "\\\\sqrt{3}"}'
    assert _parse_json_safe(escaped_latex, {})["value"] == "\\sqrt{3}"

    assert _parse_json_safe("not json at all", {"fallback": True}) == {
        "fallback": True
    }


def _build_open_grid_png(labels: int = 3) -> bytes:
    """Build a grid PNG matching crop_handwriting_regions layout.

    Cells for labels 0 and 2 contain ink; cell 1 is left blank.
    """
    box_w, box_h = 130, 46
    col_gap, row_gap, label_h = 24, 18, 26
    n_cols = 2
    n_rows = (labels + n_cols - 1) // n_cols
    grid_w = n_cols * box_w + col_gap + 60
    grid_h = n_rows * (label_h + box_h) + (n_rows - 1) * row_gap + label_h + 60
    grid = np.full((grid_h, grid_w, 3), 255, dtype=np.uint8)

    for idx in (0, 2):
        row, col = divmod(idx, n_cols)
        gx = 30 + col * (box_w + col_gap)
        gy = 30 + row * (label_h + box_h + row_gap) + label_h
        cv2.rectangle(
            grid,
            (gx + 14, gy + 10),
            (gx + 114, gy + 36),
            (0, 0, 0),
            -1,
        )

    ok, buf = cv2.imencode(".png", grid)
    assert ok
    return buf.tobytes()


def test_has_ink_filters_blank_boxes():
    detector = OpenAICompatibleVisionOCR(
        api_base_url="http://example.invalid",
        api_key="test",
        model="test-model",
        fallback_base_url="",
        fallback_api_key="",
        fallback_model="",
    )
    assert detector._has_ink(np.full((20, 30), 255, dtype=np.uint8)) is False
    inked = np.full((20, 30), 255, dtype=np.uint8)
    inked[5:15, 5:15] = 0
    assert detector._has_ink(inked) is True


def test_prepare_crop_batches_skips_blank_crops():
    detector = OpenAICompatibleVisionOCR(
        api_base_url="http://example.invalid",
        api_key="test",
        model="test-model",
        fallback_base_url="",
        fallback_api_key="",
        fallback_model="",
    )
    grid_bytes = _build_open_grid_png(labels=3)

    batches = detector._prepare_crop_batches(
        grid_bytes, ["36a", "36b", "37a"], max_batch_size=2
    )

    assert [b["labels"] for b in batches] == [["36a", "36b"], ["37a"]]
    # Batch 1: ink in the first cell, blank second cell is encoded as "".
    assert batches[0]["crops_b64"][0]
    assert batches[0]["crops_b64"][1] == ""
    # Batch 2: single inked cell.
    assert batches[1]["crops_b64"][0]


def _verdict_template_map() -> dict:
    def bubble(nx: float, ny: float) -> tuple[float, float, float]:
        return (nx, ny, 0.012)

    return {
        "closed_questions": {
            "1": {"type": "mcq_4", "bubbles": {"A": bubble(0.30, 0.10), "B": bubble(0.45, 0.10)}},
            "2": {"type": "mcq_4", "bubbles": {"A": bubble(0.30, 0.22), "B": bubble(0.45, 0.22)}},
            "3": {"type": "mcq_4", "bubbles": {"A": bubble(0.30, 0.34), "B": bubble(0.45, 0.34)}},
            "4": {"type": "mcq_4", "bubbles": {"A": bubble(0.30, 0.46), "B": bubble(0.45, 0.46)}},
        }
    }


def _patch_has_color(img, cx: int, cy: int, kind: str) -> bool:
    patch = img[max(0, cy - 4) : cy + 5, max(0, cx - 4) : cx + 5]
    for b, g, r in patch.reshape(-1, 3).astype(int):
        if kind == "green" and g > b + 60 and g > r + 60:
            return True
        if kind == "red" and r > b + 60 and r > g + 60:
            return True
        if kind == "amber" and r > 150 and 80 <= g <= 235 and b < 140:
            return True
    return False


def test_annotate_verdict_colors_and_banner(tmp_path):
    """Correct -> green, wrong -> red, blank/uncertain -> amber, top banner drawn."""
    img = np.full((H_PX, W_PX, 3), 255, dtype=np.uint8)
    tm = _verdict_template_map()
    grading = {
        "score": 1.0,
        "total": 4.0,
        "percentage": 25.0,
        "answers": {
            "1": {"state": "filled", "selected": "A"},
            "2": {"state": "filled", "selected": "B"},
            "3": {"state": "blank", "selected": None},
            "4": {"state": "uncertain", "selected": "A"},
        },
        "anomalies": [
            {"question": "3", "type": "blank"},
            {"question": "4", "type": "uncertain"},
        ],
        "answer_key": {"closed": {"1": "A", "2": "C", "3": "A", "4": "A"}},
    }

    saved_path, renamed = annotate_and_save(
        img, tm, grading, "Karimov Alisher", str(tmp_path)
    )
    assert renamed == "1_4 - Karimov_Alisher.jpg"
    rendered = cv2.imread(saved_path)
    assert rendered is not None

    # Compact top banner (dark strip with white text).
    assert rendered[:20, :, :].mean() < 120

    def top_of(q: str, opt: str) -> tuple[int, int]:
        nx, ny, rn = tm["closed_questions"][q]["bubbles"][opt]
        cx = int(_denorm_x(nx))
        cy = int(_denorm_y(ny))
        r = max(1, int(rn * W_PX))
        return cx, cy - r

    cx, cy = top_of("1", "A")
    assert _patch_has_color(rendered, cx, cy, "green")

    cx, cy = top_of("2", "B")
    assert _patch_has_color(rendered, cx, cy, "red")

    cx, cy = top_of("3", "A")
    assert _patch_has_color(rendered, cx, cy, "amber")

    cx, cy = top_of("4", "A")
    assert _patch_has_color(rendered, cx, cy, "amber")
