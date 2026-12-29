"""Regression tests for the two live root causes of mis-grading external sheets.

RC1: fixed-percentage MCQ crops cut the bottom rows of 2-column x 15-row (30q)
     sheets -> systematic blanks. Fixed by layout-adaptive bubble-grid crops.
RC2: 90/270-degree rotated external sheets were never re-oriented -> garbage
     name/variant/open answers. Fixed by quarter-turn detection.
Plus: free-model coverage gate, suspicion escalation helper, reasoning-effort
scope, open-answer equivalence edge cases and the teacher warning banner.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest
import qrcode

from app.bot.result_format import build_result_caption
from app.services import ocr_service
from app.services.math_grader import is_equivalent
from app.services.omr_engine import (
    crop_external_bmb_regions,
    detect_and_fix_orientation,
    detect_bubble_grid_bbox,
)


def _draw_external_sheet(cols: int, rows: int, *, with_qr: bool = True) -> np.ndarray:
    """White A4-ish sheet with a name box, optional QR and a cols x rows bubble grid."""
    h, w = 1754, 1240
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # name box (wide bordered rectangle near top)
    cv2.rectangle(img, (80, 230), (w - 80, 350), (0, 0, 0), 2)
    cv2.putText(img, "ISM VA FAMILIYA: Test Student", (95, 300),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    if with_qr:
        qr = qrcode.QRCode(version=1, box_size=4, border=2)
        qr.add_data('{"exam_id": 1, "v": 1, "variant": "1"}')
        qr.make(fit=True)
        pil = qr.make_image(fill_color="black", back_color="white").convert("RGB")
        arr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
        arr = cv2.resize(arr, (150, 150))
        img[40:190, w - 210 : w - 60] = arr
    # bubble grid starting below header
    top = 420
    row_h = 80
    col_w = (w - 160) // cols
    for r in range(rows):
        for c in range(cols):
            cx0 = 80 + c * col_w
            cy = top + r * row_h
            cv2.putText(img, str(r * cols + c + 1), (cx0, cy + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            for i in range(4):
                bx = cx0 + 60 + i * 34
                cv2.circle(img, (bx, cy), 11, (0, 0, 0), 2)
                if i == (r + c) % 4:
                    cv2.circle(img, (bx, cy), 11, (0, 0, 0), -1)
    return img


def test_bubble_grid_bbox_covers_all_rows_2col_15row():
    img = _draw_external_sheet(2, 15)
    grid = detect_bubble_grid_bbox(img)
    assert grid is not None
    _, y1, _, y2, split = grid
    # bottom row (row 14) centre y = 420 + 14*80 = 1540 must be inside the band
    assert y2 >= 1540, f"bottom row cut: y2={y2}"
    assert y1 <= 420
    # split must fall in the white gap between col0's last and col1's first bubble
    col_w = (1240 - 160) // 2
    col0_max = 80 + 60 + 3 * 34 + 11
    col1_min = 80 + col_w + 60 - 11
    assert col0_max < split < col1_min


def test_bubble_grid_bbox_4col_9row_split_between_middle_columns():
    img = _draw_external_sheet(4, 9)
    grid = detect_bubble_grid_bbox(img)
    assert grid is not None
    _, _, _, y2, split = grid
    assert y2 >= 420 + 8 * 80
    col_w = (1240 - 160) // 4
    # widest/tie-break gap should be near the page centre (between col2 and col3)
    assert abs(split - 620) < col_w


def test_adaptive_mcq_crop_includes_bottom_rows_where_legacy_cut():
    img = _draw_external_sheet(2, 15)
    regions = crop_external_bmb_regions(img)
    mcq = cv2.imdecode(np.frombuffer(regions["mcq_left"], np.uint8), cv2.IMREAD_COLOR)
    h, _ = img.shape[:2]
    # legacy band ended at 66% (=1158px) cutting rows >=10; adaptive must reach row 14
    assert mcq.shape[0] > int(h * 0.66) - 420 + 80
    grid = detect_bubble_grid_bbox(img)
    assert grid is not None
    assert mcq.shape[0] >= (grid[3] - grid[1]) - 4


def test_quarter_turn_rotated_sheet_is_corrected():
    upright = _draw_external_sheet(4, 9)
    rotated = cv2.rotate(upright, cv2.ROTATE_90_CLOCKWISE)
    fixed, deg = detect_and_fix_orientation(rotated)
    assert deg == 270
    assert fixed.shape[0] > fixed.shape[1]  # back to portrait
    # QR decodes again after correction
    data, _, _ = cv2.QRCodeDetector().detectAndDecode(fixed)
    assert data


def test_real_rotated_photo_sample_is_corrected():
    from pathlib import Path

    from app.services.omr_engine import read_image

    p = Path(__file__).resolve().parents[1] / "benchmarks" / "samples" / "v1_2_rot90.jpeg"
    img = read_image(p)
    assert img is not None
    fixed, deg = detect_and_fix_orientation(img)
    assert deg in (90, 270)
    assert fixed.shape[0] > fixed.shape[1]


def test_upright_sheet_not_flipped():
    upright = _draw_external_sheet(4, 9)
    fixed, deg = detect_and_fix_orientation(upright)
    assert deg == 0
    assert fixed.shape == upright.shape


def test_closed_validator_rejects_partial_free_output():
    keys = [str(q) for q in range(1, 31)]
    opts = {q: "A-D" for q in keys}
    validate = ocr_service._make_closed_validator(keys, opts)
    full = {q: "A" for q in keys}
    assert validate(full)
    partial = {q: "A" for q in keys[:18]}  # 12 rows silently dropped
    assert not validate(partial)
    out_of_range = dict(full)
    out_of_range["5"] = "E"  # E on an A-D question
    assert not validate(out_of_range)


def test_closed_suspicion_flags_blanks_and_runs():
    closed_map = {str(q): "A-D" for q in range(1, 31)}
    answers = {q: {"selected": "A"} for q in closed_map}
    answers["10"] = {"selected": None}
    answers["11"] = {"selected": ""}
    answers["5"] = {"selected": "E"}
    susp = ocr_service._closed_suspicion(answers, closed_map)
    assert {"10", "11", "5"} <= set(susp)
    # long identical run => whole sheet suspicious
    run_answers = {q: {"selected": "B"} for q in closed_map}
    assert len(ocr_service._closed_suspicion(run_answers, closed_map)) == len(closed_map)


def test_reasoning_effort_scope_overrides_payload():
    assert ocr_service._reasoning_payload() == {"effort": "none"}
    with ocr_service._ocr_reasoning_effort_scope("low"):
        assert ocr_service._reasoning_payload() == {"effort": "low"}
    assert ocr_service._reasoning_payload() == {"effort": "none"}


@pytest.mark.parametrize(
    "student,key",
    [
        ("0.5", "1/2"),
        ("-1.5", "-3/2"),
        ("0.4", "2/5"),
        ("-2.5", "-5/2"),
        ("0.75", "3/4"),
        ("[1; 3)", "[1; 3)"),
        ("(0; 5]", "(0; 5]"),
        ("[-1; 4)", "[-1; 4)"),
        ("2√2", "2√2"),
        ("4√3", "4√3"),
        ("3√2", "3√2"),
        ("5√3", "5√3"),
        ("0,5", "1/2"),
        ("−4", "-4"),
    ],
)
def test_open_answer_equivalence_edge_cases(student, key):
    assert is_equivalent(student, key)


def test_open_answer_wrong_values_not_equivalent():
    assert not is_equivalent("3", "2")
    assert not is_equivalent("8", "9")
    assert not is_equivalent("10", "11")
    assert not is_equivalent("[1; 3]", "[1; 3)")


def test_caption_warns_when_many_suspicious():
    anomalies = [{"question": str(q), "type": "blank", "fills": {}} for q in (10, 11, 12)]
    caption = build_result_caption(
        "Test Student", 18, 30, 60.0,
        wrong_questions=[str(q) for q in (10, 11, 12)],
        anomalies=anomalies,
    )
    assert "🚨" in caption
    assert "ishonchsiz" in caption


def test_caption_no_warning_when_clean():
    caption = build_result_caption("Test Student", 30, 30, 100.0, wrong_questions=[])
    assert "🚨" not in caption
