"""Phase 1 tests for the dynamic A4 answer-sheet PDF generator.

Covers three layouts:
  (1) 15 x mcq_4
  (2) 20 x mcq_4 + 5 x open_single
  (3) Milliy Sertifikat 45 (1-32 mcq_4, 33-35 mcq_6, 36-45 open_ab)

Asserts: valid PDF (> 10 KB, starts with %PDF), zero overlapping boxes/bubbles
in the template_map, all normalized coords strictly inside (0.0, 1.0), and
render_synthetic_sheet returns shape (1754, 1240, 3).
"""

import math

import cv2
import numpy as np
import pytest

from app.services.sheet_generator import (
    W_PX,
    H_PX,
    generate_exam_sheet,
    render_synthetic_sheet,
    _denorm_x,
    _denorm_y,
)


def sections_15_mcq4():
    return [{"type": "mcq_4", "start": 1, "end": 15}]


def sections_20_mcq4_5_open():
    return [
        {"type": "mcq_4", "start": 1, "end": 20},
        {"type": "open_single", "start": 21, "end": 25},
    ]


def sections_milliy_sertifikat_45():
    return [
        {"type": "mcq_4", "start": 1, "end": 32},
        {"type": "mcq_6", "start": 33, "end": 35},
        {"type": "open_ab", "start": 36, "end": 45},
    ]


# ---------------------------------------------------------------------------
# template_map assertions
# ---------------------------------------------------------------------------

def _assert_coords_in_unit(tm):
    """Every normalized number must lie strictly inside (0.0, 1.0)."""
    values = []
    x1, y1, x2, y2 = tm["name_box"]
    values += [x1, y1, x2, y2]
    for q, info in tm["closed_questions"].items():
        for opt, (cx, cy, r) in info["bubbles"].items():
            values += [cx, cy, r]
    for key, box in tm["open_questions"].items():
        values += list(box)
    for v in values:
        assert 0.0 < v < 1.0, f"normalized coord out of (0,1): {v!r}"


def _assert_no_overlap(tm):
    """No two bubbles/boxes may overlap (checked in pixel space)."""
    bubbles = []  # (cx_px, cy_px, r_px, label)
    for q, info in tm["closed_questions"].items():
        for opt, (cxn, cyn, rn) in info["bubbles"].items():
            bubbles.append((
                _denorm_x(cxn), _denorm_y(cyn), rn * W_PX, f"{q}{opt}",
            ))
    for i in range(len(bubbles)):
        for j in range(i + 1, len(bubbles)):
            cx1, cy1, r1, l1 = bubbles[i]
            cx2, cy2, r2, l2 = bubbles[j]
            dist = math.hypot(cx1 - cx2, cy1 - cy2)
            assert dist > (r1 + r2) + 2, f"bubble overlap: {l1} vs {l2}"

    boxes = []  # (x1, y1, x2, y2, label)
    nb = tm["name_box"]
    boxes.append((_denorm_x(nb[0]), _denorm_y(nb[1]),
                  _denorm_x(nb[2]), _denorm_y(nb[3]), "name_box"))
    for key, (x1n, y1n, x2n, y2n) in tm["open_questions"].items():
        boxes.append((_denorm_x(x1n), _denorm_y(y1n),
                      _denorm_x(x2n), _denorm_y(y2n), key))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            overlap = not (a[2] <= b[0] or b[2] <= a[0]
                           or a[3] <= b[1] or b[3] <= a[1])
            assert not overlap, f"box overlap: {a[4]} vs {b[4]}"


def _assert_valid_pdf(path, min_bytes=10240):
    assert path.exists()
    data = path.read_bytes()
    assert len(data) > min_bytes, f"PDF too small: {len(data)} bytes"
    assert data.startswith(b"%PDF"), "PDF does not start with %PDF"


# ---------------------------------------------------------------------------
# Layout tests
# ---------------------------------------------------------------------------

def test_layout_15_mcq4(tmp_path):
    sections = sections_15_mcq4()
    out = tmp_path / "sheet_15_mcq4.pdf"
    tm = generate_exam_sheet(1, "15-savolik test", "9-A", sections, str(out))
    _assert_valid_pdf(out)
    _assert_coords_in_unit(tm)
    _assert_no_overlap(tm)
    assert len(tm["closed_questions"]) == 15
    for q in range(1, 16):
        opts = tm["closed_questions"][str(q)]["bubbles"]
        assert set(opts.keys()) == {"A", "B", "C", "D"}
        assert tm["closed_questions"][str(q)]["type"] == "mcq_4"

    img = render_synthetic_sheet(1, sections, tm, {"1": "A"}, "Ali Vali")
    assert img.shape == (H_PX, W_PX, 3)
    assert img.dtype == np.uint8


def test_layout_20_mcq4_5_open_single(tmp_path):
    sections = sections_20_mcq4_5_open()
    out = tmp_path / "sheet_20_5.pdf"
    tm = generate_exam_sheet(2, "20+5 aralash", "10-B", sections, str(out))
    _assert_valid_pdf(out)
    _assert_coords_in_unit(tm)
    _assert_no_overlap(tm)
    assert len(tm["closed_questions"]) == 20
    assert len(tm["open_questions"]) == 5
    for q in range(21, 26):
        assert str(q) in tm["open_questions"]

    img = render_synthetic_sheet(2, sections, tm, {"3": "B", "21": "tekst"}, "Veli Olimov")
    assert img.shape == (H_PX, W_PX, 3)


def test_layout_milliy_sertifikat_45(tmp_path):
    sections = sections_milliy_sertifikat_45()
    out = tmp_path / "sheet_ms45.pdf"
    tm = generate_exam_sheet(3, "Milliy Sertifikat", "11-A", sections, str(out))
    _assert_valid_pdf(out)
    _assert_coords_in_unit(tm)
    _assert_no_overlap(tm)

    # 32 mcq_4 + 3 mcq_6 = 35 closed questions
    assert len(tm["closed_questions"]) == 35
    for q in list(range(1, 33)) + list(range(33, 36)):
        assert str(q) in tm["closed_questions"]
    mcq6 = tm["closed_questions"]["33"]["bubbles"]
    assert set(mcq6.keys()) == {"A", "B", "C", "D", "E", "F"}

    # 10 open_ab questions x 2 parts = 20 open entries
    assert len(tm["open_questions"]) == 20
    for q in range(36, 46):
        assert f"{q}a" in tm["open_questions"]
        assert f"{q}b" in tm["open_questions"]

    img = render_synthetic_sheet(
        3, sections, tm, {"1": "C", "33": "E", "36a": "2/3", "36b": "x=5"},
        "Karimov Alisher",
        defects=[{"type": "double_mark", "question": "5"},
                 {"type": "faint_mark", "question": "7", "option": "B"},
                 {"type": "margin_smudge"}],
    )
    assert img.shape == (H_PX, W_PX, 3)


def test_invalid_section_type_raises(tmp_path):
    with pytest.raises(ValueError):
        generate_exam_sheet(
            1, "bad", None,
            [{"type": "unknown_type", "start": 1, "end": 5}],
            str(tmp_path / "bad.pdf"),
        )


def test_overflow_raises(tmp_path):
    # Far more questions than fit on one A4 page.
    sections = [{"type": "mcq_4", "start": 1, "end": 300}]
    with pytest.raises(ValueError):
        generate_exam_sheet(1, "overflow", None, sections,
                            str(tmp_path / "overflow.pdf"))
