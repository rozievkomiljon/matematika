"""Phase 5 tests — Triple-Lock Variant Detection, Row-Relative OMR, Second-Pass Zoom OCR,
Pro Visual Analytics, Distractor Alerts, V1/V2 Fairness, Student Progress Deltas & Excel Charts.
"""

from __future__ import annotations

import asyncio
import base64
import os
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import openpyxl
from aiogram.methods import EditMessageText, SendDocument, SendMessage, SendPhoto

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.bot.result_format import build_result_caption  # noqa: E402
from app.config import settings  # noqa: E402
from app.db.repository import (  # noqa: E402
    compute_student_progress_deltas,
    create_exam,
    create_group,
    create_submission,
    create_teacher,
    get_review_queue,
    get_submission,
    get_teacher,
)
from app.db.session import async_session_factory, engine, init_db  # noqa: E402
from app.services.export_service import (  # noqa: E402
    export_exam_excel,
    format_exam_analytics,
    format_group_leaderboard_caption,
    render_analytics_png,
    render_leaderboard_png,
)
from app.services.ocr_service import (  # noqa: E402
    MockOCRProvider,
    OpenAICompatibleVisionOCR,
)
from app.services.omr_engine import (  # noqa: E402
    W_PX,
    classify_closed_questions,
    crop_external_header_variant,
    cross_check_variant_scores,
    detect_variant_bubbles,
    upscale_and_sharpen_crop,
    warp_sheet,
)
from app.services.rasch_service import (  # noqa: E402
    compute_distractor_alerts,
    compute_variant_fairness,
)
from app.services.sheet_generator import (  # noqa: E402
    _denorm_x,
    _denorm_y,
    generate_exam_sheet,
    render_synthetic_sheet,
)
from tests.test_bot_handlers import BotHarness  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Triple-Lock Variant Detection & Auto-Mismatch Guard
# ---------------------------------------------------------------------------


def test_cross_check_variant_auto_match_and_mismatch_guard():
    """Lock 3: auto-matches undetected V2, flags V1/V2 swap warning, auto-switches on low OCR conf."""
    v1_key = {"closed": {str(i): "A" for i in range(1, 11)}, "open": {}}
    v2_key = {"closed": {str(i): "D" for i in range(1, 11)}, "open": {}}
    variants_map = {"1": v1_key, "2": v2_key}

    # Student answered 9 D's and 1 A -> 1/10 (10%) on V1, 9/10 (90%) on V2
    closed_result = {
        "answers": {
            "1": {"selected": "A", "state": "filled"},
            **{str(i): {"selected": "D", "state": "filled"} for i in range(2, 11)},
        },
        "anomalies": [],
    }

    # Case A: Undetected -> auto_matched to V2
    res_auto = cross_check_variant_scores(
        closed_result, variants_map, detected_variant=None
    )
    assert res_auto["selected_variant"] == "2"
    assert res_auto["variant_source"] == "auto_matched"
    assert res_auto["variant_undetected"] is False
    assert res_auto["mismatch_warning"] is None

    # Case B: Detected as V1 via high-confidence OCR/QR -> warns about Variant 2
    res_warn = cross_check_variant_scores(
        closed_result,
        variants_map,
        detected_variant="1",
        detected_source="full_ocr",
        detection_confidence=0.90,
    )
    assert res_warn["selected_variant"] == "1"
    assert res_warn["mismatch_warning"] is not None
    assert "⚠️ Ehtimol Variant 2" in res_warn["mismatch_warning"]
    assert "V1: 1/10 vs V2: 9/10" in res_warn["mismatch_warning"]

    # Caption displays the mismatch warning cleanly
    cap = build_result_caption(
        "Ali",
        1,
        10,
        10.0,
        variant="1",
        variant_warning=res_warn["mismatch_warning"],
    )
    assert "⚠️ Ehtimol Variant 2" in cap

    # Case C: Detected as V1 with LOW OCR confidence -> auto-switches to V2!
    res_switch = cross_check_variant_scores(
        closed_result,
        variants_map,
        detected_variant="1",
        detected_source="full_ocr",
        detection_confidence=0.55,
    )
    assert res_switch["selected_variant"] == "2"
    assert res_switch["variant_source"] == "auto_switched"
    assert res_switch["auto_switched_from"] == "1"
    assert res_switch["mismatch_warning"] is None


def test_lock1_variant_bubbles_and_lock2_external_header_crop():
    """Lock 1 optional OMR variant bubbles and Lock 2 tight external header crop."""
    canvas = np.full((1754, 1240, 3), 255, dtype=np.uint8)
    tm = {
        "variant_bubbles": {
            "1": (0.80, 0.08, 0.012),
            "2": (0.86, 0.08, 0.012),
        }
    }
    # Fill bubble "2"
    cx = int(_denorm_x(0.86))
    cy = int(_denorm_y(0.08))
    r = max(1, int(0.012 * W_PX))
    cv2.circle(canvas, (cx, cy), r, (25, 25, 25), -1)
    assert detect_variant_bubbles(canvas, tm) == "2"

    # External header crop returns valid JPEG of top ~45% (updated default)
    bmb = np.full((1600, 1200, 3), 245, dtype=np.uint8)
    cv2.putText(bmb, "Variant: 2", (850, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
    crop_bytes = crop_external_header_variant(bmb)
    assert crop_bytes is not None and crop_bytes[:3] == b"\xff\xd8\xff"
    decoded = cv2.imdecode(np.frombuffer(crop_bytes, np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape[0] <= 750  # 1600 * 0.45 = 720, plus resize margin


def test_bot_v1_v2_swap_warning_and_1tap_toggle(monkeypatch):
    """End-to-end: noisy V1 OCR on a V2 sheet shows mismatch warning & 1-tap toggle fixes it."""
    from app.bot.handlers import scan as scan_mod

    async def _run():
        await init_db()
        prev_ocr = settings.OCR_MODE
        settings.OCR_MODE = "mock"
        h = BotHarness(user_id=995001, full_name="Phase5 Swap Teacher")
        try:
            async with async_session_factory() as session:
                teacher = await get_teacher(session, telegram_id=995001)
                if teacher is None:
                    teacher = await create_teacher(
                        session, telegram_id=995001, full_name="Phase5 Swap Teacher"
                    )
                exam = await create_exam(
                    session,
                    teacher_id=teacher.id,
                    title="Swap Guard Exam",
                    group_name="SG-1",
                    closed_count=10,
                    open_count=0,
                    sections_json=[{"type": "mcq_4", "start": 1, "end": 10}],
                    variants_json={
                        "1": {"closed": {str(i): "A" for i in range(1, 11)}, "open": {}},
                        "2": {"closed": {str(i): "D" for i in range(1, 11)}, "open": {}},
                    },
                )
                await session.commit()
                exam_id = exam.id

            class _NoisyV1Provider(MockOCRProvider):
                async def extract_full_sheet(self, image_bytes, sections, answer_key):
                    return {
                        "student_name": "Swap Student",
                        "name_confidence": 0.95,
                        "variant": "1",
                        "variant_confidence": 0.90,
                        "closed_answers": {
                            "1": {"selected": "A", "confidence": 0.95},
                            **{
                                str(i): {"selected": "D", "confidence": 0.95}
                                for i in range(2, 11)
                            },
                        },
                        "open_answers": {},
                    }

            monkeypatch.setattr(scan_mod, "get_ocr_provider", lambda: _NoisyV1Provider())
            await h.tap(f"dashboard:scan:{exam_id}")

            bmb = np.full((1200, 900, 3), 245, dtype=np.uint8)
            cv2.rectangle(bmb, (40, 40), (860, 1160), (0, 0, 0), 2)
            ok, buf = cv2.imencode(".jpg", bmb)
            assert ok

            calls = await h.send_photo(buf.tobytes())
            doc = next(c for c in calls if isinstance(c, SendDocument))
            assert "1/10" in doc.caption
            assert "⚠️ Ehtimol Variant 2 (V1: 1/10 vs V2: 9/10)" in doc.caption

            sub_id = int(
                next(
                    b.callback_data
                    for row in doc.reply_markup.inline_keyboard
                    for b in row
                    if b.callback_data and b.callback_data.startswith("sub:variant:")
                ).split(":")[2]
            )
            # Flagged in review queue because of mismatch warning
            async with async_session_factory() as session:
                queue = await get_review_queue(session, exam_id=exam_id)
                assert any(s.id == sub_id for s in queue)

            # 1-tap toggle switches to V2 -> 9/10 and clears warning
            calls2 = await h.tap(f"sub:variant:{sub_id}")
            doc2 = next(c for c in calls2 if isinstance(c, SendDocument))
            assert "9/10" in doc2.caption
            assert "📄 Variant: <b>2</b>" in doc2.caption
            assert "Ehtimol Variant" not in doc2.caption
        finally:
            settings.OCR_MODE = prev_ocr
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Row-Relative OMR Calibration & Double-Mark / Second-Pass Zoom OCR
# ---------------------------------------------------------------------------


def test_row_relative_omr_calibration_reads_light_ink_dim_sheet(tmp_path):
    """Row-relative contrast gap accurately grades light pencil ink on a dim uneven sheet."""
    sections = [{"type": "mcq_4", "start": 1, "end": 8}]
    tm = generate_exam_sheet(501, "Light Ink", "10-A", sections, str(tmp_path / "li.pdf"))
    expected = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "B", "6": "C", "7": "A", "8": "D"}

    # Start from a blank synthetic sheet (no dark bubble fills yet)
    sheet = render_synthetic_sheet(501, sections, tm, {}, "Light Pencil", defects=[])

    # Shade each expected bubble with LIGHT pencil gray (168 on 255 white paper ->
    # well above classic < 120 binary threshold, even after CLAHE)
    for q, opt in expected.items():
        cxn, cyn, rn = tm["closed_questions"][q]["bubbles"][opt]
        cx, cy = int(_denorm_x(cxn)), int(_denorm_y(cyn))
        r = max(1, int(rn * W_PX * 0.85))
        cv2.circle(sheet, (cx, cy), r, (168, 168, 168), -1)

    # Apply dim uneven shadow lighting (45%..72% brightness)
    h, w = sheet.shape[:2]
    grad = np.linspace(0.45, 0.72, h)[:, None].astype(np.float32)
    dim_sheet = (sheet.astype(np.float32) * grad[..., None]).astype(np.uint8)

    warped = warp_sheet(dim_sheet)
    res = classify_closed_questions(warped, tm)
    for q, exp_opt in expected.items():
        ans = res["answers"][q]
        assert ans["state"] == "filled", f"q{q} failed light-ink row-relative check: {ans}"
        assert ans["selected"] == exp_opt


def test_double_mark_crossed_out_row_routed_to_vision_ocr(tmp_path, monkeypatch):
    """A double-marked row (e.g. crossed-out X + filled bubble) routes to single-row Vision OCR."""
    from app.bot.handlers import scan as scan_mod

    sections = [{"type": "mcq_4", "start": 1, "end": 4}]
    tm = generate_exam_sheet(502, "CrossOut", "10-B", sections, str(tmp_path / "co.pdf"))
    sheet = render_synthetic_sheet(
        502, sections, tm, {"1": "A", "2": "B", "3": "C", "4": "D"}, "Cross Student", defects=[]
    )
    # Mark BOTH A and B on question 2 (simulating crossed-out A + filled B)
    cxn, cyn, rn = tm["closed_questions"]["2"]["bubbles"]["A"]
    cv2.circle(sheet, (int(_denorm_x(cxn)), int(_denorm_y(cyn))), int(rn * W_PX), (0, 0, 0), -1)

    vision_calls: list[dict] = []

    class _RowResolvingProvider(MockOCRProvider):
        async def _vision_json_multi(self, images_b64, prompt, fallback, max_tokens=2048):
            vision_calls.append({"n_images": len(images_b64), "prompt": prompt})
            return {"answers": {"2": {"selected": "B", "confidence": 0.94}}}

    async def _run():
        await init_db()
        try:
            async with async_session_factory() as session:
                teacher = await get_teacher(session, telegram_id=995002)
                if teacher is None:
                    teacher = await create_teacher(
                        session, telegram_id=995002, full_name="Cross Teacher"
                    )
                exam = await create_exam(
                    session,
                    teacher_id=teacher.id,
                    title="CrossOut Exam",
                    group_name="CO-1",
                    closed_count=4,
                    open_count=0,
                    sections_json=sections,
                    answer_key_json={"closed": {"1": "A", "2": "B", "3": "C", "4": "D"}, "open": {}},
                    template_map_json=tm,
                )
                await session.commit()
                # Re-render sheet with real exam.id so QR matches DB
                sheet_real = render_synthetic_sheet(
                    exam.id, sections, tm, {"1": "A", "2": "B", "3": "C", "4": "D"}, "Cross Student", defects=[]
                )
                cv2.circle(
                    sheet_real,
                    (int(_denorm_x(cxn)), int(_denorm_y(cyn))),
                    int(rn * W_PX),
                    (0, 0, 0),
                    -1,
                )
            monkeypatch.setattr(scan_mod, "get_ocr_provider", lambda: _RowResolvingProvider())
            result = await scan_mod._grade_image_bgr(sheet_real, exam)
            assert result is not None
            assert len(vision_calls) == 1
            assert vision_calls[0]["n_images"] == 1
            assert "2" in vision_calls[0]["prompt"]
            assert result["score"] == 4.0
            assert result["anomalies"] == []
        finally:
            await engine.dispose()

    asyncio.run(_run())


def test_second_pass_upscaled_ocr_triggered_only_on_low_confidence():
    """Open cell with ink + first-pass confidence < 0.75 triggers 2x upscaled retry."""
    # Build open grid PNG with 3 labels: 36a (ink, low conf), 36b (ink, high conf), 37a (blank)
    box_w, box_h = 130, 46
    col_gap, row_gap, label_h = 24, 18, 26
    grid = np.full((300, 400, 3), 255, dtype=np.uint8)
    for idx in (0, 1):  # 36a and 36b inked; 37a left blank
        row, col = divmod(idx, 2)
        gx = 30 + col * (box_w + col_gap)
        gy = 30 + row * (label_h + box_h + row_gap) + label_h
        cv2.putText(grid, "1/2", (gx + 18, gy + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    ok, buf = cv2.imencode(".png", grid)
    assert ok

    # Verify upscale_and_sharpen_crop produces 2x dimensions
    sample_crop = grid[56:100, 34:156]
    up_bytes = upscale_and_sharpen_crop(sample_crop, scale=2)
    up_img = cv2.imdecode(np.frombuffer(up_bytes, np.uint8), cv2.IMREAD_COLOR)
    assert up_img is not None
    assert up_img.shape[0] == sample_crop.shape[0] * 2
    assert up_img.shape[1] == sample_crop.shape[1] * 2

    provider = OpenAICompatibleVisionOCR(
        api_base_url="http://example.invalid",
        api_key="test",
        model="test-model",
    )
    recorded_calls: list[dict] = []

    async def _fake_multi(images_b64, prompt, fallback, max_tokens=4096):
        widths = []
        for b64 in images_b64:
            im = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
            widths.append(im.shape[1] if im is not None else 0)
        recorded_calls.append({"n": len(images_b64), "widths": widths, "prompt": prompt})
        if len(recorded_calls) == 1:
            # First pass: 36a has low confidence (0.52), 36b has high confidence (0.95)
            return {
                "open_answers": {
                    "36a": {"value": "1/3", "confidence": 0.52},
                    "36b": {"value": "42", "confidence": 0.95},
                }
            }
        # Second pass (only 36a retried on 2x zoomed crop!)
        return {
            "open_answers": {
                "36a": {"value": "1/2", "confidence": 0.93},
            }
        }

    provider._vision_json_multi = _fake_multi  # type: ignore[method-assign]
    out = asyncio.run(
        provider.extract_open_answers_batched(buf.tobytes(), ["36a", "36b", "37a"])
    )
    assert len(recorded_calls) == 2
    assert recorded_calls[0]["n"] == 2  # 36a + 36b (37a blank skipped)
    assert recorded_calls[1]["n"] == 1  # ONLY 36a retried!
    assert "36a" in recorded_calls[1]["prompt"]
    assert "36b" not in recorded_calls[1]["prompt"]
    # Second-pass crop width is 2x first-pass crop width
    assert recorded_calls[1]["widths"][0] == recorded_calls[0]["widths"][0] * 2

    answers = out["open_answers"]
    assert answers["36a"]["value"] == "1/2"
    assert answers["36a"]["confidence"] == 0.93
    assert answers["36a"]["status"] == "filled"
    assert answers["36b"]["value"] == "42"
    assert answers["37a"]["status"] == "blank"


# ---------------------------------------------------------------------------
# 3. Pro Visual Analytics: Distractor Alerts, V1/V2 Fairness, Deltas, PNG & Excel Chart
# ---------------------------------------------------------------------------


def _make_sub(
    sid: int,
    name: str,
    variant: str,
    closed_ans: dict[str, str],
    score: float,
    total: float,
):
    pct = round((score / total) * 100.0, 1) if total else 0.0
    return SimpleNamespace(
        id=sid,
        student_name=name,
        variant=variant,
        score=score,
        total=total,
        percentage=pct,
        answers_json={"closed": closed_ans, "open": {}, "wrong": []},
        anomalies_json=[],
    )


def test_distractor_alert_variant_fairness_analytics_png_and_excel_chart(tmp_path):
    """Verify distractor alerts, V1/V2 fairness, high-DPI 2-panel PNG, and Excel BarChart."""
    v1_key = {"closed": {"1": "A", "2": "B", "3": "C"}, "open": {}}
    v2_key = {"closed": {"1": "D", "2": "B", "3": "A"}, "open": {}}
    exam = SimpleNamespace(
        id=55,
        title="Algebra Blok Test",
        group_name="11-A",
        answer_key_json=v1_key,
        variants_json={"1": v1_key, "2": v2_key},
        get_variants_map=lambda: {"1": v1_key, "2": v2_key},
    )

    # V1: 4 students (high scores ~83%)
    # V2: 4 students (lower scores ~42%) — on Q2 (V2), 3 of 4 (75%) picked C while key is B!
    subs = [
        _make_sub(1, "Aliyev Ali", "1", {"1": "A", "2": "B", "3": "C"}, 3, 3),
        _make_sub(2, "Valiyev Bobur", "1", {"1": "A", "2": "B", "3": "C"}, 3, 3),
        _make_sub(3, "Karimova Dilnoza", "1", {"1": "A", "2": "B", "3": "D"}, 2, 3),
        _make_sub(4, "Hasanov Jasur", "1", {"1": "A", "2": "D", "3": "C"}, 2, 3),
        _make_sub(5, "Sobirov Sardor", "2", {"1": "D", "2": "C", "3": "A"}, 2, 3),
        _make_sub(6, "Toshmatov Aziz", "2", {"1": "D", "2": "C", "3": "B"}, 1, 3),
        _make_sub(7, "Qodirova Malika", "2", {"1": "C", "2": "C", "3": "A"}, 1, 3),
        _make_sub(8, "Nazarov Bekzod", "2", {"1": "D", "2": "B", "3": "C"}, 2, 3),
    ]

    # 1) Distractor / possible-key-error alert
    alerts = compute_distractor_alerts(subs, v1_key, variants_map={"1": v1_key, "2": v2_key})
    assert len(alerts) >= 1
    q2_alert = next(a for a in alerts if a["question"] == "2" and a["variant"] == "2")
    assert q2_alert["picked_option"] == "C"
    assert q2_alert["correct_option"] == "B"
    assert q2_alert["picked_pct"] == 75.0
    assert "🚨 2-savol (V2): 75% o'quvchi C ni belgilagan (kalit: B) — kalitni tekshiring!" == q2_alert["message"]

    # 2) Variant 1 vs Variant 2 fairness comparison
    fairness = compute_variant_fairness(subs)
    assert fairness["has_comparison"] is True
    assert fairness["variants"]["1"]["count"] == 4
    assert fairness["variants"]["2"]["count"] == 4
    assert fairness["variants"]["1"]["mean_pct"] > fairness["variants"]["2"]["mean_pct"]
    assert fairness["delta_pct"] > 20.0
    assert fairness["harder_variant"] == "2"

    # 3) Analytics text includes both fairness comparison and distractor alert
    text = format_exam_analytics(exam, subs)
    assert "Variantlar taqqoslanishi" in text
    assert "Kalit / distraktor ogohlantirishlari" in text
    assert "2-savol (V2)" in text

    # 4) Visual Analytics PNG (multi-variant & single-variant)
    png_multi = render_analytics_png(exam, subs, output_path=tmp_path / "analytics_mv.png")
    assert png_multi.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png_multi) > 15_000
    assert (tmp_path / "analytics_mv.png").exists()

    single_exam = SimpleNamespace(
        id=56,
        title="Single Variant",
        group_name="9-B",
        answer_key_json=v1_key,
        get_variants_map=lambda: {"1": v1_key},
    )
    png_single = render_analytics_png(single_exam, subs[:4])
    assert png_single.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png_single) > 15_000

    # 5) Progress deltas in Leaderboard caption, PNG, and Excel + embedded Excel BarChart
    deltas = {"aliyev ali": 8.0, "sobirov sardor": -5.0}
    lb_caption = format_group_leaderboard_caption(exam, subs, progress_deltas=deltas)
    assert "📈 +8%" in lb_caption
    assert "📉 -5%" in lb_caption

    lb_png = render_leaderboard_png(exam, subs, progress_deltas=deltas)
    assert lb_png.startswith(b"\x89PNG\r\n\x1a\n") and len(lb_png) > 5_000

    xlsx_path = tmp_path / "phase5_report.xlsx"
    export_exam_excel(exam, subs, xlsx_path, progress_deltas=deltas)
    wb = openpyxl.load_workbook(xlsx_path)
    ws1 = wb["Natijalar"]
    headers = [ws1.cell(row=1, column=c).value for c in range(1, ws1.max_column + 1)]
    assert headers[2] == "Variant"
    assert "Dinamika" in headers
    dinamika_col = headers.index("Dinamika") + 1
    dinamika_vals = {
        ws1.cell(row=r, column=2).value: ws1.cell(row=r, column=dinamika_col).value
        for r in range(2, len(subs) + 2)
    }
    assert dinamika_vals["Aliyev Ali"] == "+8%"
    assert dinamika_vals["Sobirov Sardor"] == "-5%"
    assert dinamika_vals["Valiyev Bobur"] == "—"

    ws2 = wb["Savollar tahlili"]
    assert len(ws2._charts) >= 1
    assert ws2._charts[0].type == "col"
    wb.close()


def test_student_progress_delta_db_and_bot_analytics_sends_chart():
    """Verify DB progress delta vs previous exam in same group & bot analytics PNG delivery."""

    async def _run():
        await init_db()
        h = BotHarness(user_id=995003, full_name="Analytics Teacher")
        try:
            async with async_session_factory() as session:
                teacher = await get_teacher(session, telegram_id=995003)
                if teacher is None:
                    teacher = await create_teacher(
                        session, telegram_id=995003, full_name="Analytics Teacher"
                    )
                grp = await create_group(
                    session,
                    teacher_id=teacher.id,
                    name="11-Pro",
                    roster=["Aliyev Ali", "Valiyev Bobur"],
                )
                ak = {"closed": {"1": "A", "2": "B", "3": "C", "4": "D", "5": "A"}, "open": {}}

                # Previous exam in same group: Ali 60%, Bobur 80%
                ex1 = await create_exam(
                    session,
                    teacher_id=teacher.id,
                    title="Imtihon #1",
                    group_id=grp.id,
                    group_name=grp.name,
                    closed_count=5,
                    open_count=0,
                    answer_key_json=ak,
                )
                await create_submission(
                    session,
                    exam_id=ex1.id,
                    student_name="Aliyev Ali",
                    raw_ocr_name="Aliyev Ali",
                    score=3.0,
                    total=5.0,
                    answers_json={"closed": {"1": "A", "2": "B", "3": "C", "4": "A", "5": "B"}, "open": {}, "wrong": ["4", "5"]},
                )
                await create_submission(
                    session,
                    exam_id=ex1.id,
                    student_name="Valiyev Bobur",
                    raw_ocr_name="Valiyev Bobur",
                    score=4.0,
                    total=5.0,
                    answers_json={"closed": {"1": "A", "2": "B", "3": "C", "4": "D", "5": "B"}, "open": {}, "wrong": ["5"]},
                )

                # Current exam in same group: Ali 80% (+20%), Bobur 60% (-20%)
                ex2 = await create_exam(
                    session,
                    teacher_id=teacher.id,
                    title="Imtihon #2",
                    group_id=grp.id,
                    group_name=grp.name,
                    closed_count=5,
                    open_count=0,
                    answer_key_json=ak,
                )
                await create_submission(
                    session,
                    exam_id=ex2.id,
                    student_name="Aliyev Ali",
                    raw_ocr_name="Aliyev Ali",
                    score=4.0,
                    total=5.0,
                    answers_json={"closed": {"1": "A", "2": "B", "3": "C", "4": "D", "5": "B"}, "open": {}, "wrong": ["5"]},
                )
                await create_submission(
                    session,
                    exam_id=ex2.id,
                    student_name="Valiyev Bobur",
                    raw_ocr_name="Valiyev Bobur",
                    score=3.0,
                    total=5.0,
                    answers_json={"closed": {"1": "A", "2": "B", "3": "C", "4": "A", "5": "B"}, "open": {}, "wrong": ["4", "5"]},
                )
                await session.commit()

                deltas = await compute_student_progress_deltas(session, exam_id=ex2.id)
                assert deltas["aliyev ali"] == 20.0
                assert deltas["valiyev bobur"] == -20.0
                ex2_id = ex2.id

            # Tapping 📊 Tahlil (Statistika) sends BOTH text summary and Visual Analytics PNG
            calls = await h.tap(f"dashboard:analytics:{ex2_id}")
            text_call = next(
                (c for c in calls if isinstance(c, (EditMessageText, SendMessage))),
                None,
            )
            photo_call = next((c for c in calls if isinstance(c, SendPhoto)), None)
            assert text_call is not None
            assert "Tahlil:" in text_call.text
            assert "kalitni tekshiring" in text_call.text  # 100% picked B on Q5 (key A)
            assert photo_call is not None
            assert photo_call.photo.data.startswith(b"\x89PNG\r\n\x1a\n")
            assert len(photo_call.photo.data) > 10_000
        finally:
            await h.close()
            await engine.dispose()

    asyncio.run(_run())
