"""Unit and integration tests for the UZBMB 1PL Rasch engine, explainer & auto-routing.

Covers:
  * ``is_milliy_sertifikat_45(exam)`` auto-routing (45-q Milliy Sertifikat vs 30-q DTM & custom),
  * 1PL Rasch JMLE convergence, mean-centered ``beta`` logits, extreme-score smoothing (0% / 100%),
  * Small-Cohort Hybrid Stabilizer (``N=4`` vs ``N=30``),
  * Exact UZBMB certificate grade boundaries (70.0, 65.0, 60.0, 55.0, 50.0, 46.0, 45.9),
  * Structured ``"Nima uchun B+?"`` explainer (tier accuracies, gap to next grade, wrong questions),
  * Mode-aware Excel export (45-q Rasch 2-sheet report vs 30-q/20-q clean 100% 2-sheet report),
  * Mode-aware Telegram outputs (``build_result_caption``, ``format_exam_results``,
    ``format_student_personal_result``, and bot handler integration).
"""

from __future__ import annotations

import asyncio
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import openpyxl
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.bot.result_format import build_result_caption  # noqa: E402
from app.services.export_service import (  # noqa: E402
    export_exam_excel,
    format_exam_analytics,
    format_exam_results,
    format_student_personal_result,
)
from app.services.rasch_service import (  # noqa: E402
    TIER_ORTA,
    TIER_OSON,
    TIER_QIYIN,
    UZBMB_NO_CERT_LABEL,
    classify_difficulty_tier,
    compute_rasch_1pl,
    explain_student_rasch,
    is_milliy_sertifikat_45,
    next_uzbmb_grade_info,
    uzbmb_grade_from_t_score,
)


# ---------------------------------------------------------------------------
# Helpers to build authentic 45-question (55-item), 30-question DTM, and 20-q custom fixtures
# ---------------------------------------------------------------------------


def _milliy_45_answer_key() -> dict[str, dict[str, str]]:
    closed = {str(i): ["A", "B", "C", "D"][(i - 1) % 4] for i in range(1, 33)}
    for i in range(33, 36):
        closed[str(i)] = ["A", "B", "C", "D", "E", "F"][i % 6]
    open_ = {}
    for q in range(36, 46):
        open_[f"{q}a"] = str(q)
        open_[f"{q}b"] = f"{q}/2"
    return {"closed": closed, "open": open_}


def _milliy_45_sections() -> list[dict]:
    return [
        {"type": "mcq_4", "start": 1, "end": 32},
        {"type": "mcq_6", "start": 33, "end": 35},
        {"type": "open_ab", "start": 36, "end": 45},
    ]


def _dtm_30_answer_key() -> dict[str, dict[str, str]]:
    return {
        "closed": {str(i): ["A", "B", "C", "D"][(i - 1) % 4] for i in range(1, 31)},
        "open": {},
    }


def _custom_20_answer_key() -> dict[str, dict[str, str]]:
    return {
        "closed": {str(i): ["A", "B", "C", "D"][(i - 1) % 4] for i in range(1, 21)},
        "open": {},
    }


def _make_sub_from_correct_set(
    sub_id: int,
    name: str,
    answer_key: dict[str, dict[str, str]],
    correct_qs: set[str],
    *,
    variant: str = "1",
) -> SimpleNamespace:
    closed_ans: dict[str, str] = {}
    open_ans: dict[str, str] = {}
    wrong: list[str] = []

    for q, key_v in answer_key["closed"].items():
        if q in correct_qs:
            closed_ans[q] = key_v
        else:
            closed_ans[q] = "B" if key_v != "B" else "A"
            wrong.append(q)

    for q, key_v in answer_key["open"].items():
        if q in correct_qs:
            open_ans[q] = key_v
        else:
            open_ans[q] = "999"
            wrong.append(q)

    total = len(answer_key["closed"]) + len(answer_key["open"])
    score = total - len(wrong)
    pct = round((score / total) * 100.0, 2) if total else 0.0
    return SimpleNamespace(
        id=sub_id,
        student_name=name,
        variant=variant,
        score=float(score),
        total=float(total),
        percentage=pct,
        answers_json={"closed": closed_ans, "open": open_ans, "wrong": wrong},
        anomalies_json=[],
        annotated_image_path=None,
        renamed_filename=None,
    )


def _ordered_55_labels() -> list[str]:
    labels = [str(i) for i in range(1, 36)]
    for q in range(36, 46):
        labels.append(f"{q}a")
        labels.append(f"{q}b")
    return labels


# ---------------------------------------------------------------------------
# 1. Auto-routing: is_milliy_sertifikat_45(exam)
# ---------------------------------------------------------------------------


def test_is_milliy_sertifikat_45_routing():
    ms_preset = SimpleNamespace(preset="milliy_sertifikat_45")
    ms_preset_short = SimpleNamespace(preset="milliy_sertifikat")
    ms_layout = SimpleNamespace(
        sections_json=_milliy_45_sections(),
        closed_count=35,
        open_count=10,
        answer_key_json=_milliy_45_answer_key(),
    )
    ms_key_only = SimpleNamespace(answer_key_json=_milliy_45_answer_key())

    assert is_milliy_sertifikat_45(ms_preset) is True
    assert is_milliy_sertifikat_45(ms_preset_short) is True
    assert is_milliy_sertifikat_45(ms_layout) is True
    assert is_milliy_sertifikat_45(ms_key_only) is True

    dtm_30 = SimpleNamespace(
        preset="dtm_30",
        sections_json=[{"type": "mcq_4", "start": 1, "end": 30}],
        closed_count=30,
        open_count=0,
        answer_key_json=_dtm_30_answer_key(),
    )
    dtm_30_no_preset = SimpleNamespace(
        sections_json=[{"type": "mcq_4", "start": 1, "end": 30}],
        closed_count=30,
        open_count=0,
        answer_key_json=_dtm_30_answer_key(),
    )
    assert is_milliy_sertifikat_45(dtm_30) is False
    assert is_milliy_sertifikat_45(dtm_30_no_preset) is False

    for custom_n in (10, 20, 25, 40):
        custom_exam = SimpleNamespace(
            sections_json=[{"type": "mcq_4", "start": 1, "end": custom_n}],
            closed_count=custom_n,
            open_count=0,
            answer_key_json={
                "closed": {str(i): "A" for i in range(1, custom_n + 1)},
                "open": {},
            },
        )
        assert is_milliy_sertifikat_45(custom_exam) is False

    assert is_milliy_sertifikat_45(None) is False


# ---------------------------------------------------------------------------
# 2. Exact UZBMB grade boundaries & difficulty tiers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("t_score", "expected_grade"),
    [
        (75.0, "A+"),
        (70.0, "A+"),
        (69.9, "A"),
        (65.0, "A"),
        (64.9, "B+"),
        (60.0, "B+"),
        (59.9, "B"),
        (55.0, "B"),
        (54.9, "C+"),
        (50.0, "C+"),
        (49.9, "C"),
        (46.0, "C"),
        (45.9, UZBMB_NO_CERT_LABEL),
        (30.0, UZBMB_NO_CERT_LABEL),
    ],
)
def test_uzbmb_exact_grade_boundaries(t_score: float, expected_grade: str):
    assert uzbmb_grade_from_t_score(t_score) == expected_grade


def test_next_uzbmb_grade_info_and_tiers():
    assert next_uzbmb_grade_info(63.4) == ("A", 65.0, 1.6)
    assert next_uzbmb_grade_info(70.0) == (None, None, 0.0)
    assert next_uzbmb_grade_info(45.9) == ("C", 46.0, 0.1)
    assert next_uzbmb_grade_info(55.0) == ("B+", 60.0, 5.0)

    assert classify_difficulty_tier(-0.51) == TIER_OSON
    assert classify_difficulty_tier(-0.5) == TIER_ORTA
    assert classify_difficulty_tier(0.0) == TIER_ORTA
    assert classify_difficulty_tier(0.5) == TIER_ORTA
    assert classify_difficulty_tier(0.51) == TIER_QIYIN


# ---------------------------------------------------------------------------
# 3. 1PL Rasch JMLE convergence, extreme smoothing, and N=4 vs N=30 stability
# ---------------------------------------------------------------------------


def test_rasch_1pl_jmle_convergence_large_cohort_n30_and_extremes():
    import numpy as np

    key = _milliy_45_answer_key()
    labels = _ordered_55_labels()

    # Generate 30 realistic students: 0/55 extreme, 55/55 extreme, and 28 students
    # sampled from an authentic 1PL Rasch process (bell-shaped ability & item spread).
    rng = np.random.default_rng(42)
    true_beta = np.linspace(-2.0, 2.0, len(labels))
    true_theta = np.linspace(-1.6, 1.6, 28)

    subs = [
        _make_sub_from_correct_set(1, "Zero Student", key, set()),
        _make_sub_from_correct_set(2, "Perfect Student", key, set(labels)),
    ]
    for idx, th in enumerate(true_theta, start=3):
        probs = 1.0 / (1.0 + np.exp(-(th - true_beta)))
        solved = {
            labels[j] for j in range(len(labels)) if rng.random() < probs[j]
        }
        subs.append(_make_sub_from_correct_set(idx, f"Student {idx}", key, solved))

    res = compute_rasch_1pl(subs, key)
    assert res["cohort_size"] == 30
    assert res["is_small_cohort"] is False
    assert res["converged"] is True
    assert res["iterations"] <= 100

    # Item difficulties beta must be mean-centered around 0.0
    betas = [info["beta"] for info in res["per_question"].values()]
    assert len(betas) == 55
    assert abs(sum(betas) / len(betas)) < 0.03

    # Estimated betas must strongly correlate with true item difficulties
    est_beta = np.array([res["per_question"][lbl]["beta"] for lbl in labels])
    corr = float(np.corrcoef(true_beta, est_beta)[0, 1])
    assert corr > 0.85

    # All three difficulty tiers must emerge cleanly: early items Oson, late items Qiyin
    assert res["per_question"]["1"]["tier"] == TIER_OSON
    assert res["per_question"]["45b"]["tier"] == TIER_QIYIN
    tiers_present = {info["tier"] for info in res["per_question"].values()}
    assert {TIER_OSON, TIER_ORTA, TIER_QIYIN}.issubset(tiers_present)

    # Extreme 0% and 100% students must have finite smoothed logits and T-scores
    zero_exp = res["per_submission"][1]
    perfect_exp = res["per_submission"][2]
    assert zero_exp["raw_score"] == 0
    assert perfect_exp["raw_score"] == 55
    assert math.isfinite(zero_exp["logit"]) and zero_exp["logit"] < -2.0
    assert math.isfinite(perfect_exp["logit"]) and perfect_exp["logit"] > 2.0
    assert zero_exp["grade"] == UZBMB_NO_CERT_LABEL
    assert perfect_exp["grade"] == "A+"

    # Pure empirical cohort (N=30 >= 20): mean(Z) ~ 0, mean(T) ~ 50
    z_vals = [v["z_score"] for v in res["per_submission"].values()]
    t_vals = [v["t_score"] for v in res["per_submission"].values()]
    assert abs(sum(z_vals) / len(z_vals)) < 0.05
    assert 48.0 <= (sum(t_vals) / len(t_vals)) <= 52.0

    # Strict monotonicity: higher raw score -> higher logit and T-score
    ordered_by_raw = sorted(res["per_submission"].values(), key=lambda x: x["raw_score"])
    for a, b in zip(ordered_by_raw, ordered_by_raw[1:]):
        if b["raw_score"] > a["raw_score"]:
            assert b["logit"] > a["logit"]
            assert b["t_score"] >= a["t_score"]


def test_rasch_1pl_small_cohort_hybrid_stabilizer_n4_vs_n30():
    key = _milliy_45_answer_key()
    labels = _ordered_55_labels()

    # Case A: 4 strong students (50, 51, 52, 53 / 55 = 91%..96%)
    # Without the hybrid stabilizer, naive Z-score would punish 50/55 with T ~ 37 (Sertifikatsiz!).
    strong_subs = [
        _make_sub_from_correct_set(i + 1, f"Strong {i + 1}", key, set(labels[:sc]))
        for i, sc in enumerate([50, 51, 52, 53])
    ]
    strong_res = compute_rasch_1pl(strong_subs, key)
    assert strong_res["cohort_size"] == 4
    assert strong_res["is_small_cohort"] is True
    for sid in (1, 2, 3, 4):
        exp = strong_res["per_submission"][sid]
        assert exp["t_score"] >= 65.0, f"Strong student {sid} got unrealistic T={exp['t_score']}"
        assert exp["grade"] in ("A", "A+")

    # Case B: 4 weak students (10, 12, 14, 16 / 55 = 18%..29%)
    # Without the hybrid stabilizer, naive Z-score would falsely give 16/55 a B+!
    weak_subs = [
        _make_sub_from_correct_set(i + 1, f"Weak {i + 1}", key, set(labels[:sc]))
        for i, sc in enumerate([10, 12, 14, 16])
    ]
    weak_res = compute_rasch_1pl(weak_subs, key)
    assert weak_res["is_small_cohort"] is True
    for sid in (1, 2, 3, 4):
        exp = weak_res["per_submission"][sid]
        assert exp["t_score"] < 46.0, f"Weak student {sid} got inflated T={exp['t_score']}"
        assert exp["grade"] == UZBMB_NO_CERT_LABEL

    # Case C: Single student (N=1) does not crash or produce NaN
    solo_res = compute_rasch_1pl([strong_subs[0]], key)
    assert solo_res["is_small_cohort"] is True
    solo_exp = solo_res["per_submission"][1]
    assert math.isfinite(solo_exp["t_score"])
    assert solo_exp["t_score"] >= 65.0


# ---------------------------------------------------------------------------
# 4. "Nima uchun B+?" Explainer
# ---------------------------------------------------------------------------


def test_explain_student_rasch_b_plus_breakdown():
    per_question = {
        "1": {"question": "1", "beta": -1.2, "tier": TIER_OSON},
        "2": {"question": "2", "beta": -0.9, "tier": TIER_OSON},
        "3": {"question": "3", "beta": -0.7, "tier": TIER_OSON},
        "4": {"question": "4", "beta": 0.0, "tier": TIER_ORTA},
        "5": {"question": "5", "beta": 0.2, "tier": TIER_ORTA},
        "6": {"question": "6", "beta": 0.9, "tier": TIER_QIYIN},
        "7": {"question": "7", "beta": 1.3, "tier": TIER_QIYIN},
    }
    correctness = {
        "1": True,
        "2": False,  # easy miss
        "3": True,
        "4": True,
        "5": False,  # medium miss
        "6": True,   # hard solve
        "7": False,  # hard miss
    }

    exp = explain_student_rasch(
        raw_score=4,
        total=7,
        logit=1.12,
        z_score=1.34,
        t_score=63.4,
        item_correctness=correctness,
        per_question=per_question,
        cohort_size=12,
    )

    assert exp["grade"] == "B+"
    assert exp["next_grade"] == "A"
    assert exp["gap_to_next"] == 1.6
    assert exp["gap_text"] == "A darajaga (65.0) +1.6 ball yetmadi"
    assert exp["is_small_cohort"] is True
    assert exp["reason_title"] == "Nima uchun B+?"

    # Tier accuracies & wrong questions grouped by tier
    assert exp["tiers"][TIER_OSON]["correct"] == 2
    assert exp["tiers"][TIER_OSON]["total"] == 3
    assert exp["tiers"][TIER_ORTA]["correct"] == 1
    assert exp["tiers"][TIER_ORTA]["total"] == 2
    assert exp["tiers"][TIER_QIYIN]["correct"] == 1
    assert exp["tiers"][TIER_QIYIN]["total"] == 2
    assert exp["wrong_by_tier"] == {
        TIER_OSON: ["2"],
        TIER_ORTA: ["5"],
        TIER_QIYIN: ["7"],
    }
    assert exp["wrong_questions"] == ["2", "5", "7"]

    # Reason text summarizes easy/medium misses, hard solve boost, and gap to next grade
    assert "Oson" in exp["reason_text"]
    assert "2" in exp["reason_text"]
    assert "Qiyin savollardan 1/2" in exp["reason_text"]
    assert "A darajaga (65.0) +1.6 ball yetmadi" in exp["reason_text"]


# ---------------------------------------------------------------------------
# 5. Auto-routing in Excel & Telegram: 45-q Rasch vs 30-q DTM & 20-q Custom
# ---------------------------------------------------------------------------


def test_auto_routing_milliy_45_excel_and_telegram(tmp_path):
    key = _milliy_45_answer_key()
    labels = _ordered_55_labels()
    exam = SimpleNamespace(
        id=450,
        title="Milliy Sertifikat 45",
        group_name="MS-11",
        preset="milliy_sertifikat_45",
        closed_count=35,
        open_count=10,
        sections_json=_milliy_45_sections(),
        answer_key_json=key,
        get_variants_map=lambda: {"1": key},
    )

    # 5 diverse students (N < 20 -> triggers small-cohort note)
    subs = [
        _make_sub_from_correct_set(1, "Aliyev Ali", key, set(labels[:52]), variant="1"),
        _make_sub_from_correct_set(2, "Valiyev Bobur", key, set(labels[:43]), variant="1"),
        _make_sub_from_correct_set(3, "Karimova Malika", key, set(labels[:35]), variant="1"),
        _make_sub_from_correct_set(4, "Sobirov Sardor", key, set(labels[:24]), variant="1"),
        _make_sub_from_correct_set(5, "Hasanov Jasur", key, set(labels[:12]), variant="1"),
    ]

    # 1) Excel export (45-q Rasch layout)
    xlsx_path = tmp_path / "ms45_report.xlsx"
    export_exam_excel(exam, subs, xlsx_path)
    wb = openpyxl.load_workbook(xlsx_path)
    assert wb.sheetnames == ["Natijalar", "Savollar tahlili"]

    ws1 = wb["Natijalar"]
    headers1 = [ws1.cell(row=1, column=c).value for c in range(1, ws1.max_column + 1)]
    expected_prefix = [
        "O'rin",
        "Ism-familiya",
        "Variant",
        "To'g'ri",
        "Jami",
        "Aniqlik (%)",
        "Rash Logit (θ)",
        "Z-ball",
        "T-ball",
        "Daraja (A+..C)",
        "Keyingi darajagacha",
        "Oson (%)",
        "O'rta (%)",
        "Qiyin (%)",
        "Nima uchun bu daraja?",
        "Xato savollar",
    ]
    assert headers1[:16] == expected_prefix
    assert headers1[16] == "1-savol"
    assert headers1[-1] == "45b-savol"
    assert len(headers1) == 16 + 55

    # Ranked by T-ball descending
    t_col = headers1.index("T-ball") + 1
    t_scores = [float(ws1.cell(row=r, column=t_col).value) for r in range(2, 7)]
    assert t_scores == sorted(t_scores, reverse=True)
    assert ws1.cell(row=2, column=2).value == "Aliyev Ali"
    assert ws1.cell(row=6, column=2).value == "Hasanov Jasur"

    # Dynamic AVERAGE / MAX / MIN formulas on To'g'ri (D), Aniqlik (F), Logit (G), Z (H), T (I)
    summary_start = 6 + 2
    assert ws1.cell(row=summary_start, column=2).value == "O'rtacha"
    assert ws1.cell(row=summary_start, column=4).value == "=AVERAGE(D2:D6)"
    assert ws1.cell(row=summary_start, column=9).value == "=AVERAGE(I2:I6)"
    assert ws1.cell(row=summary_start + 1, column=9).value == "=MAX(I2:I6)"
    assert ws1.cell(row=summary_start + 2, column=9).value == "=MIN(I2:I6)"

    # Sheet 2: Savollar tahlili with Rasch beta & tier + embedded BarChart
    ws2 = wb["Savollar tahlili"]
    headers2 = [ws2.cell(row=1, column=c).value for c in range(1, ws2.max_column + 1)]
    assert headers2 == [
        "Savol",
        "To'g'ri (%)",
        "Rash qiyinligi (β logit)",
        "Toifa (Oson/O'rta/Qiyin)",
        "To'g'ri soni",
        "Xatolik (%)",
        "Eng ko'p xato",
    ]
    assert ws2.max_row == 1 + 55
    assert len(ws2._charts) == 1
    wb.close()

    # 2) Telegram outputs (results card, single-sheet caption, personal card, analytics)
    results_text = format_exam_results(exam, subs)
    assert "Rash:" in results_text
    assert "🟢 Oson:" in results_text
    assert "🟡 O'rta:" in results_text
    assert "🔴 Qiyin:" in results_text
    assert "Nima uchun" in results_text
    assert "ℹ️ Kichik guruh rejimi" in results_text
    assert "Eng qiyin savollar (Rash β):" in results_text

    rasch = compute_rasch_1pl(subs, key)
    sub2_exp = rasch["per_submission"][2]
    caption = build_result_caption(
        "Valiyev Bobur",
        43,
        55,
        round(43 / 55 * 100, 1),
        wrong_questions=subs[1].answers_json["wrong"],
        variant="1",
        rasch_explanation=sub2_exp,
    )
    assert "🎯 43/55" in caption
    assert f"Rash: <b>{sub2_exp['t_score']:.1f} ({sub2_exp['grade']})</b>" in caption
    assert "🟢 Oson:" in caption
    assert "🟡 O'rta:" in caption
    assert "🔴 Qiyin:" in caption
    assert f"Nima uchun {sub2_exp['grade']}?" in caption
    assert "ℹ️ Kichik guruh rejimi" in caption
    assert "❌ Xato savollar:" in caption
    assert len(caption) <= 1024

    personal = format_student_personal_result(
        exam, subs[1], rank=2, total_students=5, rasch_explanation=sub2_exp
    )
    assert "Rash:" in personal
    assert "🟢 Oson:" in personal

    analytics = format_exam_analytics(exam, subs)
    assert "UZBMB 1PL Rash" in analytics


@pytest.mark.parametrize(
    ("title", "preset", "n_questions", "key_factory"),
    [
        ("DTM 30 Blok", "dtm_30", 30, _dtm_30_answer_key),
        ("Custom 20 Test", "custom", 20, _custom_20_answer_key),
    ],
)
def test_auto_routing_dtm30_and_custom20_pure_100_zero_rasch(
    tmp_path, title: str, preset: str, n_questions: int, key_factory
):
    key = key_factory()
    labels = [str(i) for i in range(1, n_questions + 1)]
    exam = SimpleNamespace(
        id=300 + n_questions,
        title=title,
        group_name="DTM-10",
        preset=preset,
        closed_count=n_questions,
        open_count=0,
        sections_json=[{"type": "mcq_4", "start": 1, "end": n_questions}],
        answer_key_json=key,
        get_variants_map=lambda: {"1": key},
    )
    assert is_milliy_sertifikat_45(exam) is False

    subs = [
        _make_sub_from_correct_set(1, "Zokirov Bekzod", key, set(labels[: n_questions - 2])),
        _make_sub_from_correct_set(2, "Nazarova Dilnoza", key, set(labels[:n_questions])),
        _make_sub_from_correct_set(3, "Toshmatov Aziz", key, set(labels[: n_questions // 2])),
    ]

    # 1) Excel export: clean 100% columns ONLY, ranked by Foiz (100%) descending
    xlsx_path = tmp_path / f"{preset}_{n_questions}.xlsx"
    export_exam_excel(exam, subs, xlsx_path)
    wb = openpyxl.load_workbook(xlsx_path)
    assert wb.sheetnames == ["Natijalar", "Savollar tahlili"]

    ws1 = wb["Natijalar"]
    headers1 = [ws1.cell(row=1, column=c).value for c in range(1, ws1.max_column + 1)]
    assert headers1[:7] == [
        "O'rin",
        "Ism-familiya",
        "Variant",
        "To'g'ri",
        "Jami",
        "Foiz (100%)",
        "Xato savollar",
    ]
    assert headers1[7] == "1-savol"
    assert headers1[-1] == f"{n_questions}-savol"
    assert len(headers1) == 7 + n_questions

    # ZERO Rasch / Logit / T-ball / Daraja columns anywhere
    forbidden_tokens = ("Rash", "Logit", "Z-ball", "T-ball", "Daraja", "A+", "B+", "Oson", "Qiyin", "Vaznli")
    for h in headers1:
        for bad in forbidden_tokens:
            assert bad not in str(h), f"Unexpected Rasch column {h!r} in pure 100% Excel"

    # Ranked by Foiz (100%) descending: Nazarova (100%) -> Zokirov -> Toshmatov (50%)
    assert ws1.cell(row=2, column=2).value == "Nazarova Dilnoza"
    assert ws1.cell(row=2, column=6).value == 100.0
    assert ws1.cell(row=4, column=2).value == "Toshmatov Aziz"
    assert ws1.cell(row=4, column=6).value == 50.0

    # Summary formulas on To'g'ri (D) and Foiz (F)
    summary_row = 4 + 2
    assert ws1.cell(row=summary_row, column=4).value == "=AVERAGE(D2:D4)"
    assert ws1.cell(row=summary_row + 1, column=4).value == "=MAX(D2:D4)"
    assert ws1.cell(row=summary_row + 2, column=4).value == "=MIN(D2:D4)"
    assert ws1.cell(row=summary_row, column=6).value == "=AVERAGE(F2:F4)"

    # Sheet 2: Savollar tahlili (5 clean columns + BarChart, zero Rasch columns)
    ws2 = wb["Savollar tahlili"]
    headers2 = [ws2.cell(row=1, column=c).value for c in range(1, ws2.max_column + 1)]
    assert headers2 == [
        "Savol",
        "To'g'ri (%)",
        "To'g'ri soni",
        "Xatolik (%)",
        "Eng ko'p xato",
    ]
    assert ws2.max_row == 1 + n_questions
    assert len(ws2._charts) == 1
    wb.close()

    # 2) Telegram outputs: clean 100% ONLY — ZERO Rasch/A+/B+ text
    results_text = format_exam_results(exam, subs)
    assert "Nazarova Dilnoza" in results_text
    assert "🎯" in results_text
    assert "❌ Xato savollar:" in results_text
    for bad in ("Rash", "T-ball", "A+", "B+", "C+", "Vaznli", "Nima uchun", "Oson", "Qiyin"):
        assert bad not in results_text

    caption = build_result_caption(
        "Zokirov Bekzod",
        n_questions - 2,
        n_questions,
        subs[0].percentage,
        wrong_questions=subs[0].answers_json["wrong"],
        rasch_explanation=None,
    )
    assert f"🎯 {n_questions - 2}/{n_questions}" in caption
    assert "❌ Xato savollar:" in caption
    for bad in ("Rash", "T-ball", "A+", "B+", "C+", "Nima uchun", "Oson", "Qiyin", "Kichik guruh"):
        assert bad not in caption

    personal = format_student_personal_result(
        exam, subs[0], rank=2, total_students=3, rasch_explanation=None
    )
    assert f"🎯 {n_questions - 2}/{n_questions}" in personal
    assert "❌ Xato savollar:" in personal
    for bad in ("Rash", "T-ball", "A+", "B+", "C+", "Nima uchun"):
        assert bad not in personal


# ---------------------------------------------------------------------------
# 6. End-to-end DB + Handler Integration (scan.py + exam.py auto-routing)
# ---------------------------------------------------------------------------


def test_db_handler_auto_routing_45q_vs_30q():
    from app.bot.handlers.exam import _format_grading_mode_line
    from app.bot.handlers.scan import _get_submission_rasch_explanation
    from app.db.repository import create_exam, create_submission, create_teacher, get_teacher
    from app.db.session import async_session_factory, engine, init_db

    async def _run():
        await init_db()
        try:
            ms_key = _milliy_45_answer_key()
            dtm_key = _dtm_30_answer_key()
            ms_labels = _ordered_55_labels()

            async with async_session_factory() as session:
                teacher = await get_teacher(session, telegram_id=777901)
                if teacher is None:
                    teacher = await create_teacher(
                        session, telegram_id=777901, full_name="Rasch Routing Teacher"
                    )
                exam_45 = await create_exam(
                    session,
                    teacher_id=teacher.id,
                    title="MS-45 Live",
                    group_name="11-MS",
                    closed_count=35,
                    open_count=10,
                    answer_key_json=ms_key,
                    sections_json=_milliy_45_sections(),
                )
                sub_45_stub = _make_sub_from_correct_set(1, "Ali", ms_key, set(ms_labels[:42]))
                sub_45 = await create_submission(
                    session,
                    exam_id=exam_45.id,
                    student_name="Ali",
                    raw_ocr_name="Ali",
                    score=sub_45_stub.score,
                    total=sub_45_stub.total,
                    answers_json=sub_45_stub.answers_json,
                )

                exam_30 = await create_exam(
                    session,
                    teacher_id=teacher.id,
                    title="DTM-30 Live",
                    group_name="11-DTM",
                    closed_count=30,
                    open_count=0,
                    answer_key_json=dtm_key,
                    sections_json=[{"type": "mcq_4", "start": 1, "end": 30}],
                )
                sub_30_stub = _make_sub_from_correct_set(
                    2, "Vali", dtm_key, {str(i) for i in range(1, 26)}
                )
                sub_30 = await create_submission(
                    session,
                    exam_id=exam_30.id,
                    student_name="Vali",
                    raw_ocr_name="Vali",
                    score=sub_30_stub.score,
                    total=sub_30_stub.total,
                    answers_json=sub_30_stub.answers_json,
                )
                await session.commit()

            assert "UZBMB 1PL Rash" in _format_grading_mode_line(exam_45)
            assert "100% foiz tizimi" in _format_grading_mode_line(exam_30)

            exp_45 = await _get_submission_rasch_explanation(exam_45, sub_45.id)
            assert exp_45 is not None
            assert exp_45["total"] == 55
            assert exp_45["is_small_cohort"] is True
            assert exp_45["grade"] in ("A+", "A", "B+", "B", "C+", "C", UZBMB_NO_CERT_LABEL)

            exp_30 = await _get_submission_rasch_explanation(exam_30, sub_30.id)
            assert exp_30 is None
        finally:
            await engine.dispose()

    asyncio.run(_run())
