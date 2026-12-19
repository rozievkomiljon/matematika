"""Authentic UZBMB 1PL Rasch (JMLE) grading engine, mode routing & item analytics.

Grading mode routing:
  * **45-question Milliy Sertifikat** (``is_milliy_sertifikat_45(exam) == True``):
    Iterative 1PL Rasch Joint Maximum Likelihood Estimation (JMLE) computing
    mean-centered item difficulties ``beta`` (logits), student abilities
    ``theta`` (logits), extreme-score smoothing, Small-Cohort Hybrid Stabilizer
    when ``N < 20``, official UZBMB ``Z-ball`` / ``T-ball = 50 + 10 * Z`` and
    certificate grades (``A+``..``C`` / ``Sertifikatsiz``), difficulty tiers
    (``Oson`` / ``O'rta`` / ``Qiyin``), and structured ``"Nima uchun B+?"``
    explanations.
  * **30-question DTM & all custom exams** (``is_milliy_sertifikat_45(exam) == False``):
    Pure 100% percentage scoring mode (no Rasch T-ball, no A+/B+/C+ labels).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from statistics import median
from typing import Any

import numpy as np

from app.services.math_grader import are_math_equivalent


# ---------------------------------------------------------------------------
# UZBMB 1PL Rasch constants & thresholds
# ---------------------------------------------------------------------------

SMALL_COHORT_THRESHOLD = 20
REF_THETA_MEAN = 0.0
REF_THETA_SD = 1.25

# Official UZBMB Milliy Sertifikat T-ball grade ladder (descending)
UZBMB_GRADE_THRESHOLDS: tuple[tuple[str, float], ...] = (
    ("A+", 70.0),
    ("A", 65.0),
    ("B+", 60.0),
    ("B", 55.0),
    ("C+", 50.0),
    ("C", 46.0),
)
UZBMB_NO_CERT_LABEL = "Sertifikatsiz"

TIER_OSON = "Oson"
TIER_ORTA = "O'rta"
TIER_QIYIN = "Qiyin"


def uzbmb_grade_from_t_score(t_score: float) -> str:
    """Map an official UZBMB T-ball to its certificate grade."""
    t_val = round(float(t_score), 1)
    for grade, threshold in UZBMB_GRADE_THRESHOLDS:
        if t_val >= threshold:
            return grade
    return UZBMB_NO_CERT_LABEL


def next_uzbmb_grade_info(t_score: float) -> tuple[str | None, float | None, float]:
    """Return ``(next_grade, next_threshold, gap_to_next)`` for a T-ball."""
    t_val = round(float(t_score), 1)
    current = uzbmb_grade_from_t_score(t_val)
    if current == "A+":
        return None, None, 0.0
    if current == UZBMB_NO_CERT_LABEL:
        next_grade, next_threshold = UZBMB_GRADE_THRESHOLDS[-1]
        return next_grade, next_threshold, round(max(0.0, next_threshold - t_val), 1)
    for idx, (grade, _threshold) in enumerate(UZBMB_GRADE_THRESHOLDS):
        if grade == current and idx > 0:
            next_grade, next_threshold = UZBMB_GRADE_THRESHOLDS[idx - 1]
            return next_grade, next_threshold, round(max(0.0, next_threshold - t_val), 1)
    return None, None, 0.0


def classify_difficulty_tier(beta: float) -> str:
    """Classify item difficulty logit ``beta`` into ``Oson`` / ``O'rta`` / ``Qiyin``."""
    b = float(beta)
    if b < -0.5:
        return TIER_OSON
    if b > 0.5:
        return TIER_QIYIN
    return TIER_ORTA


def _exam_attr(exam: Any, name: str, default: Any = None) -> Any:
    if exam is None:
        return default
    if isinstance(exam, dict):
        return exam.get(name, default)
    return getattr(exam, name, default)


def _base_question_number(q: str) -> str:
    m = re.match(r"^(\d+)", str(q).strip())
    return m.group(1) if m else str(q).strip()


def is_milliy_sertifikat_45(exam: Any) -> bool:
    """Return ``True`` ONLY for 45-question Milliy Sertifikat exams.

    Matches:
      * explicit preset ``milliy_sertifikat_45`` / ``milliy_sertifikat``,
      * 45-question / 55-item ``1–35`` + ``36a–45b`` ``sections_json`` layout,
      * answer keys with 55 ``1–35`` + ``36a–45b`` items or 45 distinct questions.

    Returns ``False`` for 30-question DTM exams and all custom question counts
    (10, 20, 25, 40, etc.).
    """
    if exam is None:
        return False

    preset = str(_exam_attr(exam, "preset", "") or "").strip().lower()
    if preset in ("milliy_sertifikat_45", "milliy_sertifikat"):
        return True
    if preset:
        return False

    mode = str(_exam_attr(exam, "grading_mode", "") or "").strip().lower()
    if mode in ("rasch", "milliy_sertifikat_45", "milliy_sertifikat"):
        return True
    if mode:
        return False

    closed_count = _exam_attr(exam, "closed_count", None)
    open_count = _exam_attr(exam, "open_count", None)
    declared_total: int | None = None
    if closed_count is not None and open_count is not None:
        try:
            declared_total = int(closed_count) + int(open_count)
        except (TypeError, ValueError):
            declared_total = None

    sections = _exam_attr(exam, "sections_json", None) or []
    sec_questions = 0
    sec_items = 0
    has_open_ab = False
    if isinstance(sections, list):
        for sec in sections:
            if not isinstance(sec, dict):
                continue
            s_type = str(sec.get("type") or "")
            try:
                span = max(0, int(sec.get("end", 0)) - int(sec.get("start", 0)) + 1)
            except (TypeError, ValueError):
                span = 0
            sec_questions += span
            if s_type == "open_ab":
                has_open_ab = True
                sec_items += span * 2
            else:
                sec_items += span

    # Canonical Milliy Sertifikat 45 layout: 1-35 MCQ + 36a-45b open_ab (55 items)
    if sec_questions == 45 and sec_items == 55 and has_open_ab:
        if declared_total is not None and declared_total not in (0, 45, 55):
            return False
        return True

    # Inspect configured answer key (V1 or legacy answer_key_json)
    answer_key = _exam_attr(exam, "answer_key_json", None)
    if not answer_key and hasattr(exam, "get_answer_key"):
        try:
            answer_key = exam.get_answer_key("1")
        except Exception:  # noqa: BLE001
            answer_key = None

    closed_key, open_key = _split_answer_key(answer_key)
    key_items = len(closed_key) + len(open_key)
    if key_items > 0:
        has_ab_key = any(re.match(r"^\d+[ab]$", q.lower()) for q in open_key)
        base_nums = {_base_question_number(q) for q in closed_key} | {
            _base_question_number(q) for q in open_key
        }
        if key_items == 55 and len(closed_key) == 35 and has_ab_key:
            return True
        if len(base_nums) == 45:
            return True
        return False

    total_questions = _exam_attr(exam, "total_questions", None)
    if total_questions is not None:
        try:
            return int(total_questions) == 45
        except (TypeError, ValueError):
            pass

    if declared_total is not None:
        return declared_total == 45 and sec_questions in (0, 45)

    return sec_questions == 45


def grade_badge(percentage: float) -> str:
    """Legacy percentage badge helper kept for backward compatibility."""
    if percentage >= 86.0:
        return "A+"
    if percentage >= 76.0:
        return "A"
    if percentage >= 66.0:
        return "B+"
    if percentage >= 56.0:
        return "B"
    if percentage >= 46.0:
        return "C+"
    if percentage >= 36.0:
        return "C"
    return "-"


def _split_answer_key(answer_key: dict | None) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(closed_key, open_key)`` supporting nested and flat key shapes."""
    ak = answer_key or {}
    if not isinstance(ak, dict) or not ak:
        return {}, {}
    if "closed" in ak or "open" in ak:
        closed = {str(k): str(v) for k, v in (ak.get("closed") or {}).items()}
        open_ = {str(k): str(v) for k, v in (ak.get("open") or {}).items()}
        return closed, open_
    closed = {}
    open_ = {}
    for k, v in ak.items():
        ks = str(k).strip()
        vs = str(v).strip()
        if re.match(r"^\d+$", ks) and re.match(r"^[A-Fa-f]$", vs, re.IGNORECASE):
            closed[ks] = vs.upper()
        else:
            open_[ks] = vs
    return closed, open_


def _natural_q_key(q: str) -> tuple[int, str]:
    m = re.match(r"^(\d+)(.*)$", str(q))
    if m:
        return int(m.group(1)), m.group(2)
    return (10**9, str(q))


def _is_question_correct(
    sub: Any,
    q: str,
    correct_ans: str,
    *,
    is_closed: bool,
) -> bool:
    ans_json = getattr(sub, "answers_json", None) or {}
    if not isinstance(ans_json, dict):
        return False

    overridden = {str(x) for x in (ans_json.get("overridden") or [])}
    if q in overridden:
        return True

    bucket = ans_json.get("closed" if is_closed else "open")
    if isinstance(bucket, dict) and q in bucket:
        student_val = bucket[q]
        if student_val is None or str(student_val).strip() == "":
            return False
        if is_closed:
            return str(student_val).strip().upper() == str(correct_ans).strip().upper()
        return are_math_equivalent(student_val, correct_ans)

    wrong = {str(x) for x in (ans_json.get("wrong") or [])}
    if q in wrong:
        return False
    return False


def _weight_for_solve_rate(p_q: float) -> float:
    if p_q >= 0.70:
        return 1.0
    if p_q >= 0.40:
        return 2.0
    return 3.0


def _correct_answer_for_sub(
    sub: Any,
    q: str,
    default_correct: str,
    *,
    is_closed: bool,
    variants_split: dict[str, tuple[dict[str, str], dict[str, str]]] | None = None,
) -> str:
    if variants_split:
        v = str(getattr(sub, "variant", "1") or "1").strip()
        if v in variants_split:
            closed_v, open_v = variants_split[v]
            bucket = closed_v if is_closed else open_v
            if q in bucket:
                return bucket[q]
    return default_correct


def _split_variants_map(
    variants_map: dict[str, dict] | None,
) -> dict[str, tuple[dict[str, str], dict[str, str]]] | None:
    if not isinstance(variants_map, dict) or len(variants_map) <= 1:
        return None
    return {str(v): _split_answer_key(k) for v, k in variants_map.items()}


def compute_adaptive_group_scores(
    submissions: list[Any],
    answer_key: dict | None,
    *,
    variants_map: dict[str, dict] | None = None,
) -> dict[str, Any]:
    """Compute adaptive 1 / 2 / 3 point scores and question difficulty stats.

    Returns::

        {
            "per_submission": {
                <sub_id_or_idx>: {
                    "weighted_score": float,
                    "weighted_total": float,
                    "weighted_pct": float,
                    "grade_level": str,
                },
                ...
            },
            "per_question": {
                "1": {"solve_rate": float, "weight": float, "correct_count": int, "total_count": int},
                ...
            },
            "hardest_questions": [
                {"question": str, "solve_rate": float, "weight": float, "correct_count": int, "total_count": int},
                ...  # top 5 most-missed questions
            ],
            "weighted_total": float,
        }
    """
    closed_key, open_key = _split_answer_key(answer_key)
    all_questions: list[tuple[str, str, bool]] = [
        (q, closed_key[q], True) for q in sorted(closed_key, key=_natural_q_key)
    ] + [
        (q, open_key[q], False) for q in sorted(open_key, key=_natural_q_key)
    ]

    if not submissions:
        return {
            "per_submission": {},
            "per_question": {},
            "hardest_questions": [],
            "weighted_total": 0.0,
        }

    # When no answer key exists (e.g. minimal DB fixtures), fall back cleanly to raw scores
    if not all_questions:
        per_submission: dict[Any, dict[str, Any]] = {}
        for idx, sub in enumerate(submissions):
            sub_key = sub.id if getattr(sub, "id", None) is not None else idx
            raw_score = float(getattr(sub, "score", 0.0) or 0.0)
            raw_total = float(getattr(sub, "total", 0.0) or 0.0)
            raw_pct = float(getattr(sub, "percentage", 0.0) or 0.0)
            if raw_pct == 0.0 and raw_total > 0:
                raw_pct = round((raw_score / raw_total) * 100, 2)
            per_submission[sub_key] = {
                "weighted_score": raw_score,
                "weighted_total": raw_total,
                "weighted_pct": raw_pct,
                "grade_level": grade_badge(raw_pct),
            }
        return {
            "per_submission": per_submission,
            "per_question": {},
            "hardest_questions": [],
            "weighted_total": 0.0,
        }

    n_subs = len(submissions)
    per_question: dict[str, dict[str, Any]] = {}
    solved_matrix: dict[str, list[bool]] = {}
    weighted_total = 0.0
    variants_split = _split_variants_map(variants_map)

    for q, correct_ans, is_closed in all_questions:
        solved_flags = [
            _is_question_correct(
                sub,
                q,
                _correct_answer_for_sub(
                    sub,
                    q,
                    correct_ans,
                    is_closed=is_closed,
                    variants_split=variants_split,
                ),
                is_closed=is_closed,
            )
            for sub in submissions
        ]
        solved_matrix[q] = solved_flags
        correct_count = sum(1 for ok in solved_flags if ok)
        p_q = correct_count / float(n_subs)
        w_q = _weight_for_solve_rate(p_q)
        weighted_total += w_q
        per_question[q] = {
            "solve_rate": round(p_q, 4),
            "weight": w_q,
            "correct_count": correct_count,
            "total_count": n_subs,
        }

    per_submission = {}
    for idx, sub in enumerate(submissions):
        sub_key = sub.id if getattr(sub, "id", None) is not None else idx
        w_score = 0.0
        for q, _, _ in all_questions:
            if solved_matrix[q][idx]:
                w_score += per_question[q]["weight"]
        w_pct = round((w_score / weighted_total) * 100, 2) if weighted_total > 0 else 0.0
        per_submission[sub_key] = {
            "weighted_score": w_score,
            "weighted_total": weighted_total,
            "weighted_pct": w_pct,
            "grade_level": grade_badge(w_pct),
        }

    hardest_sorted = sorted(
        (
            {"question": q, **info}
            for q, info in per_question.items()
        ),
        key=lambda item: (item["solve_rate"], -item["weight"], _natural_q_key(item["question"])),
    )

    return {
        "per_submission": per_submission,
        "per_question": per_question,
        "hardest_questions": hardest_sorted[:5],
        "weighted_total": weighted_total,
    }


# ---------------------------------------------------------------------------
# Phase 3 — Question-level item analysis & class insights
# ---------------------------------------------------------------------------


def list_exam_questions(
    answer_key: dict | None,
) -> list[tuple[str, str, bool]]:
    """Return ``[(question, correct_answer, is_closed), ...]`` in natural order."""
    closed_key, open_key = _split_answer_key(answer_key)
    return [
        (q, closed_key[q], True) for q in sorted(closed_key, key=_natural_q_key)
    ] + [(q, open_key[q], False) for q in sorted(open_key, key=_natural_q_key)]


def _student_answer(sub: Any, question: str, *, is_closed: bool) -> Any:
    ans_json = getattr(sub, "answers_json", None) or {}
    if not isinstance(ans_json, dict):
        return None
    bucket = ans_json.get("closed" if is_closed else "open") or {}
    if not isinstance(bucket, dict):
        return None
    return bucket.get(question)


def build_correctness_matrix(
    submissions: list[Any],
    answer_key: dict | None,
    *,
    variants_map: dict[str, dict] | None = None,
) -> dict[Any, dict[str, bool]]:
    """Map each submission key to ``{question: is_correct}`` for the whole exam."""
    questions = list_exam_questions(answer_key)
    variants_split = _split_variants_map(variants_map)
    matrix: dict[Any, dict[str, bool]] = {}
    for idx, sub in enumerate(submissions):
        sub_key = sub.id if getattr(sub, "id", None) is not None else idx
        matrix[sub_key] = {
            q: _is_question_correct(
                sub,
                q,
                _correct_answer_for_sub(
                    sub,
                    q,
                    correct_ans,
                    is_closed=is_closed,
                    variants_split=variants_split,
                ),
                is_closed=is_closed,
            )
            for q, correct_ans, is_closed in questions
        }
    return matrix


def _format_wrong_token(value: Any, is_closed: bool) -> str:
    token = str(value).strip()
    if is_closed:
        return token.upper()
    return token[:40]


def compute_item_analysis(
    submissions: list[Any],
    answer_key: dict | None,
    *,
    variants_map: dict[str, dict] | None = None,
) -> dict[str, Any]:
    """Per-question accuracy, distractor analysis and the hardest questions.

    Returns::

        {
            "per_question": {
                "1": {
                    "question": "1",
                    "type": "closed" | "open",
                    "correct_answer": "A",
                    "correct_count": 3,
                    "total_count": 4,
                    "accuracy": 75.0,           # percent
                    "error_rate": 25.0,         # percent
                    "most_common_wrong": "B" | "1/3" | None,
                    "most_common_wrong_count": 2,
                    "wrong_distribution": {"B": 2, "C": 1},
                },
                ...
            },
            "hardest_questions": [ ...top 3 by lowest accuracy... ],
        }
    """
    questions = list_exam_questions(answer_key)
    if not submissions or not questions:
        return {"per_question": {}, "hardest_questions": []}

    n_subs = len(submissions)
    per_question: dict[str, dict[str, Any]] = {}
    variants_split = _split_variants_map(variants_map)

    for q, correct_ans, is_closed in questions:
        wrong_answers: Counter[str] = Counter()
        correct_count = 0
        for sub in submissions:
            expected_ans = _correct_answer_for_sub(
                sub,
                q,
                correct_ans,
                is_closed=is_closed,
                variants_split=variants_split,
            )
            if _is_question_correct(sub, q, expected_ans, is_closed=is_closed):
                correct_count += 1
                continue
            value = _student_answer(sub, q, is_closed=is_closed)
            if value is None or str(value).strip() == "":
                continue
            wrong_answers[_format_wrong_token(value, is_closed)] += 1

        accuracy = round((correct_count / n_subs) * 100, 1) if n_subs else 0.0
        most_common_wrong: str | None = None
        most_common_wrong_count = 0
        if wrong_answers:
            most_common_wrong, most_common_wrong_count = sorted(
                wrong_answers.items(), key=lambda kv: (-kv[1], kv[0])
            )[0]

        per_question[q] = {
            "question": q,
            "type": "closed" if is_closed else "open",
            "correct_answer": correct_ans,
            "correct_count": correct_count,
            "total_count": n_subs,
            "accuracy": accuracy,
            "error_rate": round(100.0 - accuracy, 1),
            "most_common_wrong": most_common_wrong,
            "most_common_wrong_count": most_common_wrong_count,
            "wrong_distribution": dict(wrong_answers.most_common(5)),
        }

    hardest = sorted(
        per_question.values(),
        key=lambda item: (item["accuracy"], _natural_q_key(item["question"])),
    )[:3]
    return {"per_question": per_question, "hardest_questions": hardest}


_DISTRIBUTION_LABELS = ["0–20%", "21–40%", "41–60%", "61–80%", "81–100%"]


def _distribution_bucket(percentage: float) -> int:
    if percentage <= 20:
        return 0
    if percentage <= 40:
        return 1
    if percentage <= 60:
        return 2
    if percentage <= 80:
        return 3
    return 4


def compute_class_statistics(submissions: list[Any]) -> dict[str, Any]:
    """Participant count, mean/median/max/min and score distribution buckets."""
    count = len(submissions)
    if count == 0:
        return {
            "count": 0,
            "mean_score": 0.0,
            "median_score": 0.0,
            "max_score": 0.0,
            "min_score": 0.0,
            "mean_pct": 0.0,
            "median_pct": 0.0,
            "max_pct": 0.0,
            "min_pct": 0.0,
            "distribution": [
                {"label": label, "count": 0} for label in _DISTRIBUTION_LABELS
            ],
        }

    scores = [float(getattr(sub, "score", 0.0) or 0.0) for sub in submissions]
    pcts = [float(getattr(sub, "percentage", 0.0) or 0.0) for sub in submissions]

    buckets = [0] * len(_DISTRIBUTION_LABELS)
    for pct in pcts:
        buckets[_distribution_bucket(pct)] += 1

    return {
        "count": count,
        "mean_score": round(sum(scores) / count, 2),
        "median_score": round(float(median(scores)), 2),
        "max_score": round(max(scores), 2),
        "min_score": round(min(scores), 2),
        "mean_pct": round(sum(pcts) / count, 1),
        "median_pct": round(float(median(pcts)), 1),
        "max_pct": round(max(pcts), 1),
        "min_pct": round(min(pcts), 1),
        "distribution": [
            {"label": label, "count": buckets[idx]}
            for idx, label in enumerate(_DISTRIBUTION_LABELS)
        ],
    }


def _norm_sub_variant(sub: Any) -> str:
    raw = str(getattr(sub, "variant", "1") or "1").strip()
    if raw.lower().startswith("v") and raw[1:].isdigit():
        return raw[1:]
    return raw if raw else "1"


def compute_distractor_alerts(
    submissions: list[Any],
    answer_key: dict | None,
    *,
    variants_map: dict[str, dict] | None = None,
    min_wrong_pct: float = 45.0,
    min_participants: int = 2,
) -> list[dict[str, Any]]:
    """Detect possible answer-key errors or dominant distractors.

    Flags any closed question where a single wrong option was picked by
    ``>= min_wrong_pct`` (default 45%) of students AND strictly more students
    than picked the keyed answer. Evaluates per variant when multiple variants
    exist so V1 and V2 keys are checked cleanly without cross-contamination.
    """
    if not submissions:
        return []

    variants_split = _split_variants_map(variants_map)
    alerts: list[dict[str, Any]] = []

    if variants_split:
        grouped: dict[str, list[Any]] = {}
        for sub in submissions:
            v = _norm_sub_variant(sub)
            grouped.setdefault(v, []).append(sub)

        eval_buckets: list[tuple[str | None, list[Any], dict[str, str]]] = []
        for v in sorted(grouped, key=lambda x: (0, int(x)) if x.isdigit() else (1, x)):
            if v in variants_split:
                closed_k = variants_split[v][0]
            else:
                closed_k = _split_answer_key(answer_key)[0]
            eval_buckets.append((v, grouped[v], closed_k))
    else:
        closed_k = _split_answer_key(answer_key)[0]
        eval_buckets = [(None, submissions, closed_k)]

    for var_label, bucket_subs, closed_key in eval_buckets:
        n = len(bucket_subs)
        if n < min_participants or not closed_key:
            continue
        for q in sorted(closed_key, key=_natural_q_key):
            expected = str(closed_key[q]).strip().upper()
            correct_count = 0
            wrong_counts: Counter[str] = Counter()
            for sub in bucket_subs:
                if _is_question_correct(sub, q, expected, is_closed=True):
                    correct_count += 1
                    continue
                val = _student_answer(sub, q, is_closed=True)
                if val is None or str(val).strip() == "":
                    continue
                wrong_counts[str(val).strip().upper()] += 1
            if not wrong_counts:
                continue
            top_wrong, top_count = sorted(
                wrong_counts.items(), key=lambda kv: (-kv[1], kv[0])
            )[0]
            wrong_pct = round((top_count / float(n)) * 100.0, 1)
            if wrong_pct >= min_wrong_pct and top_count > correct_count:
                pct_str = str(int(wrong_pct)) if float(wrong_pct).is_integer() else f"{wrong_pct:g}"
                v_suffix = f" (V{var_label})" if var_label is not None else ""
                alerts.append(
                    {
                        "question": q,
                        "variant": var_label,
                        "picked_option": top_wrong,
                        "picked_count": top_count,
                        "picked_pct": wrong_pct,
                        "correct_option": expected,
                        "correct_count": correct_count,
                        "total_count": n,
                        "message": (
                            f"🚨 {q}-savol{v_suffix}: {pct_str}% o'quvchi {top_wrong} ni "
                            f"belgilagan (kalit: {expected}) — kalitni tekshiring!"
                        ),
                    }
                )

    alerts.sort(
        key=lambda a: (-float(a["picked_pct"]), _natural_q_key(a["question"]), str(a["variant"] or ""))
    )
    return alerts


def compute_variant_fairness(submissions: list[Any]) -> dict[str, Any]:
    """Compare Variant 1 vs Variant 2 (or V1..V4) participant counts, mean %, and difficulty delta."""
    if not submissions:
        return {
            "has_comparison": False,
            "variants": {},
            "delta_pct": 0.0,
            "harder_variant": None,
            "easier_variant": None,
        }

    grouped: dict[str, list[Any]] = {}
    for sub in submissions:
        v = _norm_sub_variant(sub)
        grouped.setdefault(v, []).append(sub)

    if len(grouped) < 2:
        return {
            "has_comparison": False,
            "variants": {},
            "delta_pct": 0.0,
            "harder_variant": None,
            "easier_variant": None,
        }

    per_variant: dict[str, dict[str, Any]] = {}
    for v in sorted(grouped, key=lambda x: (0, int(x)) if x.isdigit() else (1, x)):
        subs = grouped[v]
        pcts = [float(getattr(s, "percentage", 0.0) or 0.0) for s in subs]
        scores = [float(getattr(s, "score", 0.0) or 0.0) for s in subs]
        per_variant[v] = {
            "count": len(subs),
            "mean_pct": round(sum(pcts) / len(subs), 1),
            "mean_score": round(sum(scores) / len(subs), 2),
        }

    ordered_by_mean = sorted(
        per_variant.items(), key=lambda kv: (kv[1]["mean_pct"], kv[0])
    )
    harder_v, harder_info = ordered_by_mean[0]
    easier_v, easier_info = ordered_by_mean[-1]
    delta_pct = round(float(easier_info["mean_pct"]) - float(harder_info["mean_pct"]), 1)

    return {
        "has_comparison": True,
        "variants": per_variant,
        "delta_pct": delta_pct,
        "harder_variant": harder_v,
        "easier_variant": easier_v,
    }


# ---------------------------------------------------------------------------
# Authentic UZBMB 1PL Rasch (JMLE) Engine & "Nima uchun B+?" Explainer
# ---------------------------------------------------------------------------


def _fmt_pct_compact(val: float) -> str:
    r = round(float(val), 1)
    return str(int(r)) if float(r).is_integer() else f"{r:.1f}"


def _short_q_preview(questions: list[str], limit: int = 4) -> str:
    if not questions:
        return ""
    if len(questions) <= limit:
        return ", ".join(questions)
    return ", ".join(questions[:limit]) + f" (+{len(questions) - limit})"


def explain_student_rasch(
    *,
    raw_score: float,
    total: float,
    logit: float,
    z_score: float,
    t_score: float,
    item_correctness: dict[str, bool],
    per_question: dict[str, dict[str, Any]],
    cohort_size: int = 1,
    is_small_cohort: bool | None = None,
) -> dict[str, Any]:
    """Build the structured per-student Rasch breakdown and Uzbek explainer.

    Produces tier accuracies (``Oson`` / ``O'rta`` / ``Qiyin``), wrong questions
    grouped by difficulty tier, exact gap to the next UZBMB grade, and a concise
    Uzbek ``"Nima uchun [Daraja]?"`` explanation.
    """
    t_rounded = round(float(t_score), 1)
    z_rounded = round(float(z_score), 2)
    theta_rounded = round(float(logit), 2)
    accuracy_pct = round((float(raw_score) / float(total)) * 100.0, 1) if total > 0 else 0.0

    grade = uzbmb_grade_from_t_score(t_rounded)
    next_grade, next_threshold, gap_to_next = next_uzbmb_grade_info(t_rounded)
    if next_grade is not None and next_threshold is not None:
        gap_text = (
            f"{next_grade} darajaga ({next_threshold:.1f}) +{gap_to_next:.1f} ball yetmadi"
        )
    else:
        gap_text = "Eng yuqori daraja (A+)"

    ordered_qs = sorted(per_question.keys(), key=_natural_q_key)
    tier_buckets: dict[str, dict[str, list[str]]] = {
        TIER_OSON: {"correct": [], "wrong": []},
        TIER_ORTA: {"correct": [], "wrong": []},
        TIER_QIYIN: {"correct": [], "wrong": []},
    }
    all_wrong: list[str] = []
    for q in ordered_qs:
        tier = str(per_question[q].get("tier") or TIER_ORTA)
        if tier not in tier_buckets:
            tier = TIER_ORTA
        if item_correctness.get(q, False):
            tier_buckets[tier]["correct"].append(q)
        else:
            tier_buckets[tier]["wrong"].append(q)
            all_wrong.append(q)

    tiers: dict[str, dict[str, Any]] = {}
    wrong_by_tier: dict[str, list[str]] = {}
    for tier_name in (TIER_OSON, TIER_ORTA, TIER_QIYIN):
        c_qs = tier_buckets[tier_name]["correct"]
        w_qs = tier_buckets[tier_name]["wrong"]
        t_tot = len(c_qs) + len(w_qs)
        t_pct = round((len(c_qs) / float(t_tot)) * 100.0, 1) if t_tot > 0 else 0.0
        tiers[tier_name] = {
            "correct": len(c_qs),
            "total": t_tot,
            "pct": t_pct,
            "correct_questions": c_qs,
            "wrong_questions": w_qs,
            "label": f"{len(c_qs)}/{t_tot} ({_fmt_pct_compact(t_pct)}%)",
        }
        wrong_by_tier[tier_name] = w_qs

    small_flag = (
        bool(is_small_cohort)
        if is_small_cohort is not None
        else int(cohort_size) < SMALL_COHORT_THRESHOLD
    )

    # Concise Uzbek "Nima uchun [Daraja]?" reason
    oson_wrong = wrong_by_tier[TIER_OSON]
    orta_wrong = wrong_by_tier[TIER_ORTA]
    qiyin_correct = tiers[TIER_QIYIN]["correct_questions"]
    qiyin_total = tiers[TIER_QIYIN]["total"]

    reason_parts: list[str] = []
    if oson_wrong and orta_wrong:
        reason_parts.append(
            f"Oson ({len(oson_wrong)} ta: {_short_q_preview(oson_wrong)}) va "
            f"o'rta ({len(orta_wrong)} ta: {_short_q_preview(orta_wrong)}) "
            "savollardagi xatolar T-ballni pasaytirdi."
        )
    elif oson_wrong:
        reason_parts.append(
            f"Oson savollardagi {len(oson_wrong)} ta xato "
            f"({_short_q_preview(oson_wrong)}) T-ballni pasaytirdi."
        )
    elif orta_wrong:
        reason_parts.append(
            f"O'rta savollardagi {len(orta_wrong)} ta xato "
            f"({_short_q_preview(orta_wrong)}) ballni chekladi."
        )
    elif tiers[TIER_OSON]["total"] + tiers[TIER_ORTA]["total"] > 0:
        reason_parts.append("Oson va o'rta savollarning barchasi to'g'ri yechilgan.")

    if qiyin_total > 0:
        if qiyin_correct:
            reason_parts.append(
                f"Qiyin savollardan {len(qiyin_correct)}/{qiyin_total} tasini "
                "yechish T-ballni ko'tardi."
            )
        else:
            reason_parts.append(
                f"Qiyin savollardan hech biri yechilmadi (0/{qiyin_total})."
            )

    if next_grade is not None:
        reason_parts.append(f"{gap_text}.")
    else:
        reason_parts.append("Eng yuqori A+ darajaga erishildi!")

    reason_title = f"Nima uchun {grade}?"
    reason_text = " ".join(reason_parts)

    return {
        "raw_score": int(raw_score) if float(raw_score).is_integer() else round(float(raw_score), 2),
        "total": int(total) if float(total).is_integer() else round(float(total), 2),
        "accuracy_pct": accuracy_pct,
        "logit": theta_rounded,
        "z_score": z_rounded,
        "t_score": t_rounded,
        "grade": grade,
        "next_grade": next_grade,
        "next_threshold": next_threshold,
        "gap_to_next": gap_to_next,
        "gap_text": gap_text,
        "tiers": tiers,
        "wrong_by_tier": wrong_by_tier,
        "wrong_questions": all_wrong,
        "is_small_cohort": small_flag,
        "cohort_size": int(cohort_size),
        "reason_title": reason_title,
        "reason_text": reason_text,
    }


def _safe_finite_float(val: Any, default: float = 0.0) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def _sub_question_correct_for_rasch(
    sub: Any,
    q: str,
    correct_ans: str,
    *,
    is_closed: bool,
    total_items: int = 0,
) -> bool:
    """Resolve binary item correctness, supporting both full and wrong-list-only fixtures."""
    ans_json = getattr(sub, "answers_json", None) or {}
    if isinstance(ans_json, dict):
        has_buckets = bool(ans_json.get("closed")) or bool(ans_json.get("open"))
        if has_buckets:
            return _is_question_correct(sub, q, correct_ans, is_closed=is_closed)
        wrong = {str(x) for x in (ans_json.get("wrong") or [])}
        score = _safe_finite_float(getattr(sub, "score", 0.0), 0.0)
        if score > 0:
            return q not in wrong
        if wrong and total_items > 0 and len(wrong) >= total_items:
            return False
    return False


def compute_rasch_1pl(
    submissions: list[Any],
    answer_key: dict | None,
    *,
    variants_map: dict[str, dict] | None = None,
    max_iter: int = 150,
    tol: float = 1e-5,
) -> dict[str, Any]:
    """Authentic UZBMB 1PL Rasch JMLE estimation with Small-Cohort Hybrid Stabilizer.

    Computes:
      * mean-centered per-question difficulty ``beta`` (logits) and tier
        (``Oson`` / ``O'rta`` / ``Qiyin``),
      * per-student ability ``theta`` (logits) with extreme-score smoothing
        for 0% and 100% scores,
      * Small-Cohort Hybrid Stabilizer when ``N < 20`` anchoring against a
        realistic UZBMB reference distribution (mean=0.0, sd=1.25 logits),
      * ``Z-ball``, ``T-ball = 50 + 10 * Z``, official UZBMB grade (``A+``..``C`` /
        ``Sertifikatsiz``), and ``explain_student_rasch(...)`` for every student.
    """
    if not submissions:
        return {
            "cohort_size": 0,
            "is_small_cohort": True,
            "mean_theta": 0.0,
            "sd_theta": 0.0,
            "eff_mean_theta": REF_THETA_MEAN,
            "eff_sd_theta": REF_THETA_SD,
            "iterations": 0,
            "converged": True,
            "per_question": {},
            "per_submission": {},
        }

    questions = list_exam_questions(answer_key)
    n_subs = len(submissions)
    n_items = len(questions)
    is_small_cohort = n_subs < SMALL_COHORT_THRESHOLD

    # Fallback when answer_key is missing (e.g. score-only stubs)
    if n_items == 0:
        thetas: list[float] = []
        raw_pairs: list[tuple[Any, float, float]] = []
        for idx, sub in enumerate(submissions):
            sub_key = sub.id if getattr(sub, "id", None) is not None else idx
            sc = _safe_finite_float(getattr(sub, "score", 0.0), 0.0)
            tot = _safe_finite_float(getattr(sub, "total", 55.0), 55.0)
            if tot <= 0.0:
                tot = 55.0
            eps = min(0.3, 0.25 * max(tot, 1.0))
            eff_sc = max(eps, min(tot - eps, sc))
            p = max(1e-4, min(1.0 - 1e-4, eff_sc / max(tot, 1.0)))
            thetas.append(math.log(p / (1.0 - p)))
            raw_pairs.append((sub_key, sc, tot))

        arr_theta = np.asarray(thetas, dtype=np.float64)
        sample_mean = float(np.mean(arr_theta))
        sample_sd = float(np.std(arr_theta, ddof=0))
        if is_small_cohort:
            alpha = 0.0 if n_subs <= 1 else (n_subs / float(SMALL_COHORT_THRESHOLD))
            eff_mean = alpha * sample_mean + (1.0 - alpha) * REF_THETA_MEAN
            # Guard against zero variance (all students same score): ensure eff_sd >= REF_THETA_SD * sqrt(1-alpha)
            eff_sd = math.sqrt(max(1e-12, alpha * (sample_sd ** 2) + (1.0 - alpha) * (REF_THETA_SD ** 2)))
        else:
            eff_mean = sample_mean
            eff_sd = sample_sd if sample_sd > 1e-6 else REF_THETA_SD

        per_submission: dict[Any, dict[str, Any]] = {}
        for i, (sub_key, sc, tot) in enumerate(raw_pairs):
            z_val = (float(arr_theta[i]) - eff_mean) / eff_sd
            t_val = max(0.0, min(100.0, 50.0 + 10.0 * z_val))
            per_submission[sub_key] = explain_student_rasch(
                raw_score=sc,
                total=tot,
                logit=float(arr_theta[i]),
                z_score=z_val,
                t_score=t_val,
                item_correctness={},
                per_question={},
                cohort_size=n_subs,
                is_small_cohort=is_small_cohort,
            )
        return {
            "cohort_size": n_subs,
            "is_small_cohort": is_small_cohort,
            "mean_theta": round(sample_mean, 4),
            "sd_theta": round(sample_sd, 4),
            "eff_mean_theta": round(eff_mean, 4),
            "eff_sd_theta": round(eff_sd, 4),
            "iterations": 1,
            "converged": True,
            "per_question": {},
            "per_submission": per_submission,
        }

    # Build binary response matrix X (N x M)
    variants_split = _split_variants_map(variants_map)
    X = np.zeros((n_subs, n_items), dtype=np.float64)
    sub_keys: list[Any] = []
    q_labels: list[str] = [q for q, _, _ in questions]

    for i, sub in enumerate(submissions):
        sub_key = sub.id if getattr(sub, "id", None) is not None else i
        sub_keys.append(sub_key)
        for j, (q, correct_ans, is_closed) in enumerate(questions):
            expected = _correct_answer_for_sub(
                sub,
                q,
                correct_ans,
                is_closed=is_closed,
                variants_split=variants_split,
            )
            if _sub_question_correct_for_rasch(
                sub, q, expected, is_closed=is_closed, total_items=n_items
            ):
                X[i, j] = 1.0

    r_raw = X.sum(axis=1)
    c_raw = X.sum(axis=0)

    # Extreme-score smoothing (Linacre/Winsteps 0.3 adjustment)
    eps_s = min(0.3, 0.25 * n_items)
    r_eff = np.clip(r_raw, eps_s, n_items - eps_s)

    p_s = np.clip(r_eff / float(n_items), 1e-4, 1.0 - 1e-4)
    theta = np.log(p_s / (1.0 - p_s))

    iterations = 0
    converged = False
    prior_reg = 0.02  # Weakly-informative N(0, 7^2) ridge prevents Guttman divergence

    if n_subs == 1:
        # Single-student mode: assign centered indicative item difficulties and
        # solve the exact 1PL ability equation for theta.
        beta = np.where(X[0] > 0.5, -0.6, 0.6).astype(np.float64)
        beta -= beta.mean()
        for it in range(1, max_iter + 1):
            iterations = it
            prev_t = float(theta[0])
            diff = np.clip(theta[0] - beta, -20.0, 20.0)
            p_vec = 1.0 / (1.0 + np.exp(-diff))
            w_vec = p_vec * (1.0 - p_vec)
            grad = (r_eff[0] - p_vec.sum()) - prior_reg * theta[0]
            hess = w_vec.sum() + prior_reg
            step = float(np.clip(grad / hess, -1.0, 1.0))
            theta[0] = float(np.clip(theta[0] + step, -6.0, 6.0))
            if abs(float(theta[0]) - prev_t) < tol:
                converged = True
                break
    else:
        eps_q = min(0.3, 0.25 * n_subs)
        c_eff = np.clip(c_raw, eps_q, n_subs - eps_q)
        p_q = np.clip(c_eff / float(n_subs), 1e-4, 1.0 - 1e-4)
        beta = -np.log(p_q / (1.0 - p_q))
        beta -= beta.mean()

        for it in range(1, max_iter + 1):
            iterations = it
            prev_theta = theta.copy()
            prev_beta = beta.copy()

            # Step 1: Student abilities (theta) given current item difficulties (beta)
            diff = np.clip(theta[:, None] - beta[None, :], -20.0, 20.0)
            P = 1.0 / (1.0 + np.exp(-diff))
            W = P * (1.0 - P)
            grad_s = (r_eff - P.sum(axis=1)) - prior_reg * theta
            hess_s = W.sum(axis=1) + prior_reg
            d_theta = np.clip(grad_s / hess_s, -1.0, 1.0)
            theta = np.clip(theta + d_theta, -6.0, 6.0)

            # Step 2: Item difficulties (beta) given updated abilities (Gauss-Seidel)
            diff = np.clip(theta[:, None] - beta[None, :], -20.0, 20.0)
            P = 1.0 / (1.0 + np.exp(-diff))
            W = P * (1.0 - P)
            grad_q = -(c_eff - P.sum(axis=0)) - prior_reg * beta
            hess_q = W.sum(axis=0) + prior_reg
            d_beta = np.clip(grad_q / hess_q, -1.0, 1.0)
            beta = np.clip(beta + d_beta, -6.0, 6.0)
            beta -= beta.mean()

            max_delta = float(
                max(
                    np.max(np.abs(theta - prev_theta)),
                    np.max(np.abs(beta - prev_beta)),
                )
            )
            if max_delta < tol:
                converged = True
                break

        # Final student ability polish with fixed mean-centered beta
        for _ in range(15):
            prev_theta = theta.copy()
            diff = np.clip(theta[:, None] - beta[None, :], -20.0, 20.0)
            P = 1.0 / (1.0 + np.exp(-diff))
            W = P * (1.0 - P)
            grad_s = (r_eff - P.sum(axis=1)) - prior_reg * theta
            hess_s = W.sum(axis=1) + prior_reg
            d_theta = np.clip(grad_s / hess_s, -1.0, 1.0)
            theta = np.clip(theta + d_theta, -6.0, 6.0)
            if float(np.max(np.abs(theta - prev_theta))) < tol:
                break

    # Enforce exact mean-centering on beta
    beta = beta - beta.mean()

    # Small-Cohort Hybrid Stabilizer (N < 20) vs pure cohort Z-score (N >= 20)
    sample_mean = float(np.mean(theta))
    sample_sd = float(np.std(theta, ddof=0))
    if is_small_cohort:
        alpha = 0.0 if n_subs <= 1 else (n_subs / float(SMALL_COHORT_THRESHOLD))
        eff_mean = alpha * sample_mean + (1.0 - alpha) * REF_THETA_MEAN
        # Guard against zero variance (all students same ability): ensure eff_sd >= REF_THETA_SD * sqrt(1-alpha)
        eff_sd = math.sqrt(max(1e-12, alpha * (sample_sd ** 2) + (1.0 - alpha) * (REF_THETA_SD ** 2)))
    else:
        eff_mean = sample_mean
        eff_sd = sample_sd if sample_sd > 1e-6 else REF_THETA_SD

    per_question: dict[str, dict[str, Any]] = {}
    for j, q in enumerate(q_labels):
        correct_count = int(c_raw[j])
        solve_rate = correct_count / float(n_subs)
        beta_val = round(float(beta[j]), 2)
        per_question[q] = {
            "question": q,
            "beta": beta_val,
            "tier": classify_difficulty_tier(beta_val),
            "solve_rate": round(solve_rate, 4),
            "accuracy": round(solve_rate * 100.0, 1),
            "correct_count": correct_count,
            "total_count": n_subs,
        }

    per_submission = {}
    for i, sub_key in enumerate(sub_keys):
        z_val = (float(theta[i]) - eff_mean) / eff_sd
        t_val = max(0.0, min(100.0, 50.0 + 10.0 * z_val))
        item_corr = {q_labels[j]: bool(X[i, j] > 0.5) for j in range(n_items)}
        per_submission[sub_key] = explain_student_rasch(
            raw_score=float(r_raw[i]),
            total=float(n_items),
            logit=float(theta[i]),
            z_score=z_val,
            t_score=t_val,
            item_correctness=item_corr,
            per_question=per_question,
            cohort_size=n_subs,
            is_small_cohort=is_small_cohort,
        )

    return {
        "cohort_size": n_subs,
        "is_small_cohort": is_small_cohort,
        "mean_theta": round(sample_mean, 4),
        "sd_theta": round(sample_sd, 4),
        "eff_mean_theta": round(eff_mean, 4),
        "eff_sd_theta": round(eff_sd, 4),
        "iterations": iterations,
        "converged": converged,
        "per_question": per_question,
        "per_submission": per_submission,
    }
