"""Phase 9 — Adaptive difficulty weighting (1 / 2 / 3 points) & simplified Rasch scoring.

Computes per-question group solve rates and adaptive weights across an exam's
submissions without mutating raw ``Submission.score`` / ``Submission.total`` in DB.
"""

from __future__ import annotations

import re
from collections import Counter
from statistics import median
from typing import Any

from app.services.math_grader import are_math_equivalent


def grade_badge(percentage: float) -> str:
    """Return Milliy Sertifikat style grade badge for a 0..100 percentage."""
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


def compute_adaptive_group_scores(
    submissions: list[Any], answer_key: dict | None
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

    for q, correct_ans, is_closed in all_questions:
        solved_flags = [
            _is_question_correct(sub, q, correct_ans, is_closed=is_closed)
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
    submissions: list[Any], answer_key: dict | None
) -> dict[Any, dict[str, bool]]:
    """Map each submission key to ``{question: is_correct}`` for the whole exam."""
    questions = list_exam_questions(answer_key)
    matrix: dict[Any, dict[str, bool]] = {}
    for idx, sub in enumerate(submissions):
        sub_key = sub.id if getattr(sub, "id", None) is not None else idx
        matrix[sub_key] = {
            q: _is_question_correct(sub, q, correct_ans, is_closed=is_closed)
            for q, correct_ans, is_closed in questions
        }
    return matrix


def _format_wrong_token(value: Any, is_closed: bool) -> str:
    token = str(value).strip()
    if is_closed:
        return token.upper()
    return token[:40]


def compute_item_analysis(
    submissions: list[Any], answer_key: dict | None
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

    for q, correct_ans, is_closed in questions:
        wrong_answers: Counter[str] = Counter()
        correct_count = 0
        for sub in submissions:
            if _is_question_correct(sub, q, correct_ans, is_closed=is_closed):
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
