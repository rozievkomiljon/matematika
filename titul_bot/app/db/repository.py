"""Clean CRUD repository for Titul Varaq domain models.

Every function receives an open :class:`~sqlalchemy.ext.asyncio.AsyncSession`
and is responsible only for flushing (never committing), so the caller owns the
transaction boundary. This keeps the repository test-friendly and framework
agnostic.
"""

import os
import re
from typing import Any

import cv2
import numpy as np
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Exam, StudentGroup, Submission, Teacher, default_sections_json

# Unsafe filesystem characters (plus whitespace) are replaced with "_".
# Uzbek Latin letters are kept as-is.
_UNSAFE_CHARS = re.compile(r'[\s<>:"/\\|?*]+')


def _num_str(value: float) -> str:
    """Format a number cleanly: ``40.0 -> "40"``, ``40.5 -> "40.5"``."""
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}"


def _sanitize_student_name(name: str) -> str:
    """Replace spaces/unsafe filesystem chars with ``_``; keep Uzbek Latin."""
    cleaned = _UNSAFE_CHARS.sub("_", name.strip()).strip("_")
    return cleaned or "NoName"


def _build_renamed_filename(score: float, total: float, student_name: str) -> str:
    """``{score_str}_{total_str} - {sanitized_student_name}.jpg``."""
    return f"{_num_str(score)}_{_num_str(total)} - {_sanitize_student_name(student_name)}.jpg"


def build_renamed_filename(
    score: float, total: float, student_name: str
) -> str:
    """Public helper returning the canonical annotated-JPG filename."""
    return _build_renamed_filename(score, total, student_name)


# ---------------------------------------------------------------------------
# Teacher
# ---------------------------------------------------------------------------


async def create_teacher(
    session: AsyncSession,
    *,
    telegram_id: int,
    full_name: str,
) -> Teacher:
    teacher = Teacher(telegram_id=telegram_id, full_name=full_name)
    session.add(teacher)
    await session.flush()
    await session.refresh(teacher)
    return teacher


async def get_teacher(
    session: AsyncSession,
    *,
    teacher_id: int | None = None,
    telegram_id: int | None = None,
) -> Teacher | None:
    if teacher_id is None and telegram_id is None:
        return None
    stmt = select(Teacher)
    if teacher_id is not None:
        stmt = stmt.where(Teacher.id == teacher_id)
    else:
        stmt = stmt.where(Teacher.telegram_id == telegram_id)
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


async def get_teachers(session: AsyncSession) -> list[Teacher]:
    result = await session.execute(select(Teacher).order_by(Teacher.created_at.desc()))
    return list(result.scalars().all())


# ---------------------------------------------------------------------------
# StudentGroup
# ---------------------------------------------------------------------------


async def create_group(
    session: AsyncSession,
    *,
    teacher_id: int,
    name: str,
    roster: list[str] | None = None,
) -> StudentGroup:
    group = StudentGroup(
        teacher_id=teacher_id,
        name=name.strip(),
        roster_json=list(roster) if roster is not None else [],
    )
    session.add(group)
    await session.flush()
    await session.refresh(group)
    return group


async def get_group(
    session: AsyncSession, *, group_id: int
) -> StudentGroup | None:
    result = await session.execute(
        select(StudentGroup).where(StudentGroup.id == group_id)
    )
    return result.scalar_one_or_none()


async def list_groups(
    session: AsyncSession, *, teacher_id: int
) -> list[StudentGroup]:
    result = await session.execute(
        select(StudentGroup)
        .where(StudentGroup.teacher_id == teacher_id)
        .order_by(StudentGroup.created_at.desc(), StudentGroup.id.desc())
    )
    return list(result.scalars().all())


async def rename_group(
    session: AsyncSession, *, group_id: int, new_name: str
) -> StudentGroup | None:
    """Rename a group and sync ``Exam.group_name`` on all linked exams."""
    group = await get_group(session, group_id=group_id)
    if group is None:
        return None
    cleaned = new_name.strip()
    group.name = cleaned
    await session.execute(
        update(Exam).where(Exam.group_id == group_id).values(group_name=cleaned)
    )
    await session.flush()
    await session.refresh(group)
    return group


async def update_group_roster(
    session: AsyncSession, *, group_id: int, roster: list[str]
) -> StudentGroup | None:
    """Update ``StudentGroup.roster_json`` and sync linked exams' ``roster_json``."""
    group = await get_group(session, group_id=group_id)
    if group is None:
        return None
    cleaned = [item.strip() for item in roster if item and item.strip()]
    group.roster_json = cleaned
    await session.execute(
        update(Exam).where(Exam.group_id == group_id).values(roster_json=cleaned)
    )
    await session.flush()
    await session.refresh(group)
    return group


async def delete_group(session: AsyncSession, *, group_id: int) -> bool:
    """Delete a group and unlink any associated exams (preserving exams/submissions)."""
    group = await get_group(session, group_id=group_id)
    if group is None:
        return False
    await session.execute(
        update(Exam).where(Exam.group_id == group_id).values(group_id=None)
    )
    await session.delete(group)
    await session.flush()
    return True


# ---------------------------------------------------------------------------
# Exam
# ---------------------------------------------------------------------------


async def create_exam(
    session: AsyncSession,
    *,
    teacher_id: int,
    title: str,
    group_id: int | None = None,
    group_name: str | None = None,
    closed_count: int = 35,
    open_count: int = 10,
    answer_key_json: dict | None = None,
    sections_json: list[dict] | None = None,
    template_map_json: dict | None = None,
    roster_json: list[str] | None = None,
) -> Exam:
    exam = Exam(
        teacher_id=teacher_id,
        title=title,
        group_id=group_id,
        group_name=group_name,
        closed_count=closed_count,
        open_count=open_count,
        answer_key_json=answer_key_json if answer_key_json is not None else {},
        sections_json=sections_json if sections_json is not None else default_sections_json(),
        template_map_json=template_map_json,
        roster_json=roster_json,
    )
    session.add(exam)
    await session.flush()
    await session.refresh(exam)
    return exam


async def rename_exam(
    session: AsyncSession, *, exam_id: int, new_title: str
) -> Exam | None:
    """Rename an exam's title."""
    exam = await get_exam(session, exam_id=exam_id)
    if exam is None:
        return None
    exam.title = new_title.strip()
    await session.flush()
    await session.refresh(exam)
    return exam


async def get_exams_by_group(
    session: AsyncSession, *, group_id: int
) -> list[Exam]:
    result = await session.execute(
        select(Exam)
        .where(Exam.group_id == group_id)
        .order_by(Exam.created_at.desc(), Exam.id.desc())
    )
    return list(result.scalars().all())


async def get_exam(session: AsyncSession, *, exam_id: int) -> Exam | None:
    result = await session.execute(select(Exam).where(Exam.id == exam_id))
    return result.scalar_one_or_none()


async def get_exams_by_teacher(
    session: AsyncSession, *, teacher_id: int
) -> list[Exam]:
    result = await session.execute(
        select(Exam)
        .where(Exam.teacher_id == teacher_id)
        .order_by(Exam.created_at.desc(), Exam.id.desc())
    )
    return list(result.scalars().all())


# ---------------------------------------------------------------------------
# Submission
# ---------------------------------------------------------------------------


async def create_submission(
    session: AsyncSession,
    *,
    exam_id: int,
    student_name: str,
    raw_ocr_name: str,
    score: float = 0.0,
    total: float = 0.0,
    answers_json: dict | None = None,
    low_confidence_json: dict | None = None,
    anomalies_json: dict | None = None,
    raw_image_path: str = "",
    annotated_image_path: str = "",
    renamed_filename: str | None = None,
) -> Submission:
    percentage = round((score / total) * 100, 2) if total > 0 else 0.0
    if renamed_filename is None:
        renamed_filename = _build_renamed_filename(score, total, student_name)
    submission = Submission(
        exam_id=exam_id,
        student_name=student_name,
        raw_ocr_name=raw_ocr_name,
        score=score,
        total=total,
        percentage=percentage,
        answers_json=answers_json if answers_json is not None else {},
        low_confidence_json=low_confidence_json if low_confidence_json is not None else {},
        anomalies_json=anomalies_json if anomalies_json is not None else {},
        raw_image_path=raw_image_path,
        annotated_image_path=annotated_image_path,
        renamed_filename=renamed_filename,
    )
    session.add(submission)
    await session.flush()
    await session.refresh(submission)
    return submission


async def get_submission(session: AsyncSession, *, submission_id: int) -> Submission | None:
    result = await session.execute(
        select(Submission).where(Submission.id == submission_id)
    )
    return result.scalar_one_or_none()


async def delete_submission(session: AsyncSession, *, submission_id: int) -> bool:
    """Delete a submission record from the database."""
    sub = await get_submission(session, submission_id=submission_id)
    if sub is None:
        return False
    await session.delete(sub)
    await session.flush()
    return True


async def get_submissions_by_exam(
    session: AsyncSession, *, exam_id: int
) -> list[Submission]:
    result = await session.execute(
        select(Submission)
        .where(Submission.exam_id == exam_id)
        .order_by(Submission.created_at.desc())
    )
    return list(result.scalars().all())


async def update_submission_name_or_score(
    session: AsyncSession,
    *,
    submission_id: int,
    student_name: str | None = None,
    score: float | None = None,
) -> Submission | None:
    """Update ``student_name`` and/or ``score`` on a submission.

    Whenever either field changes, ``percentage`` is recalculated as
    ``round(score / total * 100, 2)`` (0.0 when ``total`` is 0) and
    ``renamed_filename`` is regenerated as
    ``{score_str}_{total_str} - {sanitized_student_name}.jpg``
    (e.g. ``40_45 - Valiev_Bobur.jpg``).
    """
    submission = await get_submission(session, submission_id=submission_id)
    if submission is None:
        return None

    if student_name is not None:
        submission.student_name = student_name
    if score is not None:
        submission.score = score

    # Recalculate percentage.
    if submission.total > 0:
        submission.percentage = round((submission.score / submission.total) * 100, 2)
    else:
        submission.percentage = 0.0

    # Regenerate renamed filename: {score}_{total} - {name}.jpg
    submission.renamed_filename = _build_renamed_filename(
        submission.score, submission.total, submission.student_name
    )

    await session.flush()
    await session.refresh(submission)
    return submission


def _is_unknown_student_name(name: str | None) -> bool:
    """True for OCR fallbacks such as ``Noma'lum`` / ``Nomalum``."""
    compact = re.sub(r"['’‘ʻʼ`´ˈ\s]+", "", (name or "").lower())
    return compact.startswith("nomalum")


async def get_review_queue(
    session: AsyncSession, *, exam_id: int
) -> list[Submission]:
    """Flagged submissions for the teacher review queue.

    A submission is flagged when the student name could not be recognised
    (``Noma'lum``) or when OMR/OCR produced anomalies (blank / uncertain /
    double-marked / low-confidence questions). Oldest scans are reviewed first.
    """
    submissions = await get_submissions_by_exam(session, exam_id=exam_id)
    flagged = [
        sub
        for sub in reversed(submissions)
        if _is_unknown_student_name(sub.student_name)
        or _is_unknown_student_name(sub.raw_ocr_name)
        or bool(sub.anomalies_json)
    ]
    return flagged


async def update_submission_question(
    session: AsyncSession,
    *,
    submission_id: int,
    question: str,
    correct: bool | None = None,
    answer: str | None = None,
    output_dir: str = "uploads/annotated",
) -> Submission | None:
    """Set a single question correct/wrong or to a new answer, then re-grade.

    Either ``correct`` (toggle ✅/❌) or ``answer`` (typed value) must be given.
    The whole submission is re-scored from its saved answers against
    ``Exam.answer_key_json``, then the annotated JPG and auto-rename filename
    are regenerated so the teacher's card is refreshed immediately.
    """
    from app.services.math_grader import are_math_equivalent
    from app.services.omr_engine import annotate_and_save

    sub = await get_submission(session, submission_id=submission_id)
    if sub is None:
        return None

    exam = await get_exam(session, exam_id=sub.exam_id)
    answer_key = (exam.answer_key_json or {}) if exam else {}
    template_map = (exam.template_map_json or {}) if exam else {}

    closed_key: dict[str, Any] = dict((answer_key.get("closed") or {}))
    open_key: dict[str, Any] = dict((answer_key.get("open") or {}))
    if not closed_key and not open_key and isinstance(answer_key, dict):
        for key, value in answer_key.items():
            key_str = str(key).strip()
            value_str = str(value).strip()
            if re.match(r"^\d+$", key_str) and re.match(
                r"^[A-Fa-f]$", value_str, re.IGNORECASE
            ):
                closed_key[key_str] = value_str.upper()
            else:
                open_key[key_str] = value_str

    q_str = str(question)
    if q_str not in closed_key and q_str not in open_key:
        # Unknown question label: nothing to re-grade against.
        return sub
    is_open = q_str in open_key

    ans_json = dict(sub.answers_json or {})
    closed_saved = dict(ans_json.get("closed") or {})
    open_saved = dict(ans_json.get("open") or {})
    overridden = [str(o) for o in (ans_json.get("overridden") or [])]

    key_value = open_key.get(q_str) if is_open else closed_key.get(q_str)

    if answer is not None:
        new_value = str(answer).strip()
        if not is_open:
            new_value = new_value.upper()
    elif correct is not None:
        # Marking "wrong" stores a blank so it cannot accidentally re-score.
        new_value = str(key_value) if (correct and key_value is not None) else ""
    else:
        return sub

    if is_open:
        open_saved[q_str] = new_value
    else:
        closed_saved[q_str] = new_value

    def _is_correct(q: str) -> bool:
        if q in closed_key:
            got = str(closed_saved.get(q) or "").strip().upper()
            expected = str(closed_key[q]).strip().upper()
            return bool(got) and got == expected
        if q in open_key:
            got = open_saved.get(q)
            if got is None or str(got).strip() == "":
                return False
            return are_math_equivalent(got, open_key[q])
        return False

    score = 0.0
    total = 0.0
    wrong: list[str] = []
    for q in closed_key:
        total += 1.0
        if _is_correct(str(q)):
            score += 1.0
        else:
            wrong.append(str(q))
    for q in open_key:
        total += 1.0
        if _is_correct(str(q)):
            score += 1.0
        else:
            wrong.append(str(q))

    if total <= 0:
        return sub

    if _is_correct(q_str):
        if q_str not in overridden:
            overridden.append(q_str)
    else:
        overridden = [o for o in overridden if o != q_str]

    anomalies = sub.anomalies_json
    if isinstance(anomalies, list):
        anomalies = [
            a
            for a in anomalies
            if not (isinstance(a, dict) and str(a.get("question")) == q_str)
        ]

    answers_view: dict[str, dict] = {}
    for q in closed_key:
        value = closed_saved.get(str(q))
        selected = str(value).strip().upper() if value not in (None, "") else None
        answers_view[str(q)] = {
            "state": "filled" if selected else "blank",
            "selected": selected,
        }

    sub.answers_json = {
        "closed": closed_saved,
        "open": open_saved,
        "wrong": wrong,
        "overridden": overridden,
    }
    sub.anomalies_json = anomalies
    sub.score = score
    sub.total = total
    sub.percentage = round((score / total) * 100, 2) if total > 0 else 0.0
    sub.renamed_filename = _build_renamed_filename(score, total, sub.student_name)

    os.makedirs(output_dir, exist_ok=True)
    base_img = _load_annotation_canvas(sub)
    saved_path, renamed_filename = annotate_and_save(
        base_img,
        template_map or {},
        {
            "score": score,
            "total": total,
            "percentage": sub.percentage,
            "answers": answers_view,
            "anomalies": anomalies or [],
            "answer_key": answer_key,
        },
        sub.student_name,
        output_dir,
    )
    sub.annotated_image_path = saved_path
    sub.renamed_filename = renamed_filename

    await session.flush()
    await session.refresh(sub)
    return sub


def _load_annotation_canvas(sub: Submission) -> np.ndarray:
    """Load an existing annotated/raw image if present, or fall back to a blank A4 canvas."""
    from app.services.omr_engine import read_image

    for candidate in (sub.annotated_image_path, sub.raw_image_path):
        if candidate and os.path.exists(candidate):
            img = read_image(candidate)
            if img is not None:
                return img
    return np.full((1754, 1240, 3), 255, dtype=np.uint8)


async def regrade_exam_submissions(
    session: AsyncSession,
    *,
    exam_id: int,
    new_answer_key: dict,
    output_dir: str = "uploads/annotated",
) -> list[Submission]:
    """Update ``Exam.answer_key_json`` and re-grade all existing submissions.

    Recalculates ``score``, ``total``, ``percentage``, ``renamed_filename``,
    and re-renders annotated JPGs for every submission belonging to ``exam_id``.
    """
    from app.services.math_grader import grade_submission
    from app.services.omr_engine import annotate_and_save

    exam = await get_exam(session, exam_id=exam_id)
    if exam is None:
        return []

    exam.answer_key_json = new_answer_key
    submissions = await get_submissions_by_exam(session, exam_id=exam_id)
    template_map = exam.template_map_json or {}
    os.makedirs(output_dir, exist_ok=True)

    for sub in submissions:
        ans_json = sub.answers_json or {}
        closed_saved = (ans_json.get("closed") or {}) if isinstance(ans_json, dict) else {}
        open_saved = (ans_json.get("open") or {}) if isinstance(ans_json, dict) else {}

        anomaly_by_q: dict[str, str] = {}
        omr_anomalies: list[dict] = []
        if isinstance(sub.anomalies_json, list):
            for item in sub.anomalies_json:
                if isinstance(item, dict) and item.get("question") is not None:
                    q_id = str(item["question"])
                    atype = str(item.get("type", ""))
                    anomaly_by_q[q_id] = atype
                    if atype == "double_mark":
                        omr_anomalies.append(item)

        closed_answers: dict[str, dict] = {}
        for q, selected in closed_saved.items():
            qs = str(q)
            atype = anomaly_by_q.get(qs)
            if atype == "double_mark":
                state = "double_mark"
            elif selected is None or str(selected).strip() == "":
                state = "blank"
            elif atype == "low_confidence":
                state = "low_confidence"
            else:
                state = "filled"
            closed_answers[qs] = {"selected": selected, "state": state}

        open_answers: dict[str, dict] = {}
        for q, val in open_saved.items():
            qs = str(q)
            atype = anomaly_by_q.get(qs)
            if val is None or str(val).strip() == "":
                status = "blank"
                conf = 0.0
            elif atype == "low_confidence":
                status = "low_confidence"
                conf = 0.5
            else:
                status = "filled"
                conf = 1.0
            open_answers[qs] = {"value": val or "", "confidence": conf, "status": status}

        grading_result = grade_submission(
            {"answers": closed_answers, "anomalies": omr_anomalies},
            {"open_answers": open_answers},
            new_answer_key,
        )

        sub.score = float(grading_result["score"])
        sub.total = float(grading_result["total"])
        sub.percentage = float(grading_result["percentage"])
        sub.answers_json = {
            "closed": dict(closed_saved),
            "open": dict(open_saved),
            "wrong": grading_result.get("wrong_questions", []),
        }
        sub.anomalies_json = grading_result.get("anomalies", [])

        base_img = _load_annotation_canvas(sub)
        saved_path, renamed_filename = annotate_and_save(
            base_img,
            template_map,
            {**grading_result, "answer_key": new_answer_key},
            sub.student_name,
            output_dir,
        )
        sub.annotated_image_path = saved_path
        sub.renamed_filename = renamed_filename
        await session.flush()
        await session.refresh(sub)

    await session.flush()
    return submissions


async def override_submission_question(
    session: AsyncSession,
    *,
    submission_id: int,
    question: str,
    points: float = 1.0,
    output_dir: str = "uploads/annotated",
) -> Submission | None:
    """Mark a wrong/anomalous question as correct (+1) on a submission.

    Updates ``answers_json``, removes ``question`` from ``wrong`` and
    ``anomalies_json``, recalculates ``score``, ``percentage``, and
    ``renamed_filename``, and re-renders the annotated JPG.
    """
    from app.services.omr_engine import annotate_and_save

    sub = await get_submission(session, submission_id=submission_id)
    if sub is None:
        return None
    exam = await get_exam(session, exam_id=sub.exam_id)
    template_map = exam.template_map_json if exam else {}
    answer_key = (exam.answer_key_json or {}) if exam else {}

    q_str = str(question)
    ans_json = dict(sub.answers_json or {})
    closed_saved = dict(ans_json.get("closed") or {})
    open_saved = dict(ans_json.get("open") or {})
    wrong_list = [str(w) for w in (ans_json.get("wrong") or [])]
    overridden = [str(o) for o in (ans_json.get("overridden") or [])]

    already_overridden = q_str in overridden
    if not already_overridden:
        overridden.append(q_str)
        if q_str in wrong_list:
            wrong_list.remove(q_str)

        closed_key = (answer_key.get("closed") or {}) if isinstance(answer_key, dict) else {}
        open_key = (answer_key.get("open") or {}) if isinstance(answer_key, dict) else {}
        if q_str in closed_key:
            closed_saved[q_str] = closed_key[q_str]
        elif q_str in open_key:
            open_saved[q_str] = open_key[q_str]

        if isinstance(sub.anomalies_json, list):
            sub.anomalies_json = [
                a for a in sub.anomalies_json
                if not (isinstance(a, dict) and str(a.get("question")) == q_str)
            ]

        sub.score = float(sub.score) + float(points)
        if sub.total > 0 and sub.score > sub.total:
            sub.score = float(sub.total)

    sub.answers_json = {
        "closed": closed_saved,
        "open": open_saved,
        "wrong": wrong_list,
        "overridden": overridden,
    }
    sub.percentage = (
        round((sub.score / sub.total) * 100, 2) if sub.total > 0 else 0.0
    )

    os.makedirs(output_dir, exist_ok=True)
    base_img = _load_annotation_canvas(sub)
    saved_path, renamed_filename = annotate_and_save(
        base_img,
        template_map or {},
        {
            "score": float(sub.score),
            "total": float(sub.total),
            "percentage": float(sub.percentage),
            "answers": {},
            "anomalies": sub.anomalies_json or [],
        },
        sub.student_name,
        output_dir,
    )
    sub.annotated_image_path = saved_path
    sub.renamed_filename = renamed_filename

    await session.flush()
    await session.refresh(sub)
    return sub
