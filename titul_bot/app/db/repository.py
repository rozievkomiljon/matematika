"""Clean CRUD repository for Titul Varaq domain models.

Every function receives an open :class:`~sqlalchemy.ext.asyncio.AsyncSession`
and is responsible only for flushing (never committing), so the caller owns the
transaction boundary. This keeps the repository test-friendly and framework
agnostic.
"""

import copy
from datetime import datetime, timezone
import os
import re
from typing import Any

import cv2
import numpy as np
from sqlalchemy import func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    AllowedUser,
    Exam,
    Student,
    StudentGroup,
    Submission,
    Teacher,
    default_sections_json,
    normalize_group_category,
    normalize_variant,
    parse_variant_label,
)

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
    result = await session.execute(
        select(Teacher).order_by(Teacher.created_at.desc(), Teacher.id.desc())
    )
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
    category: str = "Boshqa",
    schedule_note: str | None = None,
) -> StudentGroup:
    cleaned_sched = (schedule_note or "").strip() or None
    group = StudentGroup(
        teacher_id=teacher_id,
        name=name.strip(),
        category=normalize_group_category(category),
        schedule_note=cleaned_sched,
        roster_json=list(roster) if roster is not None else [],
    )
    session.add(group)
    await session.flush()
    await session.refresh(group)
    return group


async def get_group(
    session: AsyncSession, *, group_id: int, teacher_id: int | None = None
) -> StudentGroup | None:
    stmt = select(StudentGroup).where(StudentGroup.id == group_id)
    if teacher_id is not None:
        stmt = stmt.where(StudentGroup.teacher_id == teacher_id)
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


async def list_groups(
    session: AsyncSession,
    *,
    teacher_id: int,
    category: str | None = None,
) -> list[StudentGroup]:
    stmt = select(StudentGroup).where(StudentGroup.teacher_id == teacher_id)
    if category and category.strip() and category.strip().lower() != "hammasi":
        norm_cat = normalize_group_category(category)
        if norm_cat == "Boshqa":
            stmt = stmt.where(
                or_(StudentGroup.category == "Boshqa", StudentGroup.category.is_(None))
            )
        else:
            stmt = stmt.where(StudentGroup.category == norm_cat)
    stmt = stmt.order_by(StudentGroup.created_at.desc(), StudentGroup.id.desc())
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def update_group_classification(
    session: AsyncSession,
    *,
    group_id: int,
    teacher_id: int | None = None,
    category: str | None = None,
    schedule_note: str | None = None,
    clear_schedule: bool = False,
) -> StudentGroup | None:
    """Update a group's ``category`` and/or optional ``schedule_note``."""
    group = await get_group(session, group_id=group_id, teacher_id=teacher_id)
    if group is None:
        return None
    if category is not None:
        group.category = normalize_group_category(category)
    if clear_schedule:
        group.schedule_note = None
    elif schedule_note is not None:
        group.schedule_note = schedule_note.strip() or None
    await session.flush()
    await session.refresh(group)
    return group


async def rename_group(
    session: AsyncSession,
    *,
    group_id: int,
    new_name: str,
    teacher_id: int | None = None,
) -> StudentGroup | None:
    """Rename a group and sync ``Exam.group_name`` on all linked exams."""
    group = await get_group(session, group_id=group_id, teacher_id=teacher_id)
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
    session: AsyncSession,
    *,
    group_id: int,
    roster: list[str],
    teacher_id: int | None = None,
) -> StudentGroup | None:
    """Update ``StudentGroup.roster_json`` and sync linked exams' ``roster_json``."""
    group = await get_group(session, group_id=group_id, teacher_id=teacher_id)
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


async def delete_group(
    session: AsyncSession, *, group_id: int, teacher_id: int | None = None
) -> bool:
    """Delete a group and unlink any associated exams (preserving exams/submissions)."""
    group = await get_group(session, group_id=group_id, teacher_id=teacher_id)
    if group is None:
        return False
    await session.execute(
        update(Exam).where(Exam.group_id == group_id).values(group_id=None)
    )
    await session.delete(group)
    await session.flush()
    return True


async def link_group_chat(
    session: AsyncSession,
    *,
    group_id: int,
    telegram_chat_id: int,
    teacher_id: int | None = None,
) -> StudentGroup | None:
    """Link a Telegram group/channel chat ID to a ``StudentGroup`` and its linked exams."""
    group = await get_group(session, group_id=group_id, teacher_id=teacher_id)
    if group is None:
        return None
    chat_id = int(telegram_chat_id)
    group.telegram_chat_id = chat_id
    await session.execute(
        update(Exam)
        .where(Exam.group_id == group_id)
        .values(telegram_chat_id=chat_id)
    )
    await session.flush()
    await session.refresh(group)
    return group


async def link_exam_chat(
    session: AsyncSession,
    *,
    exam_id: int,
    telegram_chat_id: int,
    teacher_id: int | None = None,
) -> Exam | None:
    """Link a Telegram group/channel chat ID to an ``Exam`` (and its group if unlinked)."""
    exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
    if exam is None:
        return None
    chat_id = int(telegram_chat_id)
    exam.telegram_chat_id = chat_id
    if exam.group_id is not None:
        group = await get_group(session, group_id=exam.group_id)
        if group is not None and group.telegram_chat_id is None:
            group.telegram_chat_id = chat_id
    await session.flush()
    await session.refresh(exam)
    return exam


async def resolve_exam_chat_id(
    session: AsyncSession, *, exam_id: int
) -> int | None:
    """Return the linked Telegram chat ID for ``exam_id`` (exam first, then group)."""
    exam = await get_exam(session, exam_id=exam_id)
    if exam is None:
        return None
    if exam.telegram_chat_id is not None:
        return int(exam.telegram_chat_id)
    if exam.group_id is not None:
        group = await get_group(session, group_id=exam.group_id)
        if group is not None and group.telegram_chat_id is not None:
            return int(group.telegram_chat_id)
    return None


# ---------------------------------------------------------------------------
# Student (Direct Telegram registration)
# ---------------------------------------------------------------------------


async def upsert_student_link(
    session: AsyncSession,
    *,
    group_id: int,
    full_name: str,
    telegram_user_id: int,
) -> Student:
    """Link a student's ``telegram_user_id`` to a ``StudentGroup`` roster entry."""
    from app.services.roster_matcher import _normalize_name

    cleaned_name = full_name.strip()
    uid = int(telegram_user_id)

    result = await session.execute(
        select(Student).where(Student.group_id == group_id)
    )
    existing_students = list(result.scalars().all())

    # 1. Check if this telegram_user_id is already linked in this group
    student = next(
        (s for s in existing_students if s.telegram_user_id == uid), None
    )
    # 2. Or check if a student record with the same normalized name exists
    if student is None:
        norm = _normalize_name(cleaned_name)
        student = next(
            (s for s in existing_students if _normalize_name(s.full_name) == norm),
            None,
        )

    if student is not None:
        student.full_name = cleaned_name
        student.telegram_user_id = uid
    else:
        student = Student(
            group_id=group_id,
            full_name=cleaned_name,
            telegram_user_id=uid,
        )
        session.add(student)

    # Keep group.roster_json in sync if this name wasn't listed yet
    group = await get_group(session, group_id=group_id)
    if group is not None:
        roster = list(group.roster_json or [])
        norm = _normalize_name(cleaned_name)
        if not any(_normalize_name(r) == norm for r in roster):
            roster.append(cleaned_name)
            group.roster_json = roster

    await session.flush()
    await session.refresh(student)
    return student


async def list_students_by_group(
    session: AsyncSession, *, group_id: int
) -> list[Student]:
    result = await session.execute(
        select(Student)
        .where(Student.group_id == group_id)
        .order_by(Student.full_name.asc())
    )
    return list(result.scalars().all())


async def get_linked_students_for_exam(
    session: AsyncSession, *, exam_id: int
) -> list[Student]:
    """Return linked ``Student`` records (with ``telegram_user_id``) for ``exam_id``."""
    exam = await get_exam(session, exam_id=exam_id)
    if exam is None:
        return []
    if exam.group_id is not None:
        result = await session.execute(
            select(Student)
            .where(
                Student.group_id == exam.group_id,
                Student.telegram_user_id.is_not(None),
            )
            .order_by(Student.full_name.asc())
        )
        return list(result.scalars().all())

    # Fallback when exam has no group_id: search all groups belonging to this teacher
    groups = await list_groups(session, teacher_id=exam.teacher_id)
    group_ids = [g.id for g in groups]
    if not group_ids:
        return []
    result = await session.execute(
        select(Student)
        .where(
            Student.group_id.in_(group_ids),
            Student.telegram_user_id.is_not(None),
        )
        .order_by(Student.full_name.asc())
    )
    return list(result.scalars().all())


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
    variants_json: dict[str, dict] | None = None,
    sections_json: list[dict] | None = None,
    template_map_json: dict | None = None,
    roster_json: list[str] | None = None,
    telegram_chat_id: int | None = None,
) -> Exam:
    norm_variants: dict[str, dict] | None = None
    if isinstance(variants_json, dict) and variants_json:
        norm_variants = {}
        for k, v in variants_json.items():
            vk = parse_variant_label(k)
            if vk and isinstance(v, dict) and v:
                norm_variants[vk] = dict(v)

    ak = dict(answer_key_json) if isinstance(answer_key_json, dict) else {}
    if norm_variants is not None:
        if "1" in norm_variants and not ak:
            ak = dict(norm_variants["1"])
        elif ak and "1" not in norm_variants:
            norm_variants["1"] = dict(ak)
    elif ak:
        norm_variants = {"1": dict(ak)}

    exam = Exam(
        teacher_id=teacher_id,
        title=title,
        group_id=group_id,
        group_name=group_name,
        closed_count=closed_count,
        open_count=open_count,
        answer_key_json=ak,
        variants_json=norm_variants,
        sections_json=sections_json if sections_json is not None else default_sections_json(),
        template_map_json=template_map_json,
        roster_json=roster_json,
        telegram_chat_id=telegram_chat_id,
    )
    session.add(exam)
    await session.flush()
    await session.refresh(exam)
    return exam


def get_exam_answer_key(
    exam: Exam | None, variant: Any = "1", *, fallback: bool = True
) -> dict:
    """Resolve the answer key dict for ``variant`` on ``exam`` (V1 fallback)."""
    if exam is None:
        return {}
    if hasattr(exam, "get_answer_key"):
        return exam.get_answer_key(variant, fallback=fallback)
    return getattr(exam, "answer_key_json", None) or {}


async def set_exam_variant_key(
    session: AsyncSession,
    *,
    exam_id: int,
    variant: Any,
    answer_key: dict,
    teacher_id: int | None = None,
) -> Exam | None:
    """Set or update the answer key for one variant (``"1"``..``"4"``).

    Updating Variant ``"1"`` also synchronizes ``Exam.answer_key_json`` for
    100% backward compatibility with legacy single-key callers.
    """
    exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
    if exam is None:
        return None
    norm_v = normalize_variant(variant)
    vmap = dict(exam.get_variants_map())
    vmap[norm_v] = dict(answer_key or {})
    exam.variants_json = {k: vmap[k] for k in sorted(vmap, key=int)}
    if norm_v == "1":
        exam.answer_key_json = dict(answer_key or {})
    await session.flush()
    await session.refresh(exam)
    return exam


async def rename_exam(
    session: AsyncSession,
    *,
    exam_id: int,
    new_title: str,
    teacher_id: int | None = None,
) -> Exam | None:
    """Rename an exam's title."""
    exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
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


async def get_exam(
    session: AsyncSession, *, exam_id: int, teacher_id: int | None = None
) -> Exam | None:
    stmt = select(Exam).where(Exam.id == exam_id)
    if teacher_id is not None:
        stmt = stmt.where(Exam.teacher_id == teacher_id)
    result = await session.execute(stmt)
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
    variant: str = "1",
    score: float = 0.0,
    total: float = 0.0,
    answers_json: dict | None = None,
    low_confidence_json: dict | None = None,
    anomalies_json: dict | None = None,
    raw_image_path: str = "",
    annotated_image_path: str = "",
    renamed_filename: str | None = None,
    telegram_file_id: str | None = None,
) -> Submission:
    percentage = round((score / total) * 100, 2) if total > 0 else 0.0
    if renamed_filename is None:
        renamed_filename = _build_renamed_filename(score, total, student_name)
    submission = Submission(
        exam_id=exam_id,
        student_name=student_name,
        raw_ocr_name=raw_ocr_name,
        variant=normalize_variant(variant),
        score=score,
        total=total,
        percentage=percentage,
        answers_json=answers_json if answers_json is not None else {},
        low_confidence_json=low_confidence_json if low_confidence_json is not None else {},
        anomalies_json=anomalies_json if anomalies_json is not None else {},
        raw_image_path=raw_image_path,
        annotated_image_path=annotated_image_path,
        renamed_filename=renamed_filename,
        telegram_file_id=telegram_file_id,
    )
    session.add(submission)
    await session.flush()
    await session.refresh(submission)
    return submission


async def set_submission_telegram_file_id(
    session: AsyncSession,
    *,
    submission_id: int,
    telegram_file_id: str | None,
) -> Submission | None:
    """Persist Telegram cloud ``file_id`` for a submission's annotated sheet."""
    submission = await get_submission(session, submission_id=submission_id)
    if submission is None:
        return None
    submission.telegram_file_id = (telegram_file_id or "").strip() or None
    await session.flush()
    await session.refresh(submission)
    return submission


async def get_submission(session: AsyncSession, *, submission_id: int) -> Submission | None:
    result = await session.execute(
        select(Submission).where(Submission.id == submission_id)
    )
    return result.scalar_one_or_none()


async def get_submission_for_teacher(
    session: AsyncSession, *, submission_id: int, teacher_id: int
) -> Submission | None:
    """Return a submission only if its parent exam belongs to ``teacher_id``."""
    result = await session.execute(
        select(Submission)
        .join(Exam, Submission.exam_id == Exam.id)
        .where(Submission.id == submission_id, Exam.teacher_id == teacher_id)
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
        .order_by(Submission.created_at.desc(), Submission.id.desc())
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

    A submission is flagged when the student name is still ``Noma'lum``, when
    OMR/OCR produced anomalies (blank / uncertain / double-marked /
    low-confidence questions), or when the variant was not auto-detected on a
    multi-variant exam. Submissions explicitly approved via
    :func:`approve_submission` are excluded. Oldest scans are reviewed first.
    """
    submissions = await get_submissions_by_exam(session, exam_id=exam_id)
    flagged: list[Submission] = []
    for sub in reversed(submissions):
        ans_json = sub.answers_json if isinstance(sub.answers_json, dict) else {}
        if ans_json.get("reviewed") is True:
            continue
        if (
            _is_unknown_student_name(sub.student_name)
            or bool(sub.anomalies_json)
            or bool(ans_json.get("variant_undetected"))
            or bool(ans_json.get("variant_warning"))
        ):
            flagged.append(sub)
    return flagged


async def compute_student_progress_deltas(
    session: AsyncSession, *, exam_id: int
) -> dict[str, float]:
    """Compare each student's percentage against the immediately preceding graded exam
    in the same ``StudentGroup``.

    Returns ``{normalized_student_name: round(curr_pct - prev_pct, 1)}``.
    Returns ``{}`` if the exam has no group or no earlier graded exam exists.
    """
    from app.services.roster_matcher import _normalize_name

    exam = await get_exam(session, exam_id=exam_id)
    if exam is None or exam.group_id is None:
        return {}

    group_exams = await get_exams_by_group(session, group_id=exam.group_id)
    earlier_exams = [
        other
        for other in group_exams
        if other.id != exam.id
        and (
            (other.created_at is not None and exam.created_at is not None and other.created_at < exam.created_at)
            or (other.created_at == exam.created_at and other.id < exam.id)
            or ((other.created_at is None or exam.created_at is None) and other.id < exam.id)
        )
    ]

    prev_subs: list[Submission] = []
    for candidate in earlier_exams:
        subs = await get_submissions_by_exam(session, exam_id=candidate.id)
        if subs:
            prev_subs = subs
            break

    if not prev_subs:
        return {}

    prev_pct_by_name: dict[str, float] = {}
    for sub in prev_subs:
        norm = _normalize_name(sub.student_name or "")
        if norm and norm not in prev_pct_by_name:
            prev_pct_by_name[norm] = float(sub.percentage or 0.0)

    curr_subs = await get_submissions_by_exam(session, exam_id=exam_id)
    deltas: dict[str, float] = {}
    for sub in curr_subs:
        norm = _normalize_name(sub.student_name or "")
        if norm and norm in prev_pct_by_name and norm not in deltas:
            deltas[norm] = round(float(sub.percentage or 0.0) - prev_pct_by_name[norm], 1)
    return deltas


async def approve_submission(
    session: AsyncSession, *, submission_id: int
) -> Submission | None:
    """Mark a flagged submission as verified/approved so it leaves the review queue."""
    sub = await get_submission(session, submission_id=submission_id)
    if sub is None:
        return None
    ans_json = dict(sub.answers_json or {}) if isinstance(sub.answers_json, dict) else {}
    ans_json.pop("variant_undetected", None)
    ans_json.pop("variant_warning", None)
    ans_json["reviewed"] = True
    sub.answers_json = ans_json
    sub.anomalies_json = []
    await session.flush()
    await session.refresh(sub)
    return sub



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
    sub_variant = normalize_variant(getattr(sub, "variant", "1"))
    answer_key = get_exam_answer_key(exam, sub_variant)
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

    is_external = bool(ans_json.get("is_external"))
    updated_answers_json: dict[str, Any] = {
        "closed": closed_saved,
        "open": open_saved,
        "wrong": wrong,
        "overridden": overridden,
    }
    if is_external:
        updated_answers_json["is_external"] = True
    if ans_json.get("variant_undetected"):
        updated_answers_json["variant_undetected"] = True

    sub.answers_json = updated_answers_json
    sub.anomalies_json = anomalies
    sub.score = score
    sub.total = total
    sub.percentage = round((score / total) * 100, 2) if total > 0 else 0.0
    sub.renamed_filename = _build_renamed_filename(score, total, sub.student_name)

    os.makedirs(output_dir, exist_ok=True)
    base_img = _load_annotation_canvas(sub)
    saved_path, renamed_filename = annotate_and_save(
        base_img,
        {} if is_external else (template_map or {}),
        {
            "score": score,
            "total": total,
            "percentage": sub.percentage,
            "answers": answers_view,
            "anomalies": anomalies or [],
            "answer_key": answer_key,
            "variant": sub_variant,
        },
        sub.student_name,
        output_dir,
        is_external=is_external,
    )
    sub.annotated_image_path = saved_path
    sub.renamed_filename = renamed_filename

    await session.flush()
    await session.refresh(sub)
    return sub



def _load_annotation_canvas(sub: Submission) -> np.ndarray:
    """Load clean raw warped image (preferred) or existing annotated image, else blank A4."""
    from app.services.omr_engine import read_image

    for candidate in (sub.raw_image_path, sub.annotated_image_path):
        if candidate and os.path.exists(candidate):
            img = read_image(candidate)
            if img is not None:
                return img
    return np.full((1754, 1240, 3), 255, dtype=np.uint8)


def _regrade_submission_object(
    sub: Submission,
    *,
    answer_key: dict,
    template_map: dict,
    output_dir: str,
    clear_variant_undetected: bool = False,
) -> None:
    """Re-grade one ``Submission`` in-place against ``answer_key`` and re-render JPG."""
    from app.services.math_grader import grade_submission
    from app.services.omr_engine import annotate_and_save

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
        answer_key,
    )

    is_external = bool(isinstance(ans_json, dict) and ans_json.get("is_external"))
    sub_variant = normalize_variant(getattr(sub, "variant", "1"))
    sub.score = float(grading_result["score"])
    sub.total = float(grading_result["total"])
    sub.percentage = float(grading_result["percentage"])
    new_answers_json: dict[str, Any] = {
        "closed": dict(closed_saved),
        "open": dict(open_saved),
        "wrong": grading_result.get("wrong_questions", []),
    }
    if is_external:
        new_answers_json["is_external"] = True
    if not clear_variant_undetected and isinstance(ans_json, dict):
        if ans_json.get("variant_undetected"):
            new_answers_json["variant_undetected"] = True
        if ans_json.get("variant_warning"):
            new_answers_json["variant_warning"] = ans_json["variant_warning"]
        if ans_json.get("variant_source"):
            new_answers_json["variant_source"] = ans_json["variant_source"]
    sub.answers_json = new_answers_json
    sub.anomalies_json = grading_result.get("anomalies", [])

    os.makedirs(output_dir, exist_ok=True)
    base_img = _load_annotation_canvas(sub)
    saved_path, renamed_filename = annotate_and_save(
        base_img,
        {} if is_external else template_map,
        {**grading_result, "answer_key": answer_key, "variant": sub_variant},
        sub.student_name,
        output_dir,
        is_external=is_external,
    )
    sub.annotated_image_path = saved_path
    sub.renamed_filename = renamed_filename


async def regrade_exam_submissions(
    session: AsyncSession,
    *,
    exam_id: int,
    teacher_id: int | None = None,
    new_answer_key: dict | None = None,
    variant: str | None = None,
    output_dir: str = "uploads/annotated",
) -> list[Submission]:
    """Update answer key (optional) and re-grade existing submissions by variant.

    Recalculates ``score``, ``total``, ``percentage``, ``renamed_filename``,
    and re-renders annotated JPGs for every submission belonging to ``exam_id``
    using each submission's matched ``variant`` answer key.
    """
    exam = await get_exam(session, exam_id=exam_id, teacher_id=teacher_id)
    if exam is None:
        return []

    if new_answer_key is not None:
        target_v = normalize_variant(variant) if variant is not None else "1"
        await set_exam_variant_key(
            session, exam_id=exam_id, variant=target_v, answer_key=new_answer_key
        )
        await session.refresh(exam)

    submissions = await get_submissions_by_exam(session, exam_id=exam_id)
    template_map = exam.template_map_json or {}
    os.makedirs(output_dir, exist_ok=True)

    for sub in submissions:
        sub_variant = normalize_variant(getattr(sub, "variant", "1"))
        variant_key = get_exam_answer_key(exam, sub_variant)
        _regrade_submission_object(
            sub,
            answer_key=variant_key,
            template_map=template_map,
            output_dir=output_dir,
        )
        await session.flush()
        await session.refresh(sub)

    await session.flush()
    return submissions


async def switch_submission_variant(
    session: AsyncSession,
    *,
    submission_id: int,
    target_variant: str | None = None,
    output_dir: str = "uploads/annotated",
) -> Submission | None:
    """Switch a submission to another variant, regrade immediately, and re-render JPG.

    When ``target_variant`` is omitted, toggles ``"1" <-> "2"`` (or cycles through
    all configured variants on the exam in ascending order).
    """
    sub = await get_submission(session, submission_id=submission_id)
    if sub is None:
        return None
    exam = await get_exam(session, exam_id=sub.exam_id)
    if exam is None:
        return None

    available = exam.available_variants
    current = normalize_variant(getattr(sub, "variant", "1"))
    if target_variant is not None:
        next_variant = normalize_variant(target_variant)
    else:
        if len(available) <= 1:
            next_variant = "2" if current == "1" else "1"
        elif current in available:
            idx = available.index(current)
            next_variant = available[(idx + 1) % len(available)]
        else:
            next_variant = available[0]

    sub.variant = next_variant
    variant_key = get_exam_answer_key(exam, next_variant)
    _regrade_submission_object(
        sub,
        answer_key=variant_key,
        template_map=exam.template_map_json or {},
        output_dir=output_dir,
        clear_variant_undetected=True,
    )
    await session.flush()
    await session.refresh(sub)
    return sub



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
    sub_variant = normalize_variant(getattr(sub, "variant", "1"))
    template_map = exam.template_map_json if exam else {}
    answer_key = get_exam_answer_key(exam, sub_variant)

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

    is_external = bool(ans_json.get("is_external"))
    updated_override_json: dict[str, Any] = {
        "closed": closed_saved,
        "open": open_saved,
        "wrong": wrong_list,
        "overridden": overridden,
    }
    if is_external:
        updated_override_json["is_external"] = True
    sub.answers_json = updated_override_json
    sub.percentage = (
        round((sub.score / sub.total) * 100, 2) if sub.total > 0 else 0.0
    )

    os.makedirs(output_dir, exist_ok=True)
    base_img = _load_annotation_canvas(sub)
    saved_path, renamed_filename = annotate_and_save(
        base_img,
        {} if is_external else (template_map or {}),
        {
            "score": float(sub.score),
            "total": float(sub.total),
            "percentage": float(sub.percentage),
            "answers": {},
            "anomalies": sub.anomalies_json or [],
            "variant": sub_variant,
        },
        sub.student_name,
        output_dir,
        is_external=is_external,
    )
    sub.annotated_image_path = saved_path
    sub.renamed_filename = renamed_filename

    await session.flush()
    await session.refresh(sub)
    return sub


# ---------------------------------------------------------------------------
# Duplicate Student Guard & 1-Tap Exam Cloning
# ---------------------------------------------------------------------------


def _is_unknown_student_name(name: str | None) -> bool:
    low = str(name or "").strip().lower()
    if not low:
        return True
    return "noma" in low and "lum" in low


async def find_duplicate_submission(
    session: AsyncSession,
    *,
    exam_id: int,
    student_name: str,
    exclude_submission_id: int | None = None,
) -> Submission | None:
    """Return an existing submission for the same normalized student name in ``exam_id``.

    Excludes ``"Noma'lum"`` / blank names and ``exclude_submission_id``.
    """
    from app.services.roster_matcher import _normalize_name

    if _is_unknown_student_name(student_name):
        return None
    target_norm = _normalize_name(student_name)
    if not target_norm:
        return None

    subs = await get_submissions_by_exam(session, exam_id=exam_id)
    for sub in subs:
        if exclude_submission_id is not None and int(sub.id) == int(exclude_submission_id):
            continue
        if _is_unknown_student_name(sub.student_name):
            continue
        if _normalize_name(sub.student_name) == target_norm:
            return sub
    return None


async def clone_exam(
    session: AsyncSession,
    *,
    source_exam_id: int,
    teacher_id: int | None = None,
    new_title: str | None = None,
) -> Exam | None:
    """Clone an exam's layout, grading structure, and linked group into a fresh exam.

    The cloned exam starts with an empty answer key so the teacher can enter
    the new exam's answer key immediately.
    """
    source = await get_exam(session, exam_id=source_exam_id, teacher_id=teacher_id)
    if source is None:
        return None

    cloned_title = (new_title or f"{source.title} (nusxa)").strip()
    cloned = Exam(
        teacher_id=source.teacher_id,
        title=cloned_title,
        group_id=source.group_id,
        group_name=source.group_name,
        closed_count=int(source.closed_count or 0),
        open_count=int(source.open_count or 0),
        answer_key_json={},
        variants_json=None,
        sections_json=copy.deepcopy(list(source.sections_json or [])),
        template_map_json=None,
        roster_json=list(source.roster_json) if source.roster_json else None,
        telegram_chat_id=source.telegram_chat_id,
    )
    session.add(cloned)
    await session.flush()
    await session.refresh(cloned)
    return cloned


# ---------------------------------------------------------------------------
# Owner-Controlled Whitelist (AllowedUser) & Admin Usage Stats
# ---------------------------------------------------------------------------


def _utc_now_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _norm_username(username: str | None) -> str | None:
    cleaned = str(username or "").strip().lstrip("@").lower()
    return cleaned or None


def _is_not_expired(expires_at: datetime | None) -> bool:
    if expires_at is None:
        return True
    exp_naive = (
        expires_at.astimezone(timezone.utc).replace(tzinfo=None)
        if expires_at.tzinfo is not None
        else expires_at
    )
    return exp_naive > _utc_now_naive()


async def is_user_allowed(
    session: AsyncSession,
    *,
    telegram_user_id: int,
    username: str | None = None,
) -> bool:
    """Return ``True`` if an active, non-expired ``AllowedUser`` matches this user."""
    uid = int(telegram_user_id)
    result = await session.execute(
        select(AllowedUser).where(AllowedUser.telegram_user_id == uid)
    )
    row = result.scalar_one_or_none()
    if row is not None:
        return bool(row.is_active) and _is_not_expired(row.expires_at)

    norm_un = _norm_username(username)
    if norm_un:
        res_un = await session.execute(
            select(AllowedUser).where(AllowedUser.username == norm_un)
        )
        row_un = res_un.scalar_one_or_none()
        if row_un is not None and bool(row_un.is_active) and _is_not_expired(row_un.expires_at):
            if row_un.telegram_user_id is None:
                row_un.telegram_user_id = uid
                await session.flush()
            return True
    return False


async def grant_allowed_user(
    session: AsyncSession,
    *,
    telegram_user_id: int | None = None,
    username: str | None = None,
    full_name: str | None = None,
    role: str = "teacher",
    expires_at: datetime | None = None,
) -> AllowedUser:
    """Create or reactivate an ``AllowedUser`` entry (by numeric ID or ``@username``)."""
    uid = int(telegram_user_id) if telegram_user_id is not None else None
    norm_un = _norm_username(username)
    clean_role = "admin" if str(role or "").strip().lower() == "admin" else "teacher"

    row: AllowedUser | None = None
    if uid is not None:
        res = await session.execute(
            select(AllowedUser).where(AllowedUser.telegram_user_id == uid)
        )
        row = res.scalar_one_or_none()
    if row is None and norm_un:
        res = await session.execute(
            select(AllowedUser).where(AllowedUser.username == norm_un)
        )
        row = res.scalar_one_or_none()

    if row is not None:
        if uid is not None:
            row.telegram_user_id = uid
        if norm_un:
            row.username = norm_un
        if full_name:
            row.full_name = full_name.strip()
        row.role = clean_role
        row.is_active = True
        row.expires_at = expires_at
    else:
        row = AllowedUser(
            telegram_user_id=uid,
            username=norm_un,
            full_name=(full_name or "").strip() or None,
            role=clean_role,
            is_active=True,
            expires_at=expires_at,
        )
        session.add(row)

    await session.flush()
    await session.refresh(row)
    return row


async def revoke_allowed_user(
    session: AsyncSession,
    *,
    allowed_user_id: int | None = None,
    telegram_user_id: int | None = None,
) -> AllowedUser | None:
    """Deactivate (revoke) an ``AllowedUser`` entry by row PK or ``telegram_user_id``."""
    row: AllowedUser | None = None
    if allowed_user_id is not None:
        res = await session.execute(
            select(AllowedUser).where(AllowedUser.id == int(allowed_user_id))
        )
        row = res.scalar_one_or_none()
    elif telegram_user_id is not None:
        res = await session.execute(
            select(AllowedUser).where(
                AllowedUser.telegram_user_id == int(telegram_user_id)
            )
        )
        row = res.scalar_one_or_none()
    if row is None:
        return None
    row.is_active = False
    await session.flush()
    await session.refresh(row)
    return row


async def list_allowed_users(
    session: AsyncSession, *, active_only: bool = True
) -> list[AllowedUser]:
    """Return whitelisted users ordered newest-first."""
    stmt = select(AllowedUser)
    if active_only:
        stmt = stmt.where(AllowedUser.is_active.is_(True))
    stmt = stmt.order_by(AllowedUser.created_at.desc(), AllowedUser.id.desc())
    res = await session.execute(stmt)
    return list(res.scalars().all())


async def get_bot_usage_stats(session: AsyncSession) -> dict[str, int]:
    """Return high-level counts for the ``/admin`` dashboard."""
    teachers = int((await session.execute(select(func.count(Teacher.id)))).scalar() or 0)
    groups = int((await session.execute(select(func.count(StudentGroup.id)))).scalar() or 0)
    exams = int((await session.execute(select(func.count(Exam.id)))).scalar() or 0)
    submissions = int(
        (await session.execute(select(func.count(Submission.id)))).scalar() or 0
    )
    allowed = int(
        (
            await session.execute(
                select(func.count(AllowedUser.id)).where(AllowedUser.is_active.is_(True))
            )
        ).scalar()
        or 0
    )
    return {
        "teachers": teachers,
        "groups": groups,
        "exams": exams,
        "submissions": submissions,
        "allowed_users": allowed,
    }
