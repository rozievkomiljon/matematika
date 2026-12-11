"""Phase 0 + Phase 0.5 database tests.

Covers: teacher creation, exam creation (with dynamic ``sections_json``),
submission creation (float score/total), name/score rename updates
(with percentage and renamed_filename recalculation), and the Milliy Sertifikat
45-question preset layout.
"""

import asyncio
import os

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.db.session import Base
from app.db.repository import (
    create_exam,
    create_group,
    create_submission,
    create_teacher,
    delete_group,
    get_exam,
    get_group,
    get_submission,
    get_teacher,
    list_groups,
    rename_exam,
    rename_group,
    update_group_roster,
    update_submission_name_or_score,
)

TEST_DB_URL = "sqlite+aiosqlite:///./test_titul.db"

engine = create_async_engine(TEST_DB_URL, echo=False)
TestingSessionLocal = async_sessionmaker(
    engine, expire_on_commit=False, class_=AsyncSession
)


@pytest.fixture(scope="module", autouse=True)
def prepare_database():
    """Create a fresh test database for the module, drop it afterwards."""
    if os.path.exists("test_titul.db"):
        os.remove("test_titul.db")

    async def _create_all():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    asyncio.run(_create_all())

    yield

    async def _drop_all():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await engine.dispose()

    asyncio.run(_drop_all())
    if os.path.exists("test_titul.db"):
        os.remove("test_titul.db")


pytestmark = pytest.mark.asyncio


async def test_teacher_creation():
    async with TestingSessionLocal() as session:
        teacher = await create_teacher(
            session, telegram_id=987654321, full_name="Karimov Alisher"
        )
        await session.commit()

        assert teacher.id is not None
        assert teacher.telegram_id == 987654321
        assert teacher.full_name == "Karimov Alisher"
        assert teacher.created_at is not None

        fetched = await get_teacher(session, telegram_id=987654321)
        assert fetched is not None
        assert fetched.id == teacher.id
        assert fetched.full_name == "Karimov Alisher"

        by_id = await get_teacher(session, teacher_id=teacher.id)
        assert by_id is not None
        assert by_id.telegram_id == 987654321


async def test_exam_creation_with_sections():
    async with TestingSessionLocal() as session:
        teacher = await create_teacher(
            session, telegram_id=111222333, full_name="Valiev Bobur"
        )
        await session.commit()

        sections = [
            {"type": "mcq_4", "start": 1, "end": 32},
            {"type": "mcq_6", "start": 33, "end": 35},
            {"type": "open_ab", "start": 36, "end": 45},
        ]
        exam = await create_exam(
            session,
            teacher_id=teacher.id,
            title="Milliy Sertifikat",
            group_name="9-A",
            sections_json=sections,
        )
        await session.commit()

        assert exam.id is not None
        assert exam.sections_json == sections
        assert exam.computed_closed_count == 35  # 32 mcq_4 + 3 mcq_6
        assert exam.computed_open_count == 10  # 10 open_ab questions
        assert exam.template_map_json is None

        fetched = await get_exam(session, exam_id=exam.id)
        assert fetched is not None
        assert fetched.title == "Milliy Sertifikat"
        assert fetched.sections_json == sections


async def test_submission_creation_float_scores():
    async with TestingSessionLocal() as session:
        teacher = await create_teacher(
            session, telegram_id=444555666, full_name="Teacher One"
        )
        exam = await create_exam(
            session, teacher_id=teacher.id, title="11-sinf Geometriya", group_name="11-B"
        )
        await session.commit()

        submission = await create_submission(
            session,
            exam_id=exam.id,
            student_name="Karimov Alisher",
            raw_ocr_name="Karimov_Alisher (OCR)",
            score=40.5,
            total=45.0,
            answers_json={"closed": {"1": "A"}, "open": {"36a": "1/2"}},
            low_confidence_json={"36a": 0.62},
            anomalies_json={"blanks": ["37b"], "double_marks": ["5"]},
            raw_image_path="uploads/raw/1_40.jpg",
            annotated_image_path="uploads/annotated/1_40.jpg",
            renamed_filename=None,  # should be auto-generated
        )
        await session.commit()

        assert submission.id is not None
        assert submission.exam_id == exam.id
        assert submission.student_name == "Karimov Alisher"
        assert submission.score == 40.5
        assert submission.total == 45.0
        assert submission.percentage == 90.0  # 40.5 / 45.0 * 100
        assert submission.anomalies_json == {"blanks": ["37b"], "double_marks": ["5"]}
        # Auto-generated filename: {score}_{total} - {name}.jpg
        assert submission.renamed_filename == "40.5_45 - Karimov_Alisher.jpg"

        fetched = await get_submission(session, submission_id=submission.id)
        assert fetched is not None
        assert fetched.percentage == 90.0


async def test_update_submission_name_or_score():
    async with TestingSessionLocal() as session:
        teacher = await create_teacher(
            session, telegram_id=777888999, full_name="Teacher Two"
        )
        exam = await create_exam(
            session, teacher_id=teacher.id, title="10-sinf Algebr", group_name="10-C"
        )
        submission = await create_submission(
            session,
            exam_id=exam.id,
            student_name="Karimov Alisher",
            raw_ocr_name="Karimov Alisher",
            score=40.0,
            total=50.0,
        )
        await session.commit()

        # 1. Update only the student name -> percentage stays, filename changes.
        updated = await update_submission_name_or_score(
            session, submission_id=submission.id, student_name="Valiev Bobur"
        )
        await session.commit()
        assert updated is not None
        assert updated.student_name == "Valiev Bobur"
        assert updated.score == 40.0
        assert updated.total == 50.0
        assert updated.percentage == 80.0
        assert updated.renamed_filename == "40_50 - Valiev_Bobur.jpg"

        # 2. Update only the score -> percentage and filename change.
        updated = await update_submission_name_or_score(
            session, submission_id=submission.id, score=45.0
        )
        await session.commit()
        assert updated is not None
        assert updated.student_name == "Valiev Bobur"
        assert updated.score == 45.0
        assert updated.percentage == 90.0
        assert updated.renamed_filename == "45_50 - Valiev_Bobur.jpg"

        # 3. Update both at once.
        updated = await update_submission_name_or_score(
            session, submission_id=submission.id, student_name="Siddiqov Sardor", score=30.0
        )
        await session.commit()
        assert updated is not None
        assert updated.student_name == "Siddiqov Sardor"
        assert updated.score == 30.0
        assert updated.percentage == 60.0
        assert updated.renamed_filename == "30_50 - Siddiqov_Sardor.jpg"

        # 4. Non-existent submission returns None.
        missing = await update_submission_name_or_score(
            session, submission_id=999999, student_name="Nobody"
        )
        assert missing is None

        # Verify persisted state.
        fetched = await get_submission(session, submission_id=submission.id)
        assert fetched.student_name == "Siddiqov Sardor"
        assert fetched.score == 30.0
        assert fetched.percentage == 60.0
        assert fetched.renamed_filename == "30_50 - Siddiqov_Sardor.jpg"
        assert fetched.updated_at is not None


async def test_student_group_crud_and_sync():
    async with TestingSessionLocal() as session:
        teacher = await create_teacher(
            session, telegram_id=222333444, full_name="Group Teacher"
        )
        group = await create_group(
            session,
            teacher_id=teacher.id,
            name="9-A",
            roster=["Karimov Alisher", "Valiyev Bobur"],
        )
        await session.commit()

        groups = await list_groups(session, teacher_id=teacher.id)
        assert len(groups) == 1
        assert groups[0].name == "9-A"
        assert groups[0].roster_json == ["Karimov Alisher", "Valiyev Bobur"]

        exam = await create_exam(
            session,
            teacher_id=teacher.id,
            title="Algebra Choraklik",
            group_id=group.id,
            group_name=group.name,
            roster_json=group.roster_json,
        )
        await session.commit()

        # Rename group syncs linked exam's group_name
        renamed = await rename_group(session, group_id=group.id, new_name="10-A")
        await session.commit()
        assert renamed is not None
        assert renamed.name == "10-A"
        fetched_exam = await get_exam(session, exam_id=exam.id)
        assert fetched_exam is not None
        assert fetched_exam.group_name == "10-A"

        # Update group roster syncs linked exam's roster_json
        updated_group = await update_group_roster(
            session,
            group_id=group.id,
            roster=["Karimov Alisher", "Toshmatov Jasur"],
        )
        await session.commit()
        assert updated_group is not None
        assert updated_group.roster_json == ["Karimov Alisher", "Toshmatov Jasur"]
        fetched_exam = await get_exam(session, exam_id=exam.id)
        assert fetched_exam.roster_json == ["Karimov Alisher", "Toshmatov Jasur"]

        # Rename exam
        renamed_exam = await rename_exam(
            session, exam_id=exam.id, new_title="Algebra Yakuniy"
        )
        await session.commit()
        assert renamed_exam is not None
        assert renamed_exam.title == "Algebra Yakuniy"

        # Delete group preserves exam and unlinks group_id
        deleted = await delete_group(session, group_id=group.id)
        await session.commit()
        assert deleted is True
        assert await get_group(session, group_id=group.id) is None
        fetched_exam = await get_exam(session, exam_id=exam.id)
        assert fetched_exam is not None
        assert fetched_exam.group_id is None
