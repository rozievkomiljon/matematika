"""Phase 4 tests for bot services.

Covers:
  * Dynamic section builder (presets + custom)
  * Answer-key text parser (closed `1A 2B...` + open `36a: 1/2, 36b: 2√2`)
  * Submission rename / score-edit file regeneration (repository + filename)
  * Excel (.xlsx) and ZIP export generation
"""

import os
import zipfile

import openpyxl
import pytest

from app.db.session import Base, async_session_factory, engine
from app.db.repository import (
    create_teacher,
    create_group,
    create_exam,
    create_submission,
    get_exam,
    get_submission,
    update_submission_name_or_score,
    get_submissions_by_exam,
    regrade_exam_submissions,
    override_submission_question,
)
from app.services.export_service import (
    format_exam_results,
    format_group_statistics,
    export_exam_excel,
    export_exam_zip,
)
from app.services.roster_matcher import top_roster_matches
from app.bot.keyboards import (
    MAIN_MENU_KEYBOARD,
    exam_dashboard_keyboard,
    rename_suggestions_keyboard,
    score_override_keyboard,
)


# ---------------------------------------------------------------------------
# Helpers for tests
# ---------------------------------------------------------------------------

def preset_sections(preset: str) -> list[dict]:
    """Replicate the section-builder logic from app/bot/handlers/exam.py."""
    if preset == "milliy_sertifikat":
        return [
            {"type": "mcq_4", "start": 1, "end": 32},
            {"type": "mcq_6", "start": 33, "end": 35},
            {"type": "open_ab", "start": 36, "end": 45},
        ]
    if preset == "dtm_30":
        return [{"type": "mcq_4", "start": 1, "end": 30}]
    return []


def build_custom_sections(closed: int, af: int, open_count: int) -> list[dict]:
    """Replicate custom section building logic."""
    sections = []
    cursor = 1
    if closed > 0:
        sections.append({"type": "mcq_4", "start": cursor, "end": cursor + closed - 1})
        cursor += closed
    if af > 0:
        sections.append({"type": "mcq_6", "start": cursor, "end": cursor + af - 1})
        cursor += af
    if open_count > 0:
        sections.append(
            {"type": "open_single", "start": cursor, "end": cursor + open_count - 1}
        )
    return sections


def parse_answer_key_text(text: str) -> dict:
    """Replicate the answer-key parser from app/bot/handlers/exam.py."""
    import re

    closed: dict[str, str] = {}
    open_: dict[str, str] = {}

    normalized = re.sub(r"[,;\n]+", " ", text)
    tokens = normalized.split()

    i = 0
    while i < len(tokens):
        tok = tokens[i].strip()
        if not tok:
            i += 1
            continue
        if ":" in tok:
            q_part, _, val_part = tok.partition(":")
            q_part = q_part.strip()
            val_part = val_part.strip()
            if val_part:
                _store(q_part, val_part, closed, open_)
                i += 1
                continue
            if i + 1 < len(tokens):
                val_part = tokens[i + 1].strip()
                _store(q_part, val_part, closed, open_)
                i += 2
                continue
            i += 1
            continue
        m = re.match(r"^(\d+)([A-Fa-f])$", tok)
        if m:
            closed[m.group(1)] = m.group(2).upper()
            i += 1
            continue
        m2 = re.match(r"^(\d+)$", tok)
        if m2 and i + 1 < len(tokens):
            nxt = tokens[i + 1].strip()
            m3 = re.match(r"^([A-Fa-f])$", nxt)
            if m3:
                closed[m2.group(1)] = m3.group(1).upper()
                i += 2
                continue
        i += 1

    return {"closed": closed, "open": open_}


def _store(q, val, closed, open_):
    import re

    m = re.match(r"^(\d+)([ab])$", q, re.IGNORECASE)
    if m:
        open_[f"{m.group(1)}{m.group(2).lower()}"] = val
    else:
        closed[q] = val.upper()


# ---------------------------------------------------------------------------
# DB fixture (sync wrapper around async session, same pattern as test_db.py)
# ---------------------------------------------------------------------------

import asyncio as _asyncio


def _run_async(coro):
    """Run an async coroutine synchronously and dispose pooled connections."""
    async def _wrapper():
        try:
            return await coro
        finally:
            await engine.dispose()

    return _asyncio.run(_wrapper())


@pytest.fixture(scope="module", autouse=True)
def prepare_database():
    import asyncio

    async def _create_all():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        await engine.dispose()

    asyncio.run(_create_all())

    yield

    async def _drop_all():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await engine.dispose()

    asyncio.run(_drop_all())


# ---------------------------------------------------------------------------
# Section builder tests
# ---------------------------------------------------------------------------

def test_preset_milliy_sertifikat():
    sections = preset_sections("milliy_sertifikat")
    assert len(sections) == 3
    assert sections[0] == {"type": "mcq_4", "start": 1, "end": 32}
    assert sections[1] == {"type": "mcq_6", "start": 33, "end": 35}
    assert sections[2] == {"type": "open_ab", "start": 36, "end": 45}

    # Counts
    closed = sum(
        s["end"] - s["start"] + 1
        for s in sections
        if s["type"] in ("mcq_4", "mcq_6")
    )
    open_count = sum(
        s["end"] - s["start"] + 1
        for s in sections
        if s["type"] in ("open_single", "open_ab")
    )
    assert closed == 35
    assert open_count == 10


def test_preset_dtm_30():
    sections = preset_sections("dtm_30")
    assert len(sections) == 1
    assert sections[0] == {"type": "mcq_4", "start": 1, "end": 30}


def test_custom_sections():
    sections = build_custom_sections(closed=20, af=5, open_count=5)
    assert sections[0] == {"type": "mcq_4", "start": 1, "end": 20}
    assert sections[1] == {"type": "mcq_6", "start": 21, "end": 25}
    assert sections[2] == {"type": "open_single", "start": 26, "end": 30}


def test_custom_sections_only_closed():
    sections = build_custom_sections(closed=15, af=0, open_count=0)
    assert len(sections) == 1
    assert sections[0] == {"type": "mcq_4", "start": 1, "end": 15}


# ---------------------------------------------------------------------------
# Answer-key parser tests
# ---------------------------------------------------------------------------

def test_parser_closed_answers():
    result = parse_answer_key_text("1A 2B 3C 4D")
    assert result["closed"] == {"1": "A", "2": "B", "3": "C", "4": "D"}
    assert result["open"] == {}


def test_parser_closed_with_commas():
    result = parse_answer_key_text("1A, 2B, 3C")
    assert result["closed"] == {"1": "A", "2": "B", "3": "C"}


def test_parser_open_answers_ab():
    result = parse_answer_key_text("36a: 1/2, 36b: 2√2")
    assert result["open"] == {"36a": "1/2", "36b": "2√2"}
    assert result["closed"] == {}


def test_parser_mixed_closed_and_open():
    result = parse_answer_key_text("1A 2B 36a: 1/2 36b: x=5")
    assert result["closed"] == {"1": "A", "2": "B"}
    assert result["open"] == {"36a": "1/2", "36b": "x=5"}


def test_parser_space_separated_value():
    result = parse_answer_key_text("1 A 2 B")
    assert result["closed"] == {"1": "A", "2": "B"}


def test_parser_empty():
    result = parse_answer_key_text("")
    assert result["closed"] == {}
    assert result["open"] == {}


# ---------------------------------------------------------------------------
# Submission rename / score-edit tests
# ---------------------------------------------------------------------------

async def _create_teacher_exam_submission(session):
    teacher = await create_teacher(
        session, telegram_id=123456789, full_name="Ustoz Ali"
    )
    exam = await create_exam(
        session,
        teacher_id=teacher.id,
        title="Test Imtihon",
        group_name="9-A",
        closed_count=10,
        open_count=5,
    )
    await session.commit()

    submission = await create_submission(
        session,
        exam_id=exam.id,
        student_name="Karimov Alisher",
        raw_ocr_name="Karimov Alisher",
        score=40.0,
        total=45.0,
    )
    await session.commit()
    return teacher, exam, submission


def test_submission_rename_and_score():
    _run_async(_test_submission_rename_and_score())


async def _test_submission_rename_and_score():
    async with async_session_factory() as session:
        teacher, exam, submission = await _create_teacher_exam_submission(session)

        # Rename only
        updated = await update_submission_name_or_score(
            session, submission_id=submission.id, student_name="Vali Olimov"
        )
        await session.commit()
        assert updated.student_name == "Vali Olimov"
        assert updated.score == 40.0
        assert updated.renamed_filename == "40_45 - Vali_Olimov.jpg"

        # Score only
        updated = await update_submission_name_or_score(
            session, submission_id=submission.id, score=42.0
        )
        await session.commit()
        assert updated.score == 42.0
        assert updated.student_name == "Vali Olimov"
        assert updated.percentage == 93.33  # 42/45*100 = 93.33
        assert updated.renamed_filename == "42_45 - Vali_Olimov.jpg"

        # Both
        updated = await update_submission_name_or_score(
            session, submission_id=submission.id, student_name="Siddiqov Sardor", score=30.0
        )
        await session.commit()
        assert updated.student_name == "Siddiqov Sardor"
        assert updated.score == 30.0
        assert updated.renamed_filename == "30_45 - Siddiqov_Sardor.jpg"

        # Verify persisted
        fetched = await get_submission(session, submission_id=submission.id)
        assert fetched.student_name == "Siddiqov Sardor"
        assert fetched.score == 30.0
        assert fetched.renamed_filename == "30_45 - Siddiqov_Sardor.jpg"


# ---------------------------------------------------------------------------
# Export tests
# ---------------------------------------------------------------------------

def test_format_exam_results():
    _run_async(_test_format_exam_results())


async def _test_format_exam_results():
    async with async_session_factory() as session:
        teacher = await create_teacher(
            session, telegram_id=999, full_name="Export Ustoz"
        )
        exam = await create_exam(
            session,
            teacher_id=teacher.id,
            title="Export Test",
            group_name="9-B",
            closed_count=5,
            open_count=5,
        )
        await create_submission(
            session,
            exam_id=exam.id,
            student_name="Alisher Karimov",
            raw_ocr_name="Alisher Karimov",
            score=8.0,
            total=10.0,
            answers_json={"wrong": ["2", "4"]},
            anomalies_json={"5": "low_confidence"},
        )
        await create_submission(
            session,
            exam_id=exam.id,
            student_name="Bobur Valiev",
            raw_ocr_name="Bobur Valiev",
            score=10.0,
            total=10.0,
        )
        await session.commit()

        submissions = await get_submissions_by_exam(session, exam_id=exam.id)
        text = format_exam_results(exam, submissions)

        assert "Export Test" in text
        assert "9-B" in text
        assert "Bobur Valiev" in text
        assert "Alisher Karimov" in text
        # Bobur first (score 10 > 8)
        bobur_pos = text.index("Bobur Valiev")
        alisher_pos = text.index("Alisher Karimov")
        assert bobur_pos < alisher_pos
        assert "100.0%" in text  # Bobur 10/10
        assert "80.0%" in text  # Alisher 8/10


def test_export_excel(tmp_path):
    _run_async(_test_export_excel(tmp_path))


async def _test_export_excel(tmp_path):
    async with async_session_factory() as session:
        teacher = await create_teacher(
            session, telegram_id=888, full_name="Excel Ustoz"
        )
        exam = await create_exam(
            session,
            teacher_id=teacher.id,
            title="Excel Exam",
            group_name="10-C",
            closed_count=3,
            open_count=2,
        )
        await create_submission(
            session,
            exam_id=exam.id,
            student_name="Test Oquvchi",
            raw_ocr_name="Test Oquvchi",
            score=3.0,
            total=5.0,
            answers_json={"wrong": ["1"]},
            anomalies_json={},
        )
        await session.commit()
        submissions = await get_submissions_by_exam(session, exam_id=exam.id)

    out = tmp_path / "results.xlsx"
    export_exam_excel(exam, submissions, str(out))

    assert out.exists()
    wb = openpyxl.load_workbook(str(out))
    ws = wb.active
    # Check headers (clean 100% mode for custom 5-question exam)
    headers = [ws.cell(row=1, column=c).value for c in range(1, 8)]
    assert headers == [
        "O'rin",
        "Ism-familiya",
        "Variant",
        "To'g'ri",
        "Jami",
        "Foiz (100%)",
        "Xato savollar",
    ]
    # Check data row
    assert ws.cell(row=2, column=2).value == "Test Oquvchi"
    assert ws.cell(row=2, column=6).value == 60.0  # 3/5*100


def test_export_zip(tmp_path):
    _run_async(_test_export_zip(tmp_path))


async def _test_export_zip(tmp_path):
    # Create a dummy annotated image
    from PIL import Image

    img_path = tmp_path / "dummy_annotated.jpg"
    Image.new("RGB", (100, 100), color="white").save(str(img_path))

    async with async_session_factory() as session:
        teacher = await create_teacher(
            session, telegram_id=777, full_name="Zip Ustoz"
        )
        exam = await create_exam(
            session,
            teacher_id=teacher.id,
            title="Zip Exam",
            group_name="11-A",
        )
        await create_submission(
            session,
            exam_id=exam.id,
            student_name="Zip Oquvchi",
            raw_ocr_name="Zip Oquvchi",
            score=1.0,
            total=1.0,
            annotated_image_path=str(img_path),
            renamed_filename="1_1 - Zip_Oquvchi.jpg",
        )
        await session.commit()
        submissions = await get_submissions_by_exam(session, exam_id=exam.id)

    out = tmp_path / "images.zip"
    export_exam_zip(exam, submissions, str(out))

    assert out.exists()
    with zipfile.ZipFile(str(out)) as zf:
        names = zf.namelist()
        assert "1_1 - Zip_Oquvchi.jpg" in names


# ---------------------------------------------------------------------------
# Phase 7: Bulk re-grade, 1-tap question override, group stats, keyboards
# ---------------------------------------------------------------------------


def test_regrade_exam_submissions(tmp_path):
    _run_async(_test_regrade_exam_submissions(tmp_path))


async def _test_regrade_exam_submissions(tmp_path):
    from app.services.sheet_generator import generate_exam_sheet

    sections = [
        {"type": "mcq_4", "start": 1, "end": 3},
        {"type": "open_single", "start": 4, "end": 4},
    ]
    tm = generate_exam_sheet(
        1, "Regrade Test", "9-A", sections, str(tmp_path / "sheet.pdf")
    )

    async with async_session_factory() as session:
        teacher = await create_teacher(
            session, telegram_id=666001, full_name="Regrade Teacher"
        )
        exam = await create_exam(
            session,
            teacher_id=teacher.id,
            title="Regrade Exam",
            group_name="9-A",
            closed_count=3,
            open_count=1,
            sections_json=sections,
            template_map_json=tm,
            answer_key_json={"closed": {"1": "A", "2": "A", "3": "A"}, "open": {"4": "1/2"}},
        )
        sub1 = await create_submission(
            session,
            exam_id=exam.id,
            student_name="Student One",
            raw_ocr_name="Student One",
            score=2.0,
            total=4.0,
            answers_json={
                "closed": {"1": "A", "2": "B", "3": "C"},
                "open": {"4": "0.5"},
                "wrong": ["2", "3"],
            },
            anomalies_json=[],
        )
        sub2 = await create_submission(
            session,
            exam_id=exam.id,
            student_name="Student Two",
            raw_ocr_name="Student Two",
            score=0.0,
            total=4.0,
            answers_json={
                "closed": {"1": "B", "2": "B", "3": "D"},
                "open": {"4": "9"},
                "wrong": ["1", "2", "3", "4"],
            },
            anomalies_json=[],
        )
        await session.commit()

        new_key = {"closed": {"1": "A", "2": "B", "3": "C"}, "open": {"4": "0,5"}}
        out_dir = str(tmp_path / "regraded")
        updated = await regrade_exam_submissions(
            session, exam_id=exam.id, new_answer_key=new_key, output_dir=out_dir
        )
        await session.commit()

        assert len(updated) == 2
        refreshed_exam = await get_exam(session, exam_id=exam.id)
        assert refreshed_exam.answer_key_json == new_key

        s1 = await get_submission(session, submission_id=sub1.id)
        s2 = await get_submission(session, submission_id=sub2.id)
        assert s1.score == 4.0
        assert s1.total == 4.0
        assert s1.percentage == 100.0
        assert s1.renamed_filename == "4_4 - Student_One.jpg"
        assert os.path.exists(s1.annotated_image_path)

        assert s2.score == 1.0
        assert s2.total == 4.0
        assert s2.percentage == 25.0
        assert s2.renamed_filename == "1_4 - Student_Two.jpg"
        assert os.path.exists(s2.annotated_image_path)


def test_override_submission_question(tmp_path):
    _run_async(_test_override_submission_question(tmp_path))


async def _test_override_submission_question(tmp_path):
    async with async_session_factory() as session:
        teacher = await create_teacher(
            session, telegram_id=666002, full_name="Override Teacher"
        )
        exam = await create_exam(
            session,
            teacher_id=teacher.id,
            title="Override Exam",
            group_name="9-B",
            closed_count=3,
            open_count=1,
            answer_key_json={"closed": {"1": "A", "2": "B", "3": "A"}, "open": {"4": "5"}},
        )
        sub = await create_submission(
            session,
            exam_id=exam.id,
            student_name="Valiyev Bobur",
            raw_ocr_name="Valiyev Bobur",
            score=2.0,
            total=4.0,
            answers_json={
                "closed": {"1": "A", "2": "C", "3": "A"},
                "open": {"4": "4"},
                "wrong": ["2", "4"],
            },
            anomalies_json=[{"question": "2", "type": "low_confidence"}],
        )
        await session.commit()

        out_dir = str(tmp_path / "override")
        updated = await override_submission_question(
            session, submission_id=sub.id, question="2", output_dir=out_dir
        )
        await session.commit()
        assert updated is not None
        assert updated.score == 3.0
        assert updated.percentage == 75.0
        assert updated.renamed_filename == "3_4 - Valiyev_Bobur.jpg"
        assert "2" not in updated.answers_json["wrong"]
        assert "2" in updated.answers_json["overridden"]
        assert updated.answers_json["closed"]["2"] == "B"
        assert updated.anomalies_json == []
        assert os.path.exists(updated.annotated_image_path)

        # Idempotent if tapped twice for same question
        again = await override_submission_question(
            session, submission_id=sub.id, question="2", output_dir=out_dir
        )
        await session.commit()
        assert again.score == 3.0


def test_group_statistics_and_phase7_ux_helpers():
    _run_async(_test_group_statistics_and_phase7_ux_helpers())


async def _test_group_statistics_and_phase7_ux_helpers():
    async with async_session_factory() as session:
        teacher = await create_teacher(
            session, telegram_id=666003, full_name="Stats Teacher"
        )
        group = await create_group(
            session,
            teacher_id=teacher.id,
            name="11-A",
            roster=["Karimov Alisher", "Valiyev Bobur", "Olimov Sardor"],
        )
        ex1 = await create_exam(
            session,
            teacher_id=teacher.id,
            title="Test 1",
            group_id=group.id,
            group_name=group.name,
        )
        ex2 = await create_exam(
            session,
            teacher_id=teacher.id,
            title="Test 2",
            group_id=group.id,
            group_name=group.name,
        )
        s1 = await create_submission(
            session,
            exam_id=ex1.id,
            student_name="Karimov Alisher",
            raw_ocr_name="Karimov Alisher",
            score=8.0,
            total=10.0,
        )
        s2 = await create_submission(
            session,
            exam_id=ex2.id,
            student_name="Karimov Alisher",
            raw_ocr_name="Karimov Alisher",
            score=10.0,
            total=10.0,
        )
        await session.commit()

    stats_text = format_group_statistics(
        group, [ex1, ex2], {ex1.id: [s1], ex2.id: [s2]}
    )
    assert "11-A" in stats_text
    assert "Karimov Alisher" in stats_text
    assert "90.0%" in stats_text

    # Top 4 roster matches + Phase 7 keyboards
    roster = [
        "Karimov Alisher",
        "Karimov Akmal",
        "Karimova Aziza",
        "Valiyev Bobur",
        "Toshmatov Jasur",
    ]
    top4 = top_roster_matches("Karimow Alishr", roster, limit=4)
    assert len(top4) == 4
    assert top4[0] == "Karimov Alisher"

    menu_texts = [btn.text for row in MAIN_MENU_KEYBOARD.keyboard for btn in row]
    assert "📝 Yangi imtihon" in menu_texts
    assert "📂 Imtihonlarim" in menu_texts
    assert "👥 Guruhlar" in menu_texts
    assert "❓ Yordam" in menu_texts

    dash_texts = [
        btn.text for row in exam_dashboard_keyboard(1, webapp_url="").inline_keyboard for btn in row
    ]
    assert "✏️ Imtihonni nomlash" in dash_texts
    assert "🔑 Kalitni tahrirlash" in dash_texts

    ren_kb = rename_suggestions_keyboard(10, top4)
    assert len(ren_kb.inline_keyboard) == 5  # 4 suggestions + cancel
    ovr_kb = score_override_keyboard(10, ["2", "38a"])
    ovr_texts = [b.text for row in ovr_kb.inline_keyboard for b in row]
    assert "✅ 2 ni to'g'ri (+1)" in ovr_texts
    assert "✅ 38a ni to'g'ri (+1)" in ovr_texts


# ---------------------------------------------------------------------------
# Phase 9: Adaptive Rasch weighting, Excel 2nd sheet, and storage cleanup
# ---------------------------------------------------------------------------


def test_adaptive_rasch_scoring_and_exports(tmp_path):
    _run_async(_test_adaptive_rasch_scoring_and_exports(tmp_path))


async def _test_adaptive_rasch_scoring_and_exports(tmp_path):
    from app.services.rasch_service import compute_adaptive_group_scores

    answer_key = {
        "closed": {"1": "A", "2": "B", "3": "C"},
        "open": {"4": "1/2"},
    }

    async with async_session_factory() as session:
        teacher = await create_teacher(
            session, telegram_id=999101, full_name="Rasch Teacher"
        )
        exam = await create_exam(
            session,
            teacher_id=teacher.id,
            title="Rasch Exam",
            group_name="11-B",
            closed_count=3,
            open_count=1,
            answer_key_json=answer_key,
        )
        # q1: 4/4 (100% -> 1pt); q2: 2/4 (50% -> 2pt); q3: 1/4 (25% -> 3pt); q4: 1/4 (25% -> 3pt)
        subs_spec = [
            ("Student Top", 4.0, {"closed": {"1": "A", "2": "B", "3": "C"}, "open": {"4": "0,5"}, "wrong": []}),
            ("Student Mid", 2.0, {"closed": {"1": "A", "2": "B", "3": "A"}, "open": {"4": "9"}, "wrong": ["3", "4"]}),
            ("Student Easy1", 1.0, {"closed": {"1": "A", "2": "D", "3": "A"}, "open": {"4": ""}, "wrong": ["2", "3", "4"]}),
            ("Student Easy2", 1.0, {"closed": {"1": "A", "2": "C", "3": "D"}, "open": {"4": ""}, "wrong": ["2", "3", "4"]}),
        ]
        subs = []
        for name, sc, ans_j in subs_spec:
            s = await create_submission(
                session,
                exam_id=exam.id,
                student_name=name,
                raw_ocr_name=name,
                score=sc,
                total=4.0,
                answers_json=ans_j,
            )
            subs.append(s)
        await session.commit()

    rasch = compute_adaptive_group_scores(subs, answer_key)
    pq = rasch["per_question"]
    assert pq["1"]["weight"] == 1.0
    assert pq["2"]["weight"] == 2.0
    assert pq["3"]["weight"] == 3.0
    assert pq["4"]["weight"] == 3.0
    assert rasch["weighted_total"] == 9.0

    top_adapt = rasch["per_submission"][subs[0].id]
    assert top_adapt["weighted_score"] == 9.0
    assert top_adapt["weighted_pct"] == 100.0
    assert top_adapt["grade_level"] == "A+"

    mid_adapt = rasch["per_submission"][subs[1].id]
    assert mid_adapt["weighted_score"] == 3.0  # q1 (1) + q2 (2)
    assert mid_adapt["weighted_pct"] == 33.33
    assert mid_adapt["grade_level"] == "-"

    # 4-question custom exam routes to Pure 100% Mode in Telegram & Excel (no Rasch/Vaznli/A+)
    text = format_exam_results(exam, subs)
    assert "Student Top" in text
    assert "100.0%" in text
    assert "Vaznli:" not in text
    assert "A+" not in text
    assert "Rash" not in text

    out_xlsx = tmp_path / "rasch_results.xlsx"
    export_exam_excel(exam, subs, str(out_xlsx))
    wb = openpyxl.load_workbook(str(out_xlsx))
    assert "Savollar tahlili" in wb.sheetnames

    ws1 = wb.worksheets[0]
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
    assert not any("Rash" in str(h) or "T-ball" in str(h) or "Daraja" in str(h) for h in headers1)
    assert ws1.cell(row=2, column=2).value == "Student Top"
    assert ws1.cell(row=2, column=4).value == 4
    assert ws1.cell(row=2, column=6).value == 100.0

    ws2 = wb["Savollar tahlili"]
    assert [ws2.cell(row=1, column=c).value for c in range(1, 6)] == [
        "Savol",
        "To'g'ri (%)",
        "To'g'ri soni",
        "Xatolik (%)",
        "Eng ko'p xato",
    ]
    q_acc = {ws2.cell(row=r, column=1).value: ws2.cell(row=r, column=2).value for r in range(2, 6)}
    assert q_acc == {"1": 100.0, "2": 50.0, "3": 25.0, "4": 25.0}


def test_cleanup_old_files(tmp_path):
    import time
    from app.services.cleanup_service import cleanup_old_files

    up_dir = tmp_path / "uploads"
    up_dir.mkdir()
    old_file = up_dir / "old.jpg"
    fresh_file = up_dir / "fresh.jpg"
    old_file.write_bytes(b"old")
    fresh_file.write_bytes(b"fresh")

    old_ts = time.time() - (35 * 86400)
    os.utime(old_file, (old_ts, old_ts))

    removed = cleanup_old_files([str(up_dir), str(tmp_path / "missing_dir")], max_age_days=30)
    assert removed == 1
    assert not old_file.exists()
    assert fresh_file.exists()


# ---------------------------------------------------------------------------
# Phase 3: Item analysis, class statistics, analytics card, Excel/ZIP upgrades
# ---------------------------------------------------------------------------


def _phase3_fixture():
    """Four in-memory submissions plus the canonical answer key."""
    from types import SimpleNamespace

    answer_key = {
        "closed": {"1": "A", "2": "B", "3": "C"},
        "open": {"4": "1/2"},
    }
    specs = [
        ("Sardor Top", 4.0, 100.0, {"1": "A", "2": "B", "3": "C"}, {"4": "1/2"}),
        ("Malika Mid", 3.0, 75.0, {"1": "A", "2": "C", "3": "C"}, {"4": "0,5"}),
        ("Jasur Low", 1.0, 25.0, {"1": "A", "2": "D", "3": "A"}, {"4": ""}),
        ("Nodira Zero", 0.0, 0.0, {"1": "B", "2": "C", "3": "A"}, {"4": "3/4"}),
    ]
    submissions = []
    for idx, (name, score, pct, closed, open_) in enumerate(specs, start=1):
        submissions.append(
            SimpleNamespace(
                id=idx,
                student_name=name,
                score=score,
                total=4.0,
                percentage=pct,
                answers_json={"closed": closed, "open": open_, "wrong": []},
                anomalies_json={},
                annotated_image_path=None,
                renamed_filename=None,
            )
        )
    exam = SimpleNamespace(
        id=77,
        title="Tahlil imtihoni",
        group_name="10-A",
        answer_key_json=answer_key,
        total_questions=4,
    )
    return exam, submissions, answer_key


def test_item_analysis_and_class_statistics():
    from app.services.rasch_service import (
        compute_class_statistics,
        compute_item_analysis,
        list_exam_questions,
    )

    exam, submissions, answer_key = _phase3_fixture()

    questions = list_exam_questions(answer_key)
    assert questions == [
        ("1", "A", True),
        ("2", "B", True),
        ("3", "C", True),
        ("4", "1/2", False),
    ]

    analysis = compute_item_analysis(submissions, answer_key)
    pq = analysis["per_question"]
    assert pq["1"]["correct_count"] == 3
    assert pq["1"]["accuracy"] == 75.0
    assert pq["1"]["most_common_wrong"] == "B"
    assert pq["2"]["accuracy"] == 25.0
    assert pq["2"]["error_rate"] == 75.0
    assert pq["2"]["most_common_wrong"] == "C"
    assert pq["2"]["most_common_wrong_count"] == 2
    assert pq["3"]["most_common_wrong"] == "A"
    assert pq["4"]["type"] == "open"
    assert pq["4"]["most_common_wrong"] == "3/4"

    hardest = analysis["hardest_questions"]
    assert [item["question"] for item in hardest] == ["2", "3", "4"]
    assert [item["accuracy"] for item in hardest] == [25.0, 50.0, 50.0]

    stats = compute_class_statistics(submissions)
    assert stats["count"] == 4
    assert stats["mean_score"] == 2.0
    assert stats["median_score"] == 2.0
    assert stats["max_score"] == 4.0
    assert stats["min_score"] == 0.0
    assert stats["mean_pct"] == 50.0
    assert stats["median_pct"] == 50.0
    assert [item["count"] for item in stats["distribution"]] == [1, 1, 0, 1, 1]


def test_format_exam_analytics_card():
    from app.services.export_service import format_exam_analytics

    exam, submissions, _ = _phase3_fixture()
    text = format_exam_analytics(exam, submissions)

    assert "Tahlil: Tahlil imtihoni" in text
    assert "Qatnashchilar: <b>4</b> ta" in text
    assert "O'rtacha: <b>2</b> ball (50%)" in text
    assert "Mediana: <b>2</b> ball" in text
    assert "Ball taqsimoti:" in text
    assert "0–20%: 1 ta" in text
    assert "81–100%: 1 ta" in text
    assert "Eng qiyin savollar:" in text
    assert "2-savol — 25% to'g'ri (xato 75%)" in text
    assert "eng ko'p xato: <code>C</code> (2 ta)" in text


def test_excel_phase3_ranked_sheet_features(tmp_path):
    from app.services.export_service import GREEN_FILL, RED_FILL, export_exam_excel
    from app.services.rasch_service import list_exam_questions

    exam, submissions, answer_key = _phase3_fixture()
    out = tmp_path / "phase3.xlsx"
    export_exam_excel(exam, submissions, str(out))

    wb = openpyxl.load_workbook(str(out))
    assert wb.sheetnames == ["Natijalar", "Savollar tahlili"]
    ws = wb["Natijalar"]

    questions = list_exam_questions(answer_key)
    first_q_col = ws.max_column - len(questions) + 1
    assert ws.cell(row=1, column=first_q_col).value == "1-savol"

    # Sorted by raw score: Sardor, Malika, Jasur, Nodira.
    assert ws.cell(row=2, column=2).value == "Sardor Top"
    assert ws.cell(row=5, column=2).value == "Nodira Zero"

    # 1/0 correctness cells with green/red fills.
    assert ws.cell(row=2, column=first_q_col).value == 1
    assert ws.cell(row=2, column=first_q_col).fill.fgColor.rgb == GREEN_FILL.fgColor.rgb
    assert ws.cell(row=5, column=first_q_col).value == 0
    assert ws.cell(row=5, column=first_q_col).fill.fgColor.rgb == RED_FILL.fgColor.rgb

    # Summary formulas below the ranked table (col 4 = To'g'ri, col 6 = Foiz (100%)).
    summary_row = 5 + 2
    assert ws.cell(row=summary_row, column=2).value == "O'rtacha"
    assert ws.cell(row=summary_row, column=4).value == "=AVERAGE(D2:D5)"
    assert ws.cell(row=summary_row + 1, column=4).value == "=MAX(D2:D5)"
    assert ws.cell(row=summary_row + 2, column=4).value == "=MIN(D2:D5)"
    assert ws.cell(row=summary_row, column=6).value == "=AVERAGE(F2:F5)"
    assert ws.freeze_panes == "C2"

    ws2 = wb["Savollar tahlili"]
    assert ws2.cell(row=1, column=4).value == "Xatolik (%)"
    assert ws2.cell(row=1, column=5).value == "Eng ko'p xato"
    q2_row = next(
        row for row in range(2, 6) if ws2.cell(row=row, column=1).value == "2"
    )
    assert ws2.cell(row=q2_row, column=2).value == 25.0
    assert ws2.cell(row=q2_row, column=4).value == 75.0
    assert ws2.cell(row=q2_row, column=5).value == "C (2 ta)"
    assert ws2.freeze_panes == "A2"


def test_zip_deduplicates_identical_filenames(tmp_path):
    from types import SimpleNamespace
    from PIL import Image

    from app.services.export_service import export_exam_zip

    img_a = tmp_path / "a.jpg"
    img_b = tmp_path / "b.jpg"
    Image.new("RGB", (20, 20), color="white").save(str(img_a))
    Image.new("RGB", (20, 20), color="black").save(str(img_b))

    exam = SimpleNamespace(id=1, title="Dedup", group_name="9-A")
    subs = [
        SimpleNamespace(
            student_name="Dup Oquvchi",
            score=1.0,
            total=1.0,
            annotated_image_path=str(img_a),
            renamed_filename="1_1 - Dup_Oquvchi.jpg",
        ),
        SimpleNamespace(
            student_name="Dup Oquvchi",
            score=1.0,
            total=1.0,
            annotated_image_path=str(img_b),
            renamed_filename="1_1 - Dup_Oquvchi.jpg",
        ),
    ]

    out = tmp_path / "dedup.zip"
    export_exam_zip(exam, subs, str(out))

    with zipfile.ZipFile(str(out)) as zf:
        names = zf.namelist()
    assert names == ["1_1 - Dup_Oquvchi.jpg", "1_1 - Dup_Oquvchi (2).jpg"]
