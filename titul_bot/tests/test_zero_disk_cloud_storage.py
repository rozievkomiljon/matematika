"""Tests for Telegram file_id cloud storage and zero-disk local cleanup.

Verifies:
  1. Idempotent schema migration adds ``submissions.telegram_file_id`` to
     legacy SQLite databases.
  2. Scanning a photo persists ``Submission.telegram_file_id`` and immediately
     deletes both local ``uploads/raw`` and ``uploads/annotated`` files.
  3. Direct student delivery sends via ``submission.telegram_file_id`` even
     when the local annotated image is absent; fallback from a local file
     captures ``file_id`` and deletes the local copy immediately.
  4. On-demand ZIP export fetches images via ``bot.download(telegram_file_id)``
     into a temporary directory when local files are absent, delivers a valid
     deduplicated ZIP, and leaves ``exports/`` empty.
  5. Excel export and PDF generation leave ``exports/`` and ``uploads/pdfs/``
     clean on disk.
  6. ``cleanup_service.cleanup_old_files`` defaults to ``max_age_days=1`` and
     removes orphan temp files older than 1 day.
"""

from __future__ import annotations

import asyncio
import io
import os
import sys
import time
import zipfile
from pathlib import Path

import cv2
import openpyxl
import pytest
from aiogram.methods import SendDocument, SendMessage
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import settings  # noqa: E402
from app.db.repository import (  # noqa: E402
    create_exam,
    create_group,
    create_submission,
    create_teacher,
    get_exam,
    get_submission,
    get_submissions_by_exam,
    get_teacher,
    upsert_student_link,
)
from app.db.session import (  # noqa: E402
    Base,
    async_session_factory,
    engine,
    ensure_schema_columns,
    init_db,
)
from app.services.cleanup_service import (  # noqa: E402
    cleanup_old_files,
    extract_telegram_file_id,
    safe_remove_file,
)
from app.services.sheet_generator import (  # noqa: E402
    generate_exam_sheet,
    render_synthetic_sheet,
)
from tests.test_bot_handlers import BotHarness  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _prepare_db():
    async def _setup():
        await init_db()
        await engine.dispose()

    asyncio.run(_setup())
    yield

    async def _teardown():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await engine.dispose()

    asyncio.run(_teardown())


def test_ensure_schema_columns_adds_telegram_file_id_on_legacy_db(tmp_path):
    """Legacy SQLite DB without ``telegram_file_id`` gets migrated safely and idempotently."""
    db_file = tmp_path / "legacy_zero_disk.db"
    url = f"sqlite+aiosqlite:///{db_file.as_posix()}"

    async def _run():
        eng = create_async_engine(url, echo=False)
        try:
            async with eng.begin() as conn:
                await conn.execute(
                    text(
                        "CREATE TABLE submissions ("
                        "id INTEGER PRIMARY KEY, "
                        "exam_id INTEGER NOT NULL, "
                        "student_name VARCHAR(255) NOT NULL)"
                    )
                )
            async with eng.begin() as conn:
                await ensure_schema_columns(conn)
            # Idempotent second run must not raise
            async with eng.begin() as conn:
                await ensure_schema_columns(conn)

            async with eng.connect() as conn:
                rows = (await conn.execute(text("PRAGMA table_info(submissions)"))).fetchall()
                col_names = {r[1] for r in rows}
            assert "telegram_file_id" in col_names
        finally:
            await eng.dispose()

    asyncio.run(_run())


def test_photo_scan_persists_file_id_and_deletes_local_files_immediately(tmp_path, monkeypatch):
    """Photo scan stores ``Submission.telegram_file_id`` and removes local JPGs right away."""
    monkeypatch.chdir(tmp_path)

    async def _run():
        prev_ocr = settings.OCR_MODE
        settings.OCR_MODE = "mock"
        h = BotHarness(user_id=889101, full_name="ZeroDisk Ustoz")
        try:
            await init_db()
            async with async_session_factory() as session:
                teacher = await get_teacher(session, telegram_id=889101)
                if teacher is None:
                    teacher = await create_teacher(
                        session, telegram_id=889101, full_name="ZeroDisk Ustoz"
                    )
                sections = [{"type": "mcq_4", "start": 1, "end": 5}]
                pdf_tmp = tmp_path / "ref.pdf"
                tm = generate_exam_sheet(
                    exam_id=1,
                    title="ZeroDisk Test",
                    group_name="10-A",
                    sections=sections,
                    output_pdf_path=str(pdf_tmp),
                    variant="1",
                )
                pdf_tmp.unlink(missing_ok=True)
                exam = await create_exam(
                    session,
                    teacher_id=teacher.id,
                    title="ZeroDisk Test",
                    group_name="10-A",
                    closed_count=5,
                    open_count=0,
                    answer_key_json={
                        "closed": {"1": "A", "2": "B", "3": "C", "4": "D", "5": "A"},
                        "open": {},
                    },
                    sections_json=sections,
                    template_map_json=tm,
                )
                await session.commit()
                exam_id = exam.id

            sheet = render_synthetic_sheet(
                exam_id,
                sections,
                tm,
                {"1": "A", "2": "B", "3": "C", "4": "D", "5": "A"},
                "Karimov Ali",
                variant="1",
            )
            ok, buf = cv2.imencode(".jpg", sheet)
            assert ok

            await h.tap(f"dashboard:scan:{exam_id}")
            calls = await h.send_photo(buf.tobytes())
            doc = next(c for c in calls if isinstance(c, SendDocument))
            assert "5/5" in (doc.caption or "")

            async with async_session_factory() as session:
                subs = await get_submissions_by_exam(session, exam_id=exam_id)
                assert len(subs) == 1
                sub = subs[0]

            # 1) telegram_file_id saved in DB and backed by Telegram cloud
            assert sub.telegram_file_id is not None
            assert sub.telegram_file_id.startswith("tg_doc_")
            assert sub.telegram_file_id in h.session.cloud_files
            assert len(h.session.cloud_files[sub.telegram_file_id]) > 1000

            # 2) Both annotated and raw local files were immediately deleted from disk
            assert sub.annotated_image_path
            assert not os.path.exists(sub.annotated_image_path)
            if sub.raw_image_path:
                assert not os.path.exists(sub.raw_image_path)

            uploads_dir = tmp_path / "uploads"
            leftover_files = [p for p in uploads_dir.rglob("*") if p.is_file()] if uploads_dir.exists() else []
            assert leftover_files == []
        finally:
            settings.OCR_MODE = prev_ocr
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


def test_student_delivery_uses_file_id_when_local_file_missing_and_cleans_fallback(tmp_path, monkeypatch):
    """Student delivery sends by ``file_id`` when local file is gone; fallback caches & deletes."""
    monkeypatch.chdir(tmp_path)

    async def _run():
        h = BotHarness(user_id=889102, full_name="Delivery Ustoz")
        try:
            await init_db()
            # Create one real local file for fallback student #2
            fallback_img = tmp_path / "uploads" / "annotated" / "fallback.jpg"
            fallback_img.parent.mkdir(parents=True, exist_ok=True)
            fallback_img.write_bytes(b"\xff\xd8\xff\xe0FAKE_JPEG_LOCAL_FALLBACK\xff\xd9")

            async with async_session_factory() as session:
                teacher = await get_teacher(session, telegram_id=889102)
                if teacher is None:
                    teacher = await create_teacher(
                        session, telegram_id=889102, full_name="Delivery Ustoz"
                    )
                group = await create_group(
                    session,
                    teacher_id=teacher.id,
                    name="11-ZeroDisk",
                    roster=["Alisher Karimov", "Bobur Valiyev"],
                )
                await upsert_student_link(
                    session,
                    group_id=group.id,
                    full_name="Alisher Karimov",
                    telegram_user_id=501001,
                )
                await upsert_student_link(
                    session,
                    group_id=group.id,
                    full_name="Bobur Valiyev",
                    telegram_user_id=501002,
                )
                exam = await create_exam(
                    session,
                    teacher_id=teacher.id,
                    title="Cloud Delivery Exam",
                    group_id=group.id,
                    group_name=group.name,
                    closed_count=5,
                    open_count=0,
                    answer_key_json={"closed": {"1": "A"}, "open": {}},
                    sections_json=[{"type": "mcq_4", "start": 1, "end": 5}],
                )
                # Student 1: file already in Telegram cloud, local path DOES NOT exist
                sub1 = await create_submission(
                    session,
                    exam_id=exam.id,
                    student_name="Alisher Karimov",
                    raw_ocr_name="Alisher Karimov",
                    score=5.0,
                    total=5.0,
                    annotated_image_path=str(tmp_path / "uploads" / "deleted_sheet.jpg"),
                    renamed_filename="5_5 - Alisher Karimov.jpg",
                    telegram_file_id="cloud_file_id_alisher",
                )
                # Student 2: legacy/PDF-batch local file without telegram_file_id yet
                sub2 = await create_submission(
                    session,
                    exam_id=exam.id,
                    student_name="Bobur Valiyev",
                    raw_ocr_name="Bobur Valiyev",
                    score=4.0,
                    total=5.0,
                    annotated_image_path=str(fallback_img),
                    renamed_filename="4_5 - Bobur Valiyev.jpg",
                    telegram_file_id=None,
                )
                await session.commit()
                exam_id = exam.id
                sub2_id = sub2.id
                assert sub1.telegram_file_id == "cloud_file_id_alisher"

            calls = await h.tap(f"publish:students_go:{exam_id}")
            docs = [c for c in calls if isinstance(c, SendDocument)]
            assert len(docs) == 2

            by_chat = {int(d.chat_id): d for d in docs}
            # Student 1 received direct Telegram cloud file_id (no disk read needed)
            assert by_chat[501001].document == "cloud_file_id_alisher"
            assert "Alisher Karimov" in (by_chat[501001].caption or "")

            # Student 2 uploaded via BufferedInputFile, persisted file_id, and deleted local file
            assert hasattr(by_chat[501002].document, "data")
            assert not fallback_img.exists()

            async with async_session_factory() as session:
                refreshed_sub2 = await get_submission(session, submission_id=sub2_id)
                assert refreshed_sub2 is not None
                assert refreshed_sub2.telegram_file_id is not None
                assert refreshed_sub2.telegram_file_id.startswith("tg_doc_")
        finally:
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


def test_on_demand_zip_excel_and_pdf_leave_disk_empty(tmp_path, monkeypatch):
    """ZIP fetches from Telegram ``file_id`` when local files are gone; Excel/PDF leave 0 files."""
    monkeypatch.chdir(tmp_path)

    async def _run():
        h = BotHarness(user_id=889103, full_name="Export Ustoz")
        try:
            await init_db()
            # Pre-seed Telegram mock cloud storage with 2 distinct JPEG payloads
            h.session.cloud_files["tg_cloud_s1"] = b"\xff\xd8\xff\xe0STUDENT_ONE_IMG\xff\xd9"
            h.session.cloud_files["tg_cloud_s2"] = b"\xff\xd8\xff\xe0STUDENT_TWO_IMG\xff\xd9"

            async with async_session_factory() as session:
                teacher = await get_teacher(session, telegram_id=889103)
                if teacher is None:
                    teacher = await create_teacher(
                        session, telegram_id=889103, full_name="Export Ustoz"
                    )
                exam = await create_exam(
                    session,
                    teacher_id=teacher.id,
                    title="Cloud Export Test",
                    group_name="9-B",
                    closed_count=5,
                    open_count=0,
                    answer_key_json={
                        "closed": {"1": "A", "2": "B", "3": "C", "4": "D", "5": "A"},
                        "open": {},
                    },
                    sections_json=[{"type": "mcq_4", "start": 1, "end": 5}],
                )
                # Both submissions have non-existent local paths, ONLY telegram_file_id!
                await create_submission(
                    session,
                    exam_id=exam.id,
                    student_name="Dilshod",
                    raw_ocr_name="Dilshod",
                    score=5.0,
                    total=5.0,
                    answers_json={"closed": {"1": "A", "2": "B", "3": "C", "4": "D", "5": "A"}, "open": {}, "wrong": []},
                    annotated_image_path=str(tmp_path / "uploads" / "missing_1.jpg"),
                    renamed_filename="5_5 - Dilshod.jpg",
                    telegram_file_id="tg_cloud_s1",
                )
                await create_submission(
                    session,
                    exam_id=exam.id,
                    student_name="Dilshod",  # intentional duplicate name to test deduplication
                    raw_ocr_name="Dilshod",
                    score=5.0,
                    total=5.0,
                    answers_json={"closed": {"1": "A", "2": "B", "3": "C", "4": "D", "5": "A"}, "open": {}, "wrong": []},
                    annotated_image_path=str(tmp_path / "uploads" / "missing_2.jpg"),
                    renamed_filename="5_5 - Dilshod.jpg",
                    telegram_file_id="tg_cloud_s2",
                )
                await session.commit()
                exam_id = exam.id

            # 1) On-demand ZIP via Telegram cloud download
            zip_calls = await h.tap(f"export:zip:{exam_id}")
            zip_doc = next(c for c in zip_calls if isinstance(c, SendDocument))
            assert zip_doc.document.filename.endswith(".zip")
            with zipfile.ZipFile(io.BytesIO(zip_doc.document.data)) as zf:
                names = sorted(zf.namelist())
                assert len(names) == 2
                assert names[0] != names[1]
                payloads = {zf.read(n) for n in names}
                assert payloads == {
                    b"\xff\xd8\xff\xe0STUDENT_ONE_IMG\xff\xd9",
                    b"\xff\xd8\xff\xe0STUDENT_TWO_IMG\xff\xd9",
                }

            # 2) Excel export via BufferedInputFile
            xlsx_calls = await h.tap(f"export:xlsx:{exam_id}")
            xlsx_doc = next(c for c in xlsx_calls if isinstance(c, SendDocument))
            assert xlsx_doc.document.filename.endswith(".xlsx")
            wb = openpyxl.load_workbook(io.BytesIO(xlsx_doc.document.data))
            assert wb.sheetnames == ["Natijalar", "Savollar tahlili"]

            # 3) PDF generation via BufferedInputFile
            pdf_calls = await h.tap(f"dashboard:pdf:{exam_id}")
            pdf_doc = next(c for c in pdf_calls if isinstance(c, SendDocument))
            assert pdf_doc.document.filename.endswith(".pdf")
            assert pdf_doc.document.data.startswith(b"%PDF")

            # 4) Verify ZERO files remain in uploads/ or exports/
            for folder_name in ("uploads", "exports"):
                folder = tmp_path / folder_name
                if folder.exists():
                    leftovers = [p for p in folder.rglob("*") if p.is_file()]
                    assert leftovers == [], f"Unexpected leftover files in {folder_name}: {leftovers}"
        finally:
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


def test_cleanup_service_default_1_day_and_helpers(tmp_path):
    """Safety-net cleanup defaults to 1 day; helpers safely handle missing files and messages."""
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    old_file = uploads / "orphan_old.jpg"
    fresh_file = uploads / "fresh.jpg"
    old_file.write_bytes(b"old")
    fresh_file.write_bytes(b"fresh")

    # Backdate old_file by 2 days (> 1 day default threshold)
    two_days_ago = time.time() - 2 * 86400
    os.utime(old_file, (two_days_ago, two_days_ago))

    deleted_count = cleanup_old_files(directories=(uploads,))
    assert deleted_count == 1
    assert not old_file.exists()
    assert fresh_file.exists()

    # safe_remove_file removes existing file and silently ignores None / missing paths
    removed = safe_remove_file(str(fresh_file), str(tmp_path / "nope.jpg"), None, "")
    assert removed == 1
    assert not fresh_file.exists()

    # extract_telegram_file_id handles None, document, and photo messages
    assert extract_telegram_file_id(None) is None

    class _DocObj:
        file_id = "doc_123"

    class _PhotoObj:
        file_id = "photo_456"

    class _MsgDoc:
        document = _DocObj()
        photo = None

    class _MsgPhoto:
        document = None
        photo = [_PhotoObj()]

    assert extract_telegram_file_id(_MsgDoc()) == "doc_123"
    assert extract_telegram_file_id(_MsgPhoto()) == "photo_456"
