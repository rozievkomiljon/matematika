"""Regression tests for 2-page Uzbek PDF reports (30-q & 45-q Rasch),
40-student auto-pagination, batch Rasch recomputation, roster safety,
Excel+PDF keyboard buttons, and Zero-Disk cleanup."""

from __future__ import annotations

import os
import time
import tracemalloc
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pypdfium2 as pdfium
import pytest
import pytest_asyncio
from aiogram.types import User
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.bot.handlers import export as export_handlers
from app.bot.handlers import scan as scan_handlers
from app.bot.keyboards import (
    batch_summary_keyboard,
    exam_analytics_keyboard,
    exam_dashboard_keyboard,
)
from app.bot.result_format import build_batch_summary
from app.db import session as db_session_mod
from app.db.repository import (
    create_exam,
    create_submission,
    create_teacher,
)
from app.db.session import Base
from app.services.pdf_report_service import generate_exam_pdf_report
from app.services.rasch_service import compute_rasch_1pl
from app.services.roster_matcher import match_student_name


def _make_ms45_exam():
    sections = [
        {"type": "mcq_4", "start": 1, "end": 32},
        {"type": "mcq_6", "start": 33, "end": 35},
        {"type": "open_ab", "start": 36, "end": 45},
    ]
    closed = {str(i): ["A", "B", "C", "D"][(i - 1) % 4] for i in range(1, 33)}
    for i in range(33, 36):
        closed[str(i)] = ["A", "B", "C", "D", "E", "F"][i % 6]
    open_ = {}
    for q in range(36, 46):
        open_[f"{q}a"] = str(q)
        open_[f"{q}b"] = f"{q}/2"
    ak = {"closed": closed, "open": open_}
    return SimpleNamespace(
        id=147,
        title="147-MOCK Milliy Sertifikat",
        group_name="MS-O‘qituvchi guruhi",
        closed_count=35,
        open_count=10,
        sections_json=sections,
        answer_key_json=ak,
        get_variants_map=lambda: {"1": ak},
    )


def _make_dtm30_exam():
    sections = [{"type": "mcq_4", "start": 1, "end": 30}]
    closed = {str(i): ["A", "B", "C", "D"][(i - 1) % 4] for i in range(1, 31)}
    ak = {"closed": closed, "open": {}}
    return SimpleNamespace(
        id=30,
        title="DTM 30-talik Sinov",
        group_name="DTM G‘oliblar",
        closed_count=30,
        open_count=0,
        sections_json=sections,
        answer_key_json=ak,
        get_variants_map=lambda: {"1": ak},
    )


def _build_subs(exam, count: int) -> list[SimpleNamespace]:
    ak = exam.answer_key_json
    closed_k = ak["closed"]
    open_k = ak["open"]
    labels = list(closed_k.keys()) + list(open_k.keys())
    rng = np.random.default_rng(77 + count)
    true_beta = np.linspace(-1.8, 1.8, len(labels))
    uz_names = [
        "O‘rinov G‘ayrat",
        "Gʻofurova Oʻgʻiloy",
        "Karimov Alisher",
        "Qodirova Malika",
        "Sobirov Sardor",
        "Toshmatova «Nodira»",
    ]
    subs = []
    for i in range(count):
        theta = -1.5 + (3.0 * i / max(1, count - 1))
        draws = rng.random(len(labels)) < (1.0 / (1.0 + np.exp(-(theta - true_beta))))
        closed_ans = {}
        open_ans = {}
        wrong = []
        for j, lbl in enumerate(labels):
            if lbl in closed_k:
                kv = closed_k[lbl]
                if draws[j]:
                    closed_ans[lbl] = kv
                else:
                    closed_ans[lbl] = "B" if kv != "B" else "A"
                    wrong.append(lbl)
            else:
                kv = open_k[lbl]
                if draws[j]:
                    open_ans[lbl] = kv
                else:
                    open_ans[lbl] = "999"
                    wrong.append(lbl)
        tot = float(len(labels))
        sc = float(len(labels) - len(wrong))
        name = uz_names[i] if i < len(uz_names) else f"Oʻquvchi #{i + 1}"
        subs.append(
            SimpleNamespace(
                id=i + 1,
                student_name=name,
                variant="1" if i % 2 == 0 else "2",
                score=sc,
                total=tot,
                percentage=round((sc / tot) * 100.0, 2) if tot else 0.0,
                answers_json={"closed": closed_ans, "open": open_ans, "wrong": wrong},
                anomalies_json=[],
            )
        )
    return subs


def _pdf_page_count(path: Path) -> int:
    doc = pdfium.PdfDocument(str(path))
    try:
        return len(doc)
    finally:
        doc.close()


@pytest.mark.parametrize("n_students", [10, 21, 40])
def test_pdf_report_30q_and_45q_pagination_and_unicode(tmp_path, n_students: int):
    exam_30 = _make_dtm30_exam()
    subs_30 = _build_subs(exam_30, n_students)
    out_30 = tmp_path / f"dtm30_{n_students}.pdf"
    generate_exam_pdf_report(
        exam_30,
        subs_30,
        out_30,
        teacher_name="O‘qituvchi G‘olibjon",
        center_name="Matematika Markazi",
    )
    assert out_30.exists()
    data_30 = out_30.read_bytes()
    assert data_30.startswith(b"%PDF-") and len(data_30) > 15_000
    pages_30 = _pdf_page_count(out_30)
    assert pages_30 == (2 if n_students <= 21 else 3)

    exam_45 = _make_ms45_exam()
    subs_45 = _build_subs(exam_45, n_students)
    out_45 = tmp_path / f"ms45_{n_students}.pdf"
    tracemalloc.start()
    t0 = time.perf_counter()
    generate_exam_pdf_report(
        exam_45,
        subs_45,
        out_45,
        teacher_name="O‘qituvchi G‘olibjon",
        benchmark_avg_pct=52.5,
    )
    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert out_45.exists()
    data_45 = out_45.read_bytes()
    assert data_45.startswith(b"%PDF-") and len(data_45) > 20_000
    pages_45 = _pdf_page_count(out_45)
    assert pages_45 >= (2 if n_students <= 21 else 3)
    assert elapsed < 15.0
    assert peak_bytes < 120 * 1024 * 1024


def test_roster_matcher_never_matches_nomalum_to_student():
    roster = ["Nurali Karimov", "Aliyev Vali", "Nodira Sobirova"]
    assert match_student_name("Noma'lum", roster) == "Noma'lum"
    assert match_student_name("Noma’lum", roster) == "Noma’lum"
    assert match_student_name("unknown", roster) == "unknown"
    assert match_student_name("   ", roster) == "   "
    assert match_student_name("Aliyev Valli", roster) == "Aliyev Vali"


def test_batch_summary_recomputes_and_formats_rasch_scores():
    exam_45 = _make_ms45_exam()
    subs = _build_subs(exam_45, 40)
    rasch = compute_rasch_1pl(subs, exam_45.answer_key_json)
    results = [
        {
            "submission_id": s.id,
            "student_name": s.student_name,
            "score": s.score,
            "total": s.total,
            "percentage": s.percentage,
            "variant": s.variant,
            "anomalies": [],
        }
        for s in subs
    ]
    text, flagged = build_batch_summary(
        results,
        title="PDF tekshiruv yakunlandi",
        is_rasch=True,
        rasch_data=rasch,
    )
    assert "Rash o'rtacha T-ball:" in text
    assert "Eng yaxshilar:" in text
    assert flagged == 0
    # Top student must include T-ball and grade label in parentheses
    assert "(" in text and ")" in text


def test_keyboards_expose_both_excel_and_pdf_buttons():
    for kb in (
        batch_summary_keyboard(12, 2),
        exam_dashboard_keyboard(12, webapp_url="", review_count=1, variants=["1", "2"]),
        exam_analytics_keyboard(12),
    ):
        datas = [btn.callback_data for row in kb.inline_keyboard for btn in row if btn.callback_data]
        assert "export:xlsx:12" in datas
        assert "export:pdf:12" in datas


@pytest_asyncio.fixture
async def export_db(tmp_path, monkeypatch):
    db_path = tmp_path / "export_pdf_test.db"
    eng = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    factory = async_sessionmaker(eng, expire_on_commit=False)
    monkeypatch.setattr(db_session_mod, "engine", eng)
    monkeypatch.setattr(db_session_mod, "async_session_factory", factory)
    monkeypatch.setattr(export_handlers, "async_session_factory", factory)
    monkeypatch.setattr(scan_handlers, "async_session_factory", factory)
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        yield factory
    finally:
        await eng.dispose()


@pytest.mark.asyncio
async def test_cb_export_pdf_isolation_zero_disk_and_cohort_rasch_helper(export_db):
    exam_45 = _make_ms45_exam()
    async with export_db() as session:
        t1 = await create_teacher(session, telegram_id=701001, full_name="Ustoz O‘ktam")
        await create_teacher(session, telegram_id=701002, full_name="Begona Ustoz")
        ex = await create_exam(
            session,
            teacher_id=t1.id,
            title=exam_45.title,
            group_name=exam_45.group_name,
            closed_count=35,
            open_count=10,
            sections_json=exam_45.sections_json,
            answer_key_json=exam_45.answer_key_json,
        )
        for s in _build_subs(exam_45, 40):
            await create_submission(
                session,
                exam_id=ex.id,
                student_name=s.student_name,
                raw_ocr_name=s.student_name,
                variant=s.variant,
                score=s.score,
                total=s.total,
                answers_json=s.answers_json,
                anomalies_json=[],
            )
        await session.commit()

    # Whole-cohort Rasch recomputation helper
    is_r, rasch_data = await scan_handlers._compute_exam_rasch_for_summary(ex.id)
    assert is_r is True
    assert rasch_data is not None and rasch_data["cohort_size"] == 40

    # Per-exam save lock identity
    l1 = scan_handlers._get_exam_save_lock(ex.id)
    l2 = scan_handlers._get_exam_save_lock(ex.id)
    l3 = scan_handlers._get_exam_save_lock(ex.id + 999)
    assert l1 is l2 and l1 is not l3

    # Teacher 2 cannot export Teacher 1's PDF
    cb_stranger = SimpleNamespace(
        data=f"export:pdf:{ex.id}",
        from_user=User(id=701002, is_bot=False, first_name="Begona"),
        message=SimpleNamespace(answer_document=AsyncMock()),
        answer=AsyncMock(),
    )
    await export_handlers.cb_export_pdf(cb_stranger)
    cb_stranger.message.answer_document.assert_not_awaited()
    assert "topilmadi" in cb_stranger.answer.call_args.args[0].lower()

    # Teacher 1 gets valid PDF bytes and zero leftover files in exports/uploads
    exports_before = set(os.listdir("exports")) if os.path.isdir("exports") else set()
    cb_owner = SimpleNamespace(
        data=f"export:pdf:{ex.id}",
        from_user=User(id=701001, is_bot=False, first_name="O‘ktam"),
        message=SimpleNamespace(answer_document=AsyncMock()),
        answer=AsyncMock(),
    )
    await export_handlers.cb_export_pdf(cb_owner)
    cb_owner.message.answer_document.assert_awaited_once()
    sent_doc = cb_owner.message.answer_document.call_args.args[0]
    assert sent_doc.filename.endswith("_hisobot.pdf")
    assert sent_doc.data.startswith(b"%PDF-") and len(sent_doc.data) > 20_000

    exports_after = set(os.listdir("exports")) if os.path.isdir("exports") else set()
    assert exports_after == exports_before
