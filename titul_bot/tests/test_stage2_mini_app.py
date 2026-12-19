"""Stage 2 verification: Full Telegram Mini App API, HMAC initData auth, and UI."""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import urllib.parse
from types import SimpleNamespace
from unittest.mock import AsyncMock

import openpyxl
import pytest
import pytest_asyncio
from aiogram.types import Chat, User
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.api import main as api_main
from app.api.main import app as fastapi_app
from app.bot.handlers import exam as exam_handlers
from app.config import settings
from app.db import session as db_session_mod
from app.db.repository import (
    create_exam,
    create_group,
    create_submission,
    create_teacher,
    grant_allowed_user,
)
from app.db.session import Base


@pytest_asyncio.fixture
async def miniapp_db(tmp_path, monkeypatch):
    db_path = tmp_path / "miniapp_test.db"
    test_engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", echo=False)
    test_factory = async_sessionmaker(test_engine, expire_on_commit=False)

    monkeypatch.setattr(db_session_mod, "engine", test_engine)
    monkeypatch.setattr(db_session_mod, "async_session_factory", test_factory)
    monkeypatch.setattr(api_main, "async_session_factory", test_factory)
    monkeypatch.setattr(exam_handlers, "async_session_factory", test_factory)

    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        yield test_factory
    finally:
        await test_engine.dispose()


def _build_init_data(user_id: int, bot_token: str, first_name: str = "Ustoz") -> str:
    import time
    fields = {
        "auth_date": str(int(time.time())),
        "query_id": "AAEAAAE",
        "user": json.dumps({"id": user_id, "first_name": first_name, "username": f"u{user_id}"}),
    }
    dcs = "\n".join(f"{k}={fields[k]}" for k in sorted(fields))
    secret = hmac.new(b"WebAppData", bot_token.encode(), hashlib.sha256).digest()
    fields["hash"] = hmac.new(secret, dcs.encode(), hashlib.sha256).hexdigest()
    return urllib.parse.urlencode(fields)


def test_scanner_html_contains_full_miniapp_sections():
    client = TestClient(fastapi_app)
    resp = client.get("/scanner")
    assert resp.status_code == 200
    body = resp.text
    assert "Titul Varaq" in body
    assert "tab-scan" in body
    assert "tab-results" in body
    assert "tab-groups" in body
    assert "/api/webapp/exams" in body
    assert "/export.xlsx" in body
    assert "/send-excel" in body


@pytest.mark.asyncio
async def test_miniapp_initdata_auth_and_isolation(miniapp_db, monkeypatch):
    async with miniapp_db() as session:
        t1 = await create_teacher(session, telegram_id=810001, full_name="Ustoz Bir")
        t2 = await create_teacher(session, telegram_id=810002, full_name="Ustoz Ikki")
        await grant_allowed_user(session, telegram_user_id=810001, role="teacher")
        await grant_allowed_user(session, telegram_user_id=810002, role="teacher")
        g1 = await create_group(session, teacher_id=t1.id, name="G1", category="DTM")
        g2 = await create_group(session, teacher_id=t2.id, name="G2", category="Maktab")
        e1 = await create_exam(
            session,
            teacher_id=t1.id,
            title="Imtihon 1",
            group_id=g1.id,
            group_name=g1.name,
            sections_json=[{"type": "mcq_4", "start": 1, "end": 5}],
            answer_key_json={"closed": {"1": "A", "2": "B", "3": "C", "4": "D", "5": "A"}, "open": {}},
        )
        s1 = await create_submission(
            session,
            exam_id=e1.id,
            student_name="Aliyev Vali",
            raw_ocr_name="Aliyev Vali",
            score=4.0,
            total=5.0,
            answers_json={"closed": {"1": "A", "2": "B", "3": "C", "4": "D", "5": "B"}, "open": {}, "wrong": ["5"]},
        )
        await session.commit()

    monkeypatch.setattr(settings, "DEV_MODE", False)
    monkeypatch.setattr(settings, "TELEGRAM_BOT_TOKEN", "987654:MINIAPP_TEST_TOKEN")
    monkeypatch.setattr(settings, "ADMIN_IDS", "5582178765")

    client = TestClient(fastapi_app)

    # Missing initData -> 401
    assert client.get("/api/webapp/me").status_code == 401
    # Forged hash -> 401
    assert client.get(
        "/api/webapp/me", headers={"X-Telegram-Init-Data": "user=%7B%22id%22%3A810001%7D&hash=bad"}
    ).status_code == 401
    # Stranger -> 403
    stranger_hdr = {"X-Telegram-Init-Data": _build_init_data(999888, settings.TELEGRAM_BOT_TOKEN)}
    assert client.get("/api/webapp/me", headers=stranger_hdr).status_code == 403

    t1_hdr = {"X-Telegram-Init-Data": _build_init_data(810001, settings.TELEGRAM_BOT_TOKEN)}
    t2_hdr = {"X-Telegram-Init-Data": _build_init_data(810002, settings.TELEGRAM_BOT_TOKEN)}

    # Teacher 1 sees only G1 and Imtihon 1
    r_groups = client.get("/api/webapp/groups", headers=t1_hdr)
    assert r_groups.status_code == 200
    assert [g["name"] for g in r_groups.json()["groups"]] == ["G1"]

    r_exams = client.get("/api/webapp/exams", headers=t1_hdr)
    assert r_exams.status_code == 200
    assert [e["title"] for e in r_exams.json()["exams"]] == ["Imtihon 1"]

    # Teacher 2 cannot access Teacher 1's exam results, Excel, PATCH, or DELETE
    assert client.get(f"/api/webapp/exams/{e1.id}/results", headers=t2_hdr).status_code == 403
    assert client.get(f"/api/webapp/exams/{e1.id}/export.xlsx", headers=t2_hdr).status_code == 403
    assert client.patch(
        f"/api/submissions/{s1.id}", json={"student_name": "Hacked"}, headers=t2_hdr
    ).status_code == 403
    assert client.delete(f"/api/submissions/{s1.id}", headers=t2_hdr).status_code == 403


@pytest.mark.asyncio
async def test_miniapp_full_results_rasch_edit_and_excel_export(miniapp_db, monkeypatch):
    sections = [
        {"type": "mcq_4", "start": 1, "end": 32},
        {"type": "mcq_6", "start": 33, "end": 35},
        {"type": "open_ab", "start": 36, "end": 45},
    ]
    closed_k = {str(i): "A" for i in range(1, 36)}
    open_k = {f"{q}{p}": "5" for q in range(36, 46) for p in ("a", "b")}
    key_v1 = {"closed": closed_k, "open": open_k}
    key_v2 = {"closed": {str(i): "B" for i in range(1, 36)}, "open": open_k}

    async with miniapp_db() as session:
        t1 = await create_teacher(session, telegram_id=820001, full_name="Rasch Ustoz")
        await grant_allowed_user(session, telegram_user_id=820001, role="teacher")
        e_rasch = await create_exam(
            session,
            teacher_id=t1.id,
            title="MS 45 MiniApp",
            sections_json=sections,
            answer_key_json=key_v1,
            variants_json={"1": key_v1, "2": key_v2},
        )
        sub = await create_submission(
            session,
            exam_id=e_rasch.id,
            student_name="Qodirova Malika",
            raw_ocr_name="Qodirova Malika",
            variant="1",
            score=53.0,
            total=55.0,
            answers_json={
                "closed": {**closed_k, "1": "B", "2": "C"},
                "open": open_k,
                "wrong": ["1", "2"],
            },
        )
        await session.commit()

    monkeypatch.setattr(settings, "DEV_MODE", False)
    monkeypatch.setattr(settings, "TELEGRAM_BOT_TOKEN", "987654:MINIAPP_TEST_TOKEN")
    monkeypatch.setattr(settings, "ADMIN_IDS", "5582178765")

    hdr = {"X-Telegram-Init-Data": _build_init_data(820001, settings.TELEGRAM_BOT_TOKEN)}
    client = TestClient(fastapi_app)

    # Create a new group via Mini App API
    r_grp = client.post(
        "/api/webapp/groups",
        json={"name": "MS-2026", "category": "Milliy Sertifikat", "roster": ["Qodirova Malika"]},
        headers=hdr,
    )
    assert r_grp.status_code == 201
    assert r_grp.json()["name"] == "MS-2026"

    # Fetch full Rasch results
    r_res = client.get(f"/api/webapp/exams/{e_rasch.id}/results", headers=hdr)
    assert r_res.status_code == 200
    payload = r_res.json()
    assert payload["exam"]["is_rasch"] is True
    assert len(payload["submissions"]) == 1
    row = payload["submissions"][0]
    assert row["student_name"] == "Qodirova Malika"
    assert "t_score" in row and "grade" in row
    assert row["wrong_questions"] == ["1", "2"]

    # Edit name + fix question 1 answer via PATCH
    r_patch = client.patch(
        f"/api/submissions/{sub.id}",
        json={"student_name": "Qodirova Malika A.", "question_updates": {"1": "A"}},
        headers=hdr,
    )
    assert r_patch.status_code == 200
    patched = r_patch.json()
    assert patched["student_name"] == "Qodirova Malika A."
    assert patched["score"] == 54.0
    assert patched["wrong_questions"] == ["2"]

    # Export Excel (.xlsx) directly
    r_xlsx = client.get(f"/api/webapp/exams/{e_rasch.id}/export.xlsx", headers=hdr)
    assert r_xlsx.status_code == 200
    wb = openpyxl.load_workbook(io.BytesIO(r_xlsx.content))
    assert wb.sheetnames == ["Natijalar", "Savollar tahlili"]
    assert wb["Natijalar"].cell(2, 2).value == "Qodirova Malika A."
    assert wb["Natijalar"].cell(2, 4).value == 54

    # Delete submission
    r_del = client.delete(f"/api/submissions/{sub.id}", headers=hdr)
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] is True


@pytest.mark.asyncio
async def test_bot_app_command_returns_webapp_keyboard(monkeypatch):
    monkeypatch.setattr(settings, "WEBAPP_URL", "https://titul.example.com")
    msg = SimpleNamespace(
        chat=Chat(id=123, type="private"),
        from_user=User(id=123, is_bot=False, first_name="Ustoz"),
        answer=AsyncMock(),
    )
    await exam_handlers.cmd_mini_app(msg)
    msg.answer.assert_awaited_once()
    kwargs = msg.answer.call_args.kwargs
    kb = kwargs["reply_markup"]
    urls = [btn.web_app.url for row in kb.inline_keyboard for btn in row if btn.web_app]
    assert "https://titul.example.com/scanner" in urls
    assert "https://titul.example.com/scanner?tab=results" in urls
