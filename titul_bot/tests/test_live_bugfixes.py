"""Regression tests for the 5 live-testing bug fixes in titul_bot:

1. Bracket-aware answer-key parser preserving semicolon intervals ([1; 3), (0; 5], [-1; 4)).
2. Direct text-only Variant 1/2 key entry flow (no intermediate master-key scan menu).
3. Strict ArUco guard: external BMB sheets (including 4 plain black corner squares) never
   trigger ArUco template circle overlays — even after variant toggle or rename.
4. Polite 429/503/empty-JSON exponential backoff (2s -> 5s -> 10s) and refusing to save
   fake ``0/55 Noma'lum`` submissions when external Vision OCR extracts 0 answers or fails.
5. 3-region high-resolution split Vision OCR (Header + Left/Right MCQ + Open) for external
   BMB sheets merged cleanly and graded with SymPy interval equivalence.
"""

from __future__ import annotations

import asyncio
import os
import sys

import cv2
import httpx
import numpy as np
from aiogram.methods import EditMessageText, SendDocument, SendMessage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.config import settings  # noqa: E402
from app.db.repository import (  # noqa: E402
    create_exam,
    create_teacher,
    get_exam,
    get_submissions_by_exam,
    get_teacher,
)
from app.db.session import async_session_factory, engine, init_db  # noqa: E402
from app.services.answer_key_parser import (  # noqa: E402
    parse_answer_key_text,
    parse_multi_variant_key_text,
)
from app.services.math_grader import are_math_equivalent, grade_submission  # noqa: E402
from app.services.ocr_service import (  # noqa: E402
    MockOCRProvider,
    OpenAICompatibleVisionOCR,
    full_sheet_to_grader_inputs,
)
from app.services.omr_engine import (  # noqa: E402
    H_PX,
    W_PX,
    SheetDetectionError,
    crop_external_bmb_regions,
    is_aruco_sheet_present,
    read_image,
    warp_sheet,
)
from app.services.sheet_generator import MARKER_CENTERS, MARKER_SIZE_PX, generate_exam_sheet  # noqa: E402
from tests.test_bot_handlers import BotHarness  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Semicolon interval bug in answer-key parser
# ---------------------------------------------------------------------------


def test_answer_key_parser_preserves_semicolon_intervals_and_formats():
    """Semicolons and spaces inside (), [], [), (], {} are never treated as separators."""
    newline_input = (
        "1A 2B 3C\n"
        "36a: 0,5\n"
        "38b: [1; 3)\n"
        "41b: (0; 5]\n"
        "42a: [-1; 4)\n"
        "43b: {2; -3}\n"
        "44a: (-oo; 1) U [3; +oo)"
    )
    parsed = parse_answer_key_text(newline_input)
    assert parsed["closed"] == {"1": "A", "2": "B", "3": "C"}
    assert parsed["open"]["36a"] == "0,5"
    assert parsed["open"]["38b"] == "[1; 3)"
    assert parsed["open"]["41b"] == "(0; 5]"
    assert parsed["open"]["42a"] == "[-1; 4)"
    assert parsed["open"]["43b"] == "{2; -3}"
    assert parsed["open"]["44a"] == "(-oo; 1) U [3; +oo)"

    # Space-separated and top-level semicolon-separated pairs on one line
    one_line = "1:A 2:B 3:C 38b: (2; 7]; 41b: [-1; 4); 45a: 2√2"
    parsed2 = parse_answer_key_text(one_line)
    assert parsed2["closed"] == {"1": "A", "2": "B", "3": "C"}
    assert parsed2["open"]["38b"] == "(2; 7]"
    assert parsed2["open"]["41b"] == "[-1; 4)"
    assert parsed2["open"]["45a"] == "2√2"

    # Multi-variant paste preserves intervals per variant
    mv = parse_multi_variant_key_text(
        "V1:\n1:A 2:B\n38b: [1; 3)\n41b: (0; 5]\n\n"
        "V2:\n1:C 2:D\n38b: (2; 7]\n41b: [-1; 4)"
    )
    assert mv is not None
    assert mv["1"]["open"]["38b"] == "[1; 3)"
    assert mv["1"]["open"]["41b"] == "(0; 5]"
    assert mv["2"]["open"]["38b"] == "(2; 7]"
    assert mv["2"]["open"]["41b"] == "[-1; 4)"

    # SymPy interval equivalence works end-to-end on parsed intervals
    assert are_math_equivalent("[1; 3)", mv["1"]["open"]["38b"]) is True
    assert are_math_equivalent("(0; 5]", mv["1"]["open"]["41b"]) is True
    assert are_math_equivalent("[-1; 4)", mv["2"]["open"]["41b"]) is True


# ---------------------------------------------------------------------------
# 2. Direct text-only Variant key entry flow (no master-key scan menu)
# ---------------------------------------------------------------------------


def test_direct_text_only_variant_key_entry_flow():
    """Tapping Variant 1/2 key setup immediately prompts for text (no scan menu)."""
    from app.bot import keyboards as kb_mod

    assert not hasattr(kb_mod, "variant_key_method_keyboard")

    async def _run():
        await init_db()
        h = BotHarness(user_id=996001, full_name="Direct Text Teacher")
        try:
            async with async_session_factory() as session:
                teacher = await get_teacher(session, telegram_id=996001)
                if teacher is None:
                    teacher = await create_teacher(
                        session, telegram_id=996001, full_name="Direct Text Teacher"
                    )
                exam = await create_exam(
                    session,
                    teacher_id=teacher.id,
                    title="Direct Variant Test",
                    group_name="DV-1",
                    answer_key_json={"closed": {"1": "A"}, "open": {}},
                )
                await session.commit()
                exam_id = exam.id

            # Tap Variant 2 edit -> immediately asks for text (no intermediate keyboard)
            calls = await h.tap(f"variant:edit:{exam_id}:2")
            prompt = next(c for c in calls if isinstance(c, SendMessage))
            assert "Variant 2" in prompt.text
            assert "matn" in prompt.text.lower()
            assert "Kalit varaq skaner" not in prompt.text

            # Paste V2 key containing semicolon intervals directly
            save_calls = await h.send_text("1:C 2:D\n38b: (2; 7]\n41b: [-1; 4)")
            assert any(
                isinstance(c, SendMessage) and "Kalit saqlandi (Variant 2)" in c.text
                for c in save_calls
            )

            async with async_session_factory() as session:
                refreshed = await get_exam(session, exam_id=exam_id)
                assert refreshed is not None
                v2 = refreshed.get_answer_key("2")
                assert v2["closed"] == {"1": "C", "2": "D"}
                assert v2["open"]["38b"] == "(2; 7]"
                assert v2["open"]["41b"] == "[-1; 4)"
        finally:
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. External BMB sheet with 4 plain black corner squares never gets ArUco circles
# ---------------------------------------------------------------------------


def _make_bmb_sheet_with_black_corner_squares(h: int = 1600, w: int = 1120) -> np.ndarray:
    """Create a synthetic external BMB sheet with 4 solid plain black corner squares."""
    img = np.full((h, w, 3), 250, dtype=np.uint8)
    sq = 36
    margin = 48
    for cx, cy in (
        (margin, margin),
        (w - margin, margin),
        (w - margin, h - margin),
        (margin, h - margin),
    ):
        cv2.rectangle(img, (cx - sq // 2, cy - sq // 2), (cx + sq // 2, cy + sq // 2), (0, 0, 0), -1)
    cv2.putText(img, "BMB TITUL VARAQ  Variant: 1", (140, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 2)
    return img


def test_external_bmb_with_plain_black_squares_never_draws_aruco_circles(tmp_path, monkeypatch):
    """Plain black corner squares never trigger ArUco OMR or template circle overlays."""
    from app.bot.handlers import scan as scan_mod

    bmb = _make_bmb_sheet_with_black_corner_squares()
    assert is_aruco_sheet_present(bmb) is False
    try:
        warp_sheet(bmb)
        assert False, "warp_sheet must reject plain black corner squares"
    except SheetDetectionError:
        pass

    sections = [{"type": "mcq_4", "start": 1, "end": 5}]
    tm = generate_exam_sheet(
        601, "BMB No Circles", "11-A", sections, str(tmp_path / "ref.pdf")
    )

    class _BMBProvider(MockOCRProvider):
        async def extract_full_sheet(self, image_bytes, sections, answer_key):
            return {
                "student_name": "Karimov Ali",
                "name_confidence": 0.96,
                "variant": "1",
                "variant_confidence": 0.95,
                "closed_answers": {
                    "1": {"selected": "A", "confidence": 0.95},
                    "2": {"selected": "B", "confidence": 0.95},
                    "3": {"selected": "C", "confidence": 0.95},
                    "4": {"selected": "D", "confidence": 0.95},
                    "5": {"selected": "A", "confidence": 0.95},
                },
                "open_answers": {},
            }

    async def _run():
        await init_db()
        h = BotHarness(user_id=996002, full_name="BMB Teacher")
        try:
            async with async_session_factory() as session:
                teacher = await get_teacher(session, telegram_id=996002)
                if teacher is None:
                    teacher = await create_teacher(
                        session, telegram_id=996002, full_name="BMB Teacher"
                    )
                exam = await create_exam(
                    session,
                    teacher_id=teacher.id,
                    title="BMB Exam",
                    group_name="11-A",
                    closed_count=5,
                    open_count=0,
                    sections_json=sections,
                    variants_json={
                        "1": {"closed": {"1": "A", "2": "B", "3": "C", "4": "D", "5": "A"}, "open": {}},
                        "2": {"closed": {"1": "D", "2": "C", "3": "B", "4": "A", "5": "D"}, "open": {}},
                    },
                    template_map_json=tm,  # Exam HAS a template_map, but sheet is external BMB!
                )
                await session.commit()
                exam_id = exam.id

            monkeypatch.setattr(scan_mod, "get_ocr_provider", lambda: _BMBProvider())
            await h.tap(f"dashboard:scan:{exam_id}")
            ok, buf = cv2.imencode(".jpg", bmb)
            assert ok

            calls = await h.send_photo(buf.tobytes())
            doc = next(c for c in calls if isinstance(c, SendDocument))
            assert "5/5" in doc.caption

            # Inspect annotated JPG: top banner + non-overlapping footer below original sheet,
            # and ZERO bright green/red/amber ArUco template circles drawn inside the white body!
            ann_bytes = (
                doc.document.data
                if hasattr(doc.document, "data")
                else h.session.cloud_files[doc.document]
            )
            ann = cv2.imdecode(np.frombuffer(ann_bytes, np.uint8), cv2.IMREAD_COLOR)
            assert ann is not None
            assert ann.shape[0] > bmb.shape[0]  # non-overlapping footer appended below sheet
            body = ann[250 : bmb.shape[0] - 100, 100 : bmb.shape[1] - 100]
            # Every pixel in blank white body remains near-neutral gray/white (no green/orange/red rings)
            channel_spread = body.max(axis=2).astype(int) - body.min(axis=2).astype(int)
            assert int((channel_spread > 40).sum()) == 0

            # Also verify after 1-tap Variant toggle, ArUco circles STILL are NOT drawn!
            sub_id = int(
                next(
                    b.callback_data
                    for row in doc.reply_markup.inline_keyboard
                    for b in row
                    if b.callback_data and b.callback_data.startswith("sub:variant:")
                ).split(":")[2]
            )
            calls2 = await h.tap(f"sub:variant:{sub_id}")
            doc2 = next(c for c in calls2 if isinstance(c, SendDocument))
            ann2_bytes = (
                doc2.document.data
                if hasattr(doc2.document, "data")
                else h.session.cloud_files[doc2.document]
            )
            ann2 = cv2.imdecode(np.frombuffer(ann2_bytes, np.uint8), cv2.IMREAD_COLOR)
            assert ann2 is not None
            body2 = ann2[250 : bmb.shape[0] - 100, 100 : bmb.shape[1] - 100]
            spread2 = body2.max(axis=2).astype(int) - body2.min(axis=2).astype(int)
            assert int((spread2 > 40).sum()) == 0
        finally:
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. 429/503/empty-JSON exponential backoff & never saving fake 0/55 Noma'lum
# ---------------------------------------------------------------------------


def test_ocr_429_503_and_empty_json_retry_with_exponential_backoff(monkeypatch):
    """Single-endpoint Vision OCR retries 429 -> 503 -> empty JSON with 2s/5s/10s backoff."""
    sleep_delays: list[float] = []

    async def _fake_sleep(delay: float):
        sleep_delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", _fake_sleep)

    attempt_num = 0

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload
            self.request = httpx.Request("POST", "https://free.vision/v1/chat/completions")

        def raise_for_status(self):
            if self.status_code >= 400:
                raise httpx.HTTPStatusError(
                    f"HTTP {self.status_code}",
                    request=self.request,
                    response=httpx.Response(self.status_code, request=self.request),
                )

        def json(self):
            return self._payload

    async def _fake_post(self, url, headers=None, json=None):
        nonlocal attempt_num
        attempt_num += 1
        if attempt_num == 1:
            return _FakeResp(429, {"error": "rate_limit"})
        if attempt_num == 2:
            return _FakeResp(503, {"error": "unavailable"})
        if attempt_num == 3:
            return _FakeResp(200, {"choices": [{"message": {"content": "{}"}}]})
        return _FakeResp(
            200,
            {"choices": [{"message": {"content": '{"student_name": "Recovered Ali", "name_confidence": 0.91}'}}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)
    provider = OpenAICompatibleVisionOCR(
        api_base_url="https://free.vision/v1",
        api_key="key",
        model="m",
        fallback_base_url="",
        fallback_api_key="",
        fallback_model="",
    )
    res = asyncio.run(provider.extract_name_and_open_answers(b"fake_png", None, []))
    assert res["student_name"] == "Recovered Ali"
    assert attempt_num == 4
    assert sleep_delays == [2.0, 5.0, 10.0]


def test_external_ocr_failure_refuses_to_save_fake_zero_submission(monkeypatch):
    """When external Vision OCR returns 0 answers or raises 429, no fake 0/N Noma'lum is saved."""
    from app.bot.handlers import scan as scan_mod

    bmb = _make_bmb_sheet_with_black_corner_squares()
    ok, buf = cv2.imencode(".jpg", bmb)
    assert ok

    async def _run():
        await init_db()
        h = BotHarness(user_id=996003, full_name="RateLimit Teacher")
        try:
            async with async_session_factory() as session:
                teacher = await get_teacher(session, telegram_id=996003)
                if teacher is None:
                    teacher = await create_teacher(
                        session, telegram_id=996003, full_name="RateLimit Teacher"
                    )
                exam = await create_exam(
                    session,
                    teacher_id=teacher.id,
                    title="Zero Guard Exam",
                    group_name="ZG-1",
                    closed_count=5,
                    open_count=0,
                    sections_json=[{"type": "mcq_4", "start": 1, "end": 5}],
                    answer_key_json={"closed": {str(i): "A" for i in range(1, 6)}, "open": {}},
                )
                await session.commit()
                exam_id = exam.id

            await h.tap(f"dashboard:scan:{exam_id}")

            # Case 1: Vision OCR returns empty extracted answers (rate-limited blank JSON)
            class _EmptyResultProvider(MockOCRProvider):
                async def extract_full_sheet(self, image_bytes, sections, answer_key):
                    return {
                        "student_name": "",
                        "name_confidence": 0.0,
                        "variant": None,
                        "closed_answers": {
                            str(i): {"selected": None, "confidence": 0.0}
                            for i in range(1, 6)
                        },
                        "open_answers": {},
                    }

            monkeypatch.setattr(scan_mod, "get_ocr_provider", lambda: _EmptyResultProvider())
            calls1 = await h.send_photo(buf.tobytes())
            assert not any(isinstance(c, SendDocument) for c in calls1)
            assert any(
                isinstance(c, SendMessage)
                and "AI vaqtincha javob bermadi" in c.text
                and "qayta yuboring" in c.text
                for c in calls1
            )

            # Case 2: Vision OCR raises RuntimeError after 429 retries exhausted
            class _Failing429Provider(MockOCRProvider):
                async def extract_full_sheet(self, image_bytes, sections, answer_key):
                    raise RuntimeError("Vision OCR xatosi (HTTP 429)")

            monkeypatch.setattr(scan_mod, "get_ocr_provider", lambda: _Failing429Provider())
            calls2 = await h.send_photo(buf.tobytes())
            assert not any(isinstance(c, SendDocument) for c in calls2)
            assert any(
                isinstance(c, SendMessage)
                and "AI vaqtincha javob bermadi" in c.text
                for c in calls2
            )

            # Verify ZERO fake 0/N Noma'lum rows were persisted to DB
            async with async_session_factory() as session:
                subs = await get_submissions_by_exam(session, exam_id=exam_id)
                assert subs == []
        finally:
            await h.close()
            await engine.dispose()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. External BMB 3-Region High-Resolution Split OCR
# ---------------------------------------------------------------------------


def test_external_bmb_3_region_split_ocr_and_sympy_grading(monkeypatch):
    """Full-page external BMB image splits into Header, Left+Right MCQ, and Open crops."""
    bmb = _make_bmb_sheet_with_black_corner_squares(h=1600, w=1120)
    regions = crop_external_bmb_regions(bmb)
    assert set(regions.keys()) == {"header", "mcq_left", "mcq_right", "open"}
    for name, data in regions.items():
        assert data[:3] == b"\xff\xd8\xff", f"{name} is not valid JPEG"
        im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        assert im is not None and im.shape[0] > 100 and im.shape[1] > 100

    # Verify Left + Right MCQ halves overlap horizontally (~54% + 54% > 100% of width)
    left_im = cv2.imdecode(np.frombuffer(regions["mcq_left"], np.uint8), cv2.IMREAD_COLOR)
    right_im = cv2.imdecode(np.frombuffer(regions["mcq_right"], np.uint8), cv2.IMREAD_COLOR)
    assert left_im.shape[1] + right_im.shape[1] > bmb.shape[1]

    # End-to-end 3-pass split extraction via OpenAICompatibleVisionOCR
    provider = OpenAICompatibleVisionOCR(
        api_base_url="https://test.vision/v1",
        api_key="k",
        model="m",
        fallback_base_url="",
        fallback_api_key="",
        fallback_model="",
    )
    single_calls: list[str] = []
    multi_calls: list[int] = []

    async def _fake_single(image_b64, prompt, fallback, *, mime_type="image/png", max_tokens=512):
        single_calls.append(prompt)
        if "top header" in prompt.lower():
            return {
                "student_name": "Valiyev Bobur",
                "name_confidence": 0.96,
                "variant": "2",
                "variant_confidence": 0.94,
            }
        # Open-ended pass
        return {
            "open_answers": {
                "38b": {"value": "[1; 3)", "confidence": 0.92},
                "41b": {"value": "(0; 5]", "confidence": 0.91},
            }
        }

    async def _fake_multi(images_b64, prompt, fallback, max_tokens=4096):
        multi_calls.append(len(images_b64))
        return {
            "closed_answers": {
                "1": {"selected": "A", "confidence": 0.95},
                "2": {"selected": "B", "confidence": 0.95},
                "3": {"selected": "C", "confidence": 0.95},
            }
        }

    provider._vision_json = _fake_single  # type: ignore[method-assign]
    provider._vision_json_multi = _fake_multi  # type: ignore[method-assign]

    ok, buf = cv2.imencode(".jpg", bmb)
    assert ok
    sections = [
        {"type": "mcq_4", "start": 1, "end": 3},
        {"type": "open_ab", "start": 38, "end": 38},
    ]
    ak = {
        "closed": {"1": "A", "2": "B", "3": "C"},
        "open": {"38b": "[1; 3)", "41b": "(0; 5]"},
    }
    full = asyncio.run(provider.extract_full_sheet(buf.tobytes(), sections, ak))
    # 2 single calls (header + open) + 1 multi-image call (mcq_left + mcq_right = 2 images)
    assert len(single_calls) == 2
    assert multi_calls == [2]
    assert full["student_name"] == "Valiyev Bobur"
    assert full["variant"] == "2"
    assert full["open_answers"]["38b"]["value"] == "[1; 3)"
    assert full["open_answers"]["41b"]["value"] == "(0; 5]"

    closed_res, open_res = full_sheet_to_grader_inputs(full)
    graded = grade_submission(closed_res, open_res, ak)
    assert graded["score"] == 5.0
    assert graded["total"] == 5.0
    assert graded["percentage"] == 100.0


# ---------------------------------------------------------------------------
# 6. Compact Flat Closed JSON + max_tokens + Truncated JSON Salvage
# ---------------------------------------------------------------------------


def test_parse_json_safe_salvages_truncated_flat_and_nested_json():
    """Truncated Vision JSON salvages complete pairs/objects instead of returning {}."""
    from app.services.ocr_service import _parse_json_safe

    # Truncated flat closed MCQ response (e.g. cut off mid-item 5)
    trunc_flat = '{"1":"D","2":"A","3":"B","4":"","5":"C'
    assert _parse_json_safe(trunc_flat, {}) == {
        "1": "D",
        "2": "A",
        "3": "B",
        "4": "",
    }

    # Truncated flat JSON containing LaTeX braces inside a value
    trunc_latex_flat = '{"36a":"\\sqrt{2}","36b":"5'
    assert _parse_json_safe(trunc_latex_flat, {}) == {"36a": "\\sqrt{2}"}

    # Truncated nested closed_answers (exact live log failure shape)
    trunc_nested_closed = (
        '{"closed_answers":{"1":{"selected":"D","confidence":0.99},'
        '"2":{"selected":"A","confidence":0.99},"3":{"selected":"B","confid'
    )
    assert _parse_json_safe(trunc_nested_closed, {}) == {
        "closed_answers": {
            "1": {"selected": "D", "confidence": 0.99},
            "2": {"selected": "A", "confidence": 0.99},
        }
    }

    # Truncated nested open_answers with braces inside math strings
    trunc_nested_open = (
        '{"open_answers":{"36a":{"value":"\\sqrt{2}","confidence":0.95},'
        '"36b":{"value":"{2; -3}","confidence":0.90},"37a":{"value":"1/2'
    )
    assert _parse_json_safe(trunc_nested_open, {}) == {
        "open_answers": {
            "36a": {"value": "\\sqrt{2}", "confidence": 0.95},
            "36b": {"value": "{2; -3}", "confidence": 0.90},
        }
    }

    # Non-JSON garbage still returns fallback
    assert _parse_json_safe("not json {{{", {"fallback": True}) == {"fallback": True}


def test_external_bmb_split_compact_flat_closed_json_and_token_limits(monkeypatch):
    """extract_external_bmb_split requests compact flat JSON, uses 4096/256 max_tokens,
    and parses both flat {"1":"A"} and nested {"closed_answers":{...}} payloads."""
    bmb = _make_bmb_sheet_with_black_corner_squares(h=1600, w=1120)
    ok, buf = cv2.imencode(".jpg", bmb)
    assert ok

    provider = OpenAICompatibleVisionOCR(
        api_base_url="https://test.vision/v1",
        api_key="k",
        model="m",
        fallback_base_url="",
        fallback_api_key="",
        fallback_model="",
    )

    recorded_max_tokens: dict[str, int] = {}
    recorded_prompts: dict[str, str] = {}

    async def _fake_single(image_b64, prompt, fallback, *, mime_type="image/png", max_tokens=512):
        if "top header" in prompt.lower():
            recorded_max_tokens["header"] = max_tokens
            return {
                "student_name": "Rustamova Aziza",
                "name_confidence": 0.95,
                "variant": "2",
                "variant_confidence": 0.92,
            }
        recorded_max_tokens["open"] = max_tokens
        return {"open_answers": {"36a": {"value": "1/2", "confidence": 0.93}}}

    async def _fake_multi(images_b64, prompt, fallback, max_tokens=4096):
        recorded_max_tokens["closed"] = max_tokens
        recorded_prompts["closed"] = prompt
        # Return ultra-compact flat JSON with blank "" on Q4
        return {
            **{str(i): ("D" if i % 2 else "A") for i in range(1, 36)},
            "4": "",
        }

    provider._vision_json = _fake_single  # type: ignore[method-assign]
    provider._vision_json_multi = _fake_multi  # type: ignore[method-assign]

    sections = [
        {"type": "mcq_4", "start": 1, "end": 35},
        {"type": "open_ab", "start": 36, "end": 36},
    ]
    ak = {
        "closed": {str(i): ("D" if i % 2 else "A") for i in range(1, 36)},
        "open": {"36a": "0.5", "36b": "3"},
    }
    res = asyncio.run(provider.extract_full_sheet(buf.tobytes(), sections, ak))

    assert recorded_max_tokens["header"] == 256
    assert recorded_max_tokens["closed"] == 4096
    assert recorded_max_tokens["open"] == 4096
    assert '{"1":"A","2":"B",...,"35":"D"}' in recorded_prompts["closed"]

    assert res["closed_answers"]["1"]["selected"] == "D"
    assert res["closed_answers"]["2"]["selected"] == "A"
    assert res["closed_answers"]["4"]["selected"] is None
    assert res["closed_answers"]["4"]["confidence"] == 0.0
    assert res["closed_answers"]["35"]["selected"] == "D"
    assert res["open_answers"]["36a"]["value"] == "1/2"


# ---------------------------------------------------------------------------
# 7. Open-Answer Cross-Variant Auto-Matching
# ---------------------------------------------------------------------------


def test_cross_check_variant_scores_includes_open_answers_and_auto_switches(monkeypatch):
    """When Header OCR fails (or is low-conf) on V2, 18/20 open-answer match via
    SymPy equivalence automatically switches the sheet to Variant 2."""
    from app.bot.handlers import scan as scan_mod
    from app.services.omr_engine import cross_check_variant_scores

    open_labels = [f"{q}{part}" for q in range(36, 46) for part in ("a", "b")]  # 20 labels
    v1_key = {
        "closed": {str(i): "A" for i in range(1, 36)},
        "open": {lbl: str(100 + idx) for idx, lbl in enumerate(open_labels)},
    }
    v2_key = {
        "closed": {str(i): "B" for i in range(1, 36)},
        "open": {
            lbl: (
                "[1; 3)" if idx == 0
                else "{2; -3}" if idx == 1
                else "0.5" if idx == 2
                else "2√2" if idx == 3
                else str(200 + idx)
            )
            for idx, lbl in enumerate(open_labels)
        },
    }
    variants_map = {"1": v1_key, "2": v2_key}

    # Closed answers missing/empty, 18/20 open answers match V2 (with equivalent math forms)
    closed_result = {
        "answers": {str(i): {"selected": None, "state": "blank"} for i in range(1, 36)},
        "anomalies": [],
    }
    student_open = {
        "open_answers": {
            open_labels[0]: {"value": "[1; 6/2)", "confidence": 0.95},
            open_labels[1]: {"value": "{-3; 2}", "confidence": 0.95},
            open_labels[2]: {"value": "1/2", "confidence": 0.95},
            open_labels[3]: {"value": "√8", "confidence": 0.95},
            **{
                open_labels[idx]: {"value": str(200 + idx), "confidence": 0.95}
                for idx in range(4, 18)
            },
            open_labels[18]: {"value": "", "confidence": 0.0},
            open_labels[19]: {"value": "999", "confidence": 0.80},
        }
    }

    # Case A: Header OCR failed (detected_variant=None) -> auto_matched to V2 (18/55 vs 0/55)
    xcheck = cross_check_variant_scores(
        closed_result, variants_map, open_result=student_open, detected_variant=None
    )
    assert xcheck["selected_variant"] == "2"
    assert xcheck["variant_source"] == "auto_matched"
    assert xcheck["variant_undetected"] is False
    assert xcheck["scores"]["1"]["score"] == 0
    assert xcheck["scores"]["1"]["total"] == 55
    assert xcheck["scores"]["2"]["score"] == 18
    assert xcheck["scores"]["2"]["total"] == 55

    # Case B: End-to-end external BMB scan with failed header variant OCR grades as V2 (18/55)
    bmb = _make_bmb_sheet_with_black_corner_squares(h=1600, w=1120)
    ok, buf = cv2.imencode(".jpg", bmb)
    assert ok

    class _AzizaV2OpenProvider(MockOCRProvider):
        async def extract_full_sheet(self, image_bytes, sections, answer_key):
            return {
                "student_name": "Rustamova Aziza",
                "name_confidence": 0.95,
                "variant": None,  # Header OCR failed to read Variant
                "variant_confidence": 0.0,
                "closed_answers": {
                    str(i): {"selected": None, "confidence": 0.0}
                    for i in range(1, 36)
                },
                "open_answers": student_open["open_answers"],
            }

    async def _run():
        await init_db()
        h = BotHarness(user_id=996009, full_name="Open Variant Teacher")
        try:
            async with async_session_factory() as session:
                teacher = await get_teacher(session, telegram_id=996009)
                if teacher is None:
                    teacher = await create_teacher(
                        session, telegram_id=996009, full_name="Open Variant Teacher"
                    )
                exam = await create_exam(
                    session,
                    teacher_id=teacher.id,
                    title="Aziza Open V2 Exam",
                    group_name="AV-2",
                    closed_count=35,
                    open_count=20,
                    sections_json=[
                        {"type": "mcq_4", "start": 1, "end": 35},
                        {"type": "open_ab", "start": 36, "end": 45},
                    ],
                    variants_json=variants_map,
                )
                await session.commit()
                exam_id = exam.id

            monkeypatch.setattr(scan_mod, "get_ocr_provider", lambda: _AzizaV2OpenProvider())
            await h.tap(f"dashboard:scan:{exam_id}")
            calls = await h.send_photo(buf.tobytes())
            doc = next(c for c in calls if isinstance(c, SendDocument))
            assert "18/55" in doc.caption
            assert "📄 Variant: <b>2</b>" in doc.caption

            async with async_session_factory() as session:
                subs = await get_submissions_by_exam(session, exam_id=exam_id)
                assert len(subs) == 1
                assert subs[0].variant == "2"
                assert subs[0].score == 18.0
                assert subs[0].total == 55.0
        finally:
            await h.close()
            await engine.dispose()

    asyncio.run(_run())
