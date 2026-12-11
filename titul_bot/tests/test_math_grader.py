"""Phase 3 tests for the SymPy math equivalence grader (app/services/math_grader.py).

Covers:
  * equivalence of numbers, fractions, radicals, decimals, Uzbek comma
  * intervals, unordered sets, ordered pairs
  * algebraic expressions
  * negative / malformed / injection safety
  * grade_submission combining OMR closed output + MockOCR open output
"""

import pytest

from app.services.math_grader import (
    are_math_equivalent,
    grade_submission,
    normalize_math_str,
)
from app.services.roster_matcher import match_student_name


# ---------------------------------------------------------------------------
# normalize_math_str
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "inp,expected",
    [
        ("0,5", "0.5"),
        ("1,25", "1.25"),
        ("√8", "sqrt(8)"),
        ("2√2", "2*sqrt(2)"),
        ("x^2", "x**2"),
        ("−3/2", "-3/2"),
        ("π", "pi"),
        ("∞", "oo"),
        ("  1/2  ", "1/2"),
        ("", ""),
    ],
)
def test_normalize_math_str(inp, expected):
    assert normalize_math_str(inp) == expected


# ---------------------------------------------------------------------------
# are_math_equivalent — numbers / fractions / radicals
# ---------------------------------------------------------------------------

def test_half_equals_zero_point_five():
    assert are_math_equivalent("1/2", "0.5") is True


def test_uzbek_comma_equals_fraction():
    assert are_math_equivalent("0,5", "2/4") is True


def test_sqrt8_equals_2sqrt2():
    assert are_math_equivalent("√8", "2√2") is True


def test_negative_fraction_equals_decimal():
    assert are_math_equivalent("-3/2", "-1.5") is True


def test_different_values_not_equivalent():
    assert are_math_equivalent("1/3", "0.3") is False


def test_whole_numbers():
    assert are_math_equivalent("4", "4") is True
    assert are_math_equivalent("4", "5") is False


# ---------------------------------------------------------------------------
# are_math_equivalent — safety / security
# ---------------------------------------------------------------------------

def test_malformed_text_returns_false():
    assert are_math_equivalent("abc??", "1") is False
    assert are_math_equivalent("1", "abc??") is False


def test_injection_attempt_returns_false():
    payload = "__import__('os').system('echo pwn')"
    assert are_math_equivalent(payload, "1") is False
    assert are_math_equivalent("1", payload) is False


def test_none_and_empty_safe():
    assert are_math_equivalent(None, "1") is False
    assert are_math_equivalent("1", None) is False
    assert are_math_equivalent("", "1") is False
    assert are_math_equivalent("1", "") is False


# ---------------------------------------------------------------------------
# are_math_equivalent — intervals / sets / pairs / algebra
# ---------------------------------------------------------------------------

def test_interval_equivalent():
    assert are_math_equivalent("[1; 3)", "[1; 6/2)") is True


def test_interval_bracket_type_matters():
    assert are_math_equivalent("[1; 3)", "(1; 3)") is False


def test_interval_infinity():
    assert are_math_equivalent("(-oo; 2]", "(-oo; 2]") is True


def test_unordered_set_equivalent():
    assert are_math_equivalent("{2; -3}", "{-3; 2}") is True


def test_unordered_set_different_size():
    assert are_math_equivalent("{2; -3}", "{2; -3; 5}") is False


def test_ordered_pair_equivalent():
    assert are_math_equivalent("(2; -1)", "(2; -1)") is True


def test_ordered_pair_order_matters():
    assert are_math_equivalent("(2; -1)", "(-1; 2)") is False


def test_algebraic_equivalent():
    assert are_math_equivalent("x^2 - 1", "(x-1)(x+1)") is True


def test_algebraic_not_equivalent():
    assert are_math_equivalent("x^2 - 1", "x^2 + 1") is False


# ---------------------------------------------------------------------------
# grade_submission
# ---------------------------------------------------------------------------

def _closed_result():
    """OMR closed result: q1 filled correct, q2 filled wrong, q5 double_mark,
    q7 low_confidence, q9 blank."""
    return {
        "answers": {
            "1": {"state": "filled", "selected": "A", "confidence": 0.9, "fills": {"A": 0.9}},
            "2": {"state": "filled", "selected": "B", "confidence": 0.9, "fills": {"B": 0.9}},
            "5": {"state": "double_mark", "selected": None, "confidence": 0.5, "fills": {"A": 0.5, "B": 0.5}},
            "7": {"state": "low_confidence", "selected": "C", "confidence": 0.3, "fills": {"C": 0.3}},
            "9": {"state": "blank", "selected": None, "confidence": 0.0, "fills": {}},
        },
        "anomalies": [
            {"question": "5", "type": "double_mark"},
            {"question": "7", "type": "low_confidence"},
            {"question": "9", "type": "blank"},
        ],
    }


def _open_result():
    """MockOCR open result: q36a correct, q36b blank, q37 low-confidence correct."""
    return {
        "student_name": "Mock O'quvchi",
        "name_confidence": 0.99,
        "open_answers": {
            "36a": {"value": "1/2", "confidence": 0.9, "status": "filled"},
            "36b": {"value": "", "confidence": 0.0, "status": "blank"},
            "37": {"value": "√8", "confidence": 0.6, "status": "low_confidence"},
        },
    }


def test_grade_submission_milliy_sertifikat_subset():
    answer_key = {
        "closed": {"1": "A", "2": "A", "5": "A", "7": "C", "9": "B"},
        "open": {"36a": "0.5", "36b": "1/4", "37": "2√2"},
    }
    result = grade_submission(_closed_result(), _open_result(), answer_key)

    assert result["total"] == 8  # 5 closed + 3 open
    # q1 correct, q2 wrong (B!=A), q5 double_mark, q7 low_conf correct(C==C),
    # q9 blank, q36a correct, q36b blank, q37 low_conf correct(√8==2√2)
    assert result["score"] == 4.0  # q1, q7, q36a, q37
    assert result["percentage"] == 50.0  # 4/8 * 100

    pq = result["per_question"]
    assert pq["1"]["correct"] is True
    assert pq["1"]["status"] == "filled"
    assert pq["2"]["correct"] is False
    assert pq["5"]["status"] == "double_mark"
    assert pq["7"]["status"] == "low_confidence"
    assert pq["7"]["correct"] is True
    assert pq["9"]["status"] == "blank"
    assert pq["36a"]["correct"] is True
    assert pq["36b"]["status"] == "blank"
    assert pq["37"]["status"] == "low_confidence"
    assert pq["37"]["correct"] is True

    assert "2" in result["wrong_questions"]
    assert "5" in result["wrong_questions"]
    assert "9" in result["wrong_questions"]
    assert "36b" in result["wrong_questions"]

    # anomalies merged from OMR + OCR low-confidence
    anomaly_types = {a["type"] for a in result["anomalies"]}
    assert "double_mark" in anomaly_types
    assert "low_confidence" in anomaly_types
    assert "blank" in anomaly_types


def test_grade_submission_empty_key():
    result = grade_submission(_closed_result(), _open_result(), {})
    assert result["total"] == 0.0
    assert result["score"] == 0.0
    assert result["percentage"] == 0.0
    assert result["per_question"] == {}
    assert result["wrong_questions"] == []


def test_grade_submission_none_inputs():
    result = grade_submission(None, None, {})
    assert result["total"] == 0.0
    assert result["score"] == 0.0


# ---------------------------------------------------------------------------
# Uzbek math notation (Phase 6)
# ---------------------------------------------------------------------------


def test_uzbek_trig_and_log_equivalence():
    assert are_math_equivalent("tg(pi/4)", "1") is True
    assert are_math_equivalent("ctg(pi/4)", "1") is True
    assert are_math_equivalent("lg(100)", "2") is True
    assert are_math_equivalent("ln(e)", "1") is True
    assert are_math_equivalent("arctg(1)", "pi/4") is True
    assert are_math_equivalent("arcctg(1)", "pi/4") is True
    assert are_math_equivalent("lg(10^3)", "3") is True
    assert are_math_equivalent("tg(pi/3)", "√3") is True


# ---------------------------------------------------------------------------
# Fuzzy student roster matcher (Phase 6)
# ---------------------------------------------------------------------------


def test_roster_matcher_exact_and_fuzzy():
    roster = ["Karimov Alisher", "Valiyev Bobur", "G'aniyev O'ktam"]
    assert match_student_name("Karimov Alisher", roster) == "Karimov Alisher"
    assert match_student_name("Karimow Alishr", roster) == "Karimov Alisher"
    assert match_student_name("Gʻaniyev Oʻktam", roster) == "G'aniyev O'ktam"
    assert match_student_name("Ganiyev Oktam", roster) == "G'aniyev O'ktam"
    assert match_student_name("Bobur Valiyev", roster) == "Valiyev Bobur"


def test_roster_matcher_no_match_or_empty():
    roster = ["Karimov Alisher", "Valiyev Bobur"]
    assert match_student_name("Toshmatov Jasur", roster) == "Toshmatov Jasur"
    assert match_student_name("Mock O'quvchi", None) == "Mock O'quvchi"
    assert match_student_name("Mock O'quvchi", []) == "Mock O'quvchi"
    assert match_student_name("", roster) == ""


# ---------------------------------------------------------------------------
# Vision OCR fallback chain on 429 + code-fence stripping (Phase 9)
# ---------------------------------------------------------------------------


def test_vision_ocr_fallback_on_429(monkeypatch):
    import asyncio
    import httpx
    from app.services.ocr_service import OpenAICompatibleVisionOCR

    calls: list[str] = []

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload
            self.request = httpx.Request("POST", "https://example.test/v1/chat/completions")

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
        calls.append(url)
        if "primary.test" in url:
            return _FakeResp(429, {"error": "rate_limited"})
        return _FakeResp(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": '```json\n{"student_name": "Fallback Ali", "name_confidence": 0.94}\n```'
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)

    provider = OpenAICompatibleVisionOCR(
        api_base_url="https://primary.test/v1",
        api_key="pk",
        model="primary-model",
        fallback_base_url="https://fallback.test/v1",
        fallback_api_key="fk",
        fallback_model="fallback-model",
    )
    res = asyncio.run(provider.extract_name_and_open_answers(b"fake_png", None, []))
    assert res["student_name"] == "Fallback Ali"
    assert res["name_confidence"] == 0.94
    assert any("primary.test" in u for u in calls)
    assert any("fallback.test" in u for u in calls)
