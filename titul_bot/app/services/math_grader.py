"""Phase 3 — SymPy math equivalence grader for open-ended answers.

Safely compares student handwritten math answers (OCR'd text) against the
answer key using ``sympy`` symbolic parsing — never Python ``eval()``.

Supported answer shapes:
  * numbers / fractions / radicals / algebraic expressions
    (e.g. ``1/2`` == ``0.5`` == ``0,5`` == ``2/4``, ``√8`` == ``2√2``,
    ``x^2-1`` == ``(x-1)(x+1)``)
  * intervals: ``[1; 3)``, ``(-oo; 2]`` — bracket type + each endpoint
  * unordered solution sets: ``{2; -3}`` == ``{-3; 2}``
  * ordered coordinate pairs: ``(2; -1)``
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from sympy import E, simplify
from sympy.parsing.sympy_parser import (
    standard_transformations,
    implicit_multiplication_application,
    parse_expr,
)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

_UZBEK_DECIMAL_COMMA = re.compile(r"(\d),(\d)")
_TRIG_PAREN_PATTERN = re.compile(r"\b(arcctg|arctg|ctg|tg|ln)\s*\(")
_TRIG_SPACE_PATTERN = re.compile(r"\b(arcctg|arctg|ctg|tg)\s+([^\s+\-*/^(),;]+)")
_TRIG_MAP = {
    "arcctg": "acot",
    "arctg": "atan",
    "ctg": "cot",
    "tg": "tan",
    "ln": "log",
}


def _replace_lg_calls(s: str) -> str:
    """Replace ``lg(<expr>)`` with ``log(<expr>, 10)`` respecting nested parens."""
    pattern = re.compile(r"\blg\s*\(")
    while True:
        match = pattern.search(s)
        if not match:
            break
        start = match.start()
        open_idx = match.end() - 1
        depth = 0
        end_idx = -1
        for idx in range(open_idx, len(s)):
            if s[idx] == "(":
                depth += 1
            elif s[idx] == ")":
                depth -= 1
                if depth == 0:
                    end_idx = idx
                    break
        if end_idx == -1:
            break
        inner = s[open_idx + 1 : end_idx].strip()
        s = s[:start] + f"log({inner}, 10)" + s[end_idx + 1 :]
    return s


def normalize_math_str(expr: str) -> str:
    """Normalize Uzbek/student math handwriting into a SymPy-friendly string.

    Transformations:
      * ``0,5`` -> ``0.5``   (Uzbek decimal comma)
      * ``√8`` -> ``sqrt(8)``
      * ``2√2`` -> ``2*sqrt(2)``
      * ``^`` -> ``**``
      * Unicode minus ``−`` -> ``-``
      * ``π`` -> ``pi``, ``∞`` -> ``oo``
      * ``arcctg`` -> ``acot``, ``arctg`` -> ``atan``, ``ctg`` -> ``cot``, ``tg`` -> ``tan``
      * ``lg(x)`` -> ``log(x, 10)``, ``ln(x)`` -> ``log(x)``
      * trim whitespace
    """
    if not isinstance(expr, str):
        return ""
    s = expr.strip()
    if not s:
        return ""
    # Unicode minus -> ASCII hyphen-minus
    s = s.replace("−", "-")
    # Uzbek/Russian decimal comma -> dot (only between digits)
    s = _UZBEK_DECIMAL_COMMA.sub(r"\1.\2", s)
    # Pi / infinity
    s = s.replace("π", "pi").replace("∞", "oo")
    # Power operator
    s = s.replace("^", "**")
    # Uzbek/CIS trig & logarithm notation (check arcctg / ctg BEFORE tg)
    s = _TRIG_PAREN_PATTERN.sub(lambda m: f"{_TRIG_MAP[m.group(1)]}(", s)
    s = _TRIG_SPACE_PATTERN.sub(
        lambda m: f"{_TRIG_MAP[m.group(1)]}({m.group(2)})", s
    )
    s = _replace_lg_calls(s)
    # Square root: handle digit-before-root first so "2√2" -> "2*sqrt(2)"
    # is not consumed by the root-only pattern below.
    s = re.sub(r"(\d)\s*√\s*(\d+)", r"\1*sqrt(\2)", s)
    s = re.sub(r"√\s*(\d+)", r"sqrt(\1)", s)
    return s


# ---------------------------------------------------------------------------
# Safe symbolic parsing
# ---------------------------------------------------------------------------

_TRANSFORMS = standard_transformations + (implicit_multiplication_application,)
_MATH_LOCAL_DICT = {"e": E}


def _safe_parse(expr: str):
    """Parse a normalized math string into a SymPy expression.

    Returns ``(expr, None)`` on success or ``(None, error_message)`` on failure.
    Never raises.
    """
    try:
        parsed = parse_expr(
            expr,
            local_dict=_MATH_LOCAL_DICT,
            transformations=_TRANSFORMS,
            evaluate=False,
        )
        return parsed, None
    except Exception as exc:  # noqa: BLE001 - we intentionally swallow parse errors
        return None, str(exc)


# ---------------------------------------------------------------------------
# Structural shapes (intervals, sets, pairs)
# ---------------------------------------------------------------------------

_OPEN_BRACKETS = {"[", "("}
_CLOSE_BRACKETS = {"]", ")"}


def _parse_interval(s: str):
    """Return ``(open_bracket, close_bracket, start, end)`` or ``None``."""
    s = s.strip()
    if len(s) < 3 or s[0] not in _OPEN_BRACKETS or s[-1] not in _CLOSE_BRACKETS:
        return None
    inner = s[1:-1]
    parts = inner.split(";")
    if len(parts) != 2:
        return None
    return s[0], s[-1], parts[0].strip(), parts[1].strip()


def _parse_set(s: str):
    """Return list of elements for ``{a; b; c}`` or ``None``."""
    s = s.strip()
    if not (s.startswith("{") and s.endswith("}")):
        return None
    inner = s[1:-1].strip()
    if not inner:
        return []
    return [p.strip() for p in inner.split(";") if p.strip()]


def _parse_pair(s: str):
    """Return ``(first, second)`` for ``(a; b)`` or ``None``."""
    s = s.strip()
    if not (s.startswith("(") and s.endswith(")")):
        return None
    inner = s[1:-1]
    parts = inner.split(";")
    if len(parts) != 2:
        return None
    return parts[0].strip(), parts[1].strip()


# ---------------------------------------------------------------------------
# Core equivalence
# ---------------------------------------------------------------------------

_SIMPLE_NUM_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?$")
_SIMPLE_FRAC_RE = re.compile(r"^[+-]?\d+/[+-]?[1-9]\d*$")


@lru_cache(maxsize=4096)
def _are_math_equivalent_cached(s: str, c: str) -> bool:
    """Bounded LRU-cached SymPy equivalence check (safe for 500+ student exports)."""
    # --- Intervals: compare bracket type + each endpoint --------------------
    si = _parse_interval(s)
    ci = _parse_interval(c)
    if si is not None and ci is not None:
        if si[0] != ci[0] or si[1] != ci[1]:
            return False
        return are_math_equivalent(si[2], ci[2]) and are_math_equivalent(si[3], ci[3])

    # --- Unordered solution sets -------------------------------------------
    ss = _parse_set(s)
    cs = _parse_set(c)
    if ss is not None and cs is not None:
        if len(ss) != len(cs):
            return False
        used = [False] * len(cs)
        for elem in ss:
            matched = False
            for j, celem in enumerate(cs):
                if not used[j] and are_math_equivalent(elem, celem):
                    used[j] = True
                    matched = True
                    break
            if not matched:
                return False
        return True

    # --- Ordered coordinate pairs ------------------------------------------
    sp = _parse_pair(s)
    cp = _parse_pair(c)
    if sp is not None and cp is not None:
        return are_math_equivalent(sp[0], cp[0]) and are_math_equivalent(
            sp[1], cp[1]
        )

    # --- Regular numeric / algebraic expression ----------------------------
    sn = normalize_math_str(s)
    cn = normalize_math_str(c)

    # Fast exact-match path for valid simple numbers/fractions (avoids SymPy overhead)
    if sn == cn and (
        sn in ("oo", "-oo")
        or _SIMPLE_NUM_RE.match(sn)
        or _SIMPLE_FRAC_RE.match(sn)
    ):
        return True

    # Fast numeric mismatch path for two distinct simple integers/decimals
    if _SIMPLE_NUM_RE.match(sn) and _SIMPLE_NUM_RE.match(cn):
        try:
            return abs(float(sn) - float(cn)) < 1e-9
        except ValueError:
            pass

    e1, err1 = _safe_parse(sn)
    e2, err2 = _safe_parse(cn)
    if e1 is None or e2 is None:
        return False

    # Symbolic simplification check: simplify(e1 - e2) == 0
    try:
        diff = simplify(e1 - e2)
        if diff == 0:
            return True
    except Exception:  # noqa: BLE001
        pass

    # Numeric fallback for irrational / transcendental forms
    try:
        v1 = complex(e1.evalf())
        v2 = complex(e2.evalf())
        return abs(v1 - v2) < 1e-6
    except Exception:  # noqa: BLE001
        return False


def are_math_equivalent(student_ans: Any, correct_ans: Any) -> bool:
    """Return True if ``student_ans`` is mathematically equivalent to ``correct_ans``.

    Handles ``None``/empty safely (returns ``False``).  Never raises — all
    parse/domain errors are caught and yield ``False``.
    """
    if student_ans is None or correct_ans is None:
        return False
    s = str(student_ans).strip()
    c = str(correct_ans).strip()
    if not s or not c:
        return False
    return _are_math_equivalent_cached(s, c)


is_equivalent = are_math_equivalent


# ---------------------------------------------------------------------------
# Submission grading
# ---------------------------------------------------------------------------

def grade_submission(
    closed_result: dict, open_result: dict, answer_key: dict
) -> dict:
    """Grade a submission combining OMR closed results + OCR open results.

    Works dynamically for any question set (``1..N``, ``36a``, ``36b``, …)
    driven by ``answer_key``.

    Returns:
        {
          "score": float,
          "total": float,
          "percentage": float,
          "per_question": {
             "1": {"status": "filled"|"blank"|"double_mark"|"low_confidence",
                   "correct": bool|None, "student_answer": ...},
             ...
          },
          "wrong_questions": ["1", "5", ...],
          "anomalies": [ {...}, ... ],   # merged OMR + OCR low-confidence
        }
    """
    answer_key = answer_key or {}
    if "closed" in answer_key or "open" in answer_key:
        closed_key = answer_key.get("closed", {}) or {}
        open_key = answer_key.get("open", {}) or {}
    else:
        closed_key = {}
        open_key = {}
        for k, v in answer_key.items():
            ks = str(k).strip()
            vs = str(v).strip()
            if re.match(r"^\d+$", ks) and re.match(r"^[A-Fa-f]$", vs, re.IGNORECASE):
                closed_key[ks] = vs.upper()
            else:
                open_key[ks] = vs

    closed_answers = (closed_result or {}).get("answers", {}) or {}
    open_answers = (open_result or {}).get("open_answers", {}) or {}
    omr_anomalies = (closed_result or {}).get("anomalies", []) or []

    score = 0.0
    total = 0.0
    per_question: dict[str, dict] = {}
    wrong_questions: list[str] = []
    anomalies: list[dict] = list(omr_anomalies)

    # ---- Closed (MCQ) questions ------------------------------------------
    for q, correct in closed_key.items():
        total += 1.0
        ans = closed_answers.get(q, {}) or {}
        state = ans.get("state", "blank")
        selected = ans.get("selected")

        if state == "double_mark":
            per_question[q] = {
                "status": "double_mark",
                "correct": False,
                "student_answer": selected,
            }
            wrong_questions.append(q)
        elif state == "blank":
            per_question[q] = {
                "status": "blank",
                "correct": False,
                "student_answer": None,
            }
            wrong_questions.append(q)
        elif state == "low_confidence":
            is_correct = selected == correct
            per_question[q] = {
                "status": "low_confidence",
                "correct": is_correct,
                "student_answer": selected,
            }
            if is_correct:
                score += 1.0
            else:
                wrong_questions.append(q)
            anomalies.append(
                {
                    "question": q,
                    "type": "low_confidence",
                    "student_answer": selected,
                    "confidence": ans.get("confidence"),
                }
            )
        elif state == "filled":
            is_correct = selected == correct
            per_question[q] = {
                "status": "filled",
                "correct": is_correct,
                "student_answer": selected,
            }
            if is_correct:
                score += 1.0
            else:
                wrong_questions.append(q)
        else:
            per_question[q] = {
                "status": state,
                "correct": False,
                "student_answer": selected,
            }
            wrong_questions.append(q)

    # ---- Open (handwritten) questions ------------------------------------
    for q, correct in open_key.items():
        total += 1.0
        ans = open_answers.get(q, {}) or {}
        value = ans.get("value")
        confidence = ans.get("confidence", 1.0)
        status = ans.get("status", "filled")

        if status == "blank" or value is None or str(value).strip() == "":
            per_question[q] = {
                "status": "blank",
                "correct": False,
                "student_answer": None,
            }
            wrong_questions.append(q)
            continue

        is_correct = are_math_equivalent(value, correct)
        low_conf = status == "low_confidence" or (
            isinstance(confidence, (int, float)) and confidence < 0.75
        )

        if low_conf:
            per_question[q] = {
                "status": "low_confidence",
                "correct": is_correct,
                "student_answer": value,
            }
            anomalies.append(
                {
                    "question": q,
                    "type": "low_confidence",
                    "student_answer": value,
                    "confidence": confidence,
                }
            )
            if is_correct:
                score += 1.0
            else:
                wrong_questions.append(q)
        else:
            per_question[q] = {
                "status": "filled",
                "correct": is_correct,
                "student_answer": value,
            }
            if is_correct:
                score += 1.0
            else:
                wrong_questions.append(q)

    percentage = round((score / total) * 100, 2) if total > 0 else 0.0

    return {
        "score": score,
        "total": total,
        "percentage": percentage,
        "per_question": per_question,
        "wrong_questions": wrong_questions,
        "anomalies": anomalies,
    }
