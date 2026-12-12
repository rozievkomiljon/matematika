"""Compact result-card formatters for the teacher review interface.

The goal is to keep Telegram captions short and scannable:

    ✅ Karimov Alisher | 8/10 (80%)
    ❌ Xato: 2, 7 (2 ta)
    ⚠️ Bo'sh: 1–15, 22 (16 ta)
    ⚠️ Shubhali: 12, 37b (2 ta)

Consecutive numeric question labels are compressed into ranges, and Telegram's
1024-character document-caption limit is always respected.
"""

from __future__ import annotations

import html
import re
from typing import Any, Iterable

MAX_CAPTION_LEN = 1020
RANGE_SEP = "–"


def _num(value: Any) -> str:
    """Format a number without a trailing ``.0``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:g}"


def _label_parts(items: Iterable[Any]) -> tuple[list[int], list[str], int]:
    """Split labels into sortable numeric ones and leftover strings."""
    numeric: list[int] = []
    others: list[str] = []
    seen: set[str] = set()
    for raw in items:
        label = str(raw).strip()
        if not label or label in seen:
            continue
        seen.add(label)
        if re.match(r"^\d+$", label):
            numeric.append(int(label))
        else:
            others.append(label)
    return sorted(set(numeric)), others, len(seen)


def compress_ranges(items: Iterable[Any], *, with_total: bool = True) -> str:
    """Compress a question list into human-friendly ranges.

    ``["1", ..., "15", "22"]`` -> ``"1–15, 22 (16 ta)"``.
    Non-numeric labels (``36a``, ``37b``) are appended after numeric ranges.
    """
    numeric, others, count = _label_parts(items)
    if count == 0:
        return ""

    parts: list[str] = []
    if numeric:
        start = prev = numeric[0]
        for value in numeric[1:]:
            if value == prev + 1:
                prev = value
                continue
            parts.append(
                f"{start}{RANGE_SEP}{prev}" if prev > start else str(start)
            )
            start = prev = value
        parts.append(f"{start}{RANGE_SEP}{prev}" if prev > start else str(start))

    parts.extend(sorted(others, key=lambda s: (s.rstrip("abcdefghijklmnopqrstuvwxyz"), s)))
    text = ", ".join(parts)
    if with_total:
        text += f" ({count} ta)"
    return text


def _truncate_caption(text: str) -> str:
    if len(text) <= MAX_CAPTION_LEN:
        return text
    return text[: MAX_CAPTION_LEN - 1].rstrip() + "…"


def anomaly_questions(anomalies: Iterable[Any] | None) -> dict[str, str]:
    """Map question label -> anomaly type from a stored anomaly list."""
    result: dict[str, str] = {}
    for anomaly in anomalies or []:
        if not isinstance(anomaly, dict):
            continue
        q = anomaly.get("question")
        if q is None:
            continue
        result[str(q)] = str(anomaly.get("type") or "uncertain")
    return result


def build_result_caption(
    student_name: str,
    score: float,
    total: float,
    percentage: float,
    wrong_questions: Iterable[Any] | None = None,
    anomalies: Iterable[Any] | None = None,
    per_question: dict[str, Any] | None = None,
) -> str:
    """Build a compact, badge-first result caption (HTML)."""
    pct = float(percentage or 0.0)
    if pct >= 100:
        badge = "✅"
    elif pct >= 50:
        badge = "⚠️"
    else:
        badge = "❌"

    lines = [
        f"{badge} <b>{html.escape(str(student_name or 'Noma’lum'))}</b> | "
        f"{_num(score)}/{_num(total)} ({_num(pct)}%)"
    ]

    anomaly_map = anomaly_questions(anomalies)
    per_question = per_question or {}

    wrong_only: list[str] = []
    blank_qs: list[str] = []
    suspicious_qs: list[str] = []

    for raw_q in wrong_questions or []:
        q = str(raw_q)
        a_type = anomaly_map.get(q)
        if a_type == "blank":
            blank_qs.append(q)
        elif a_type is not None:
            # Uncertain / double-mark / low-confidence -> shown as "Shubhali".
            continue
        else:
            status = (per_question.get(q) or {}).get("status")
            if status == "blank":
                blank_qs.append(q)
            else:
                wrong_only.append(q)

    for q, a_type in anomaly_map.items():
        if a_type == "blank":
            if q not in blank_qs:
                blank_qs.append(q)
        elif q not in suspicious_qs:
            suspicious_qs.append(q)

    if wrong_only:
        lines.append(f"❌ Xato: {compress_ranges(wrong_only)}")
    if blank_qs:
        lines.append(f"⚠️ Bo'sh: {compress_ranges(blank_qs)}")
    if suspicious_qs:
        lines.append(f"⚠️ Shubhali: {compress_ranges(suspicious_qs)}")
    if len(lines) == 1:
        lines.append("✨ Barcha javoblar to'g'ri.")

    return _truncate_caption("\n".join(lines))


def build_batch_summary(results: list[dict[str, Any]]) -> tuple[str, int]:
    """Build the album ``Batch Summary Card`` text and flagged count.

    Each result item is the dict returned by ``_process_single_photo``:
    ``{"student_name", "score", "total", "percentage", "wrong", "anomalies", ...}``.
    """
    count = len(results)
    if count == 0:
        return "❌ Hech bir varaq tekshirilmadi.", 0

    percentages = [float(r.get("percentage") or 0.0) for r in results]
    average = sum(percentages) / count

    def _flagged(item: dict[str, Any]) -> bool:
        name = str(item.get("student_name") or "").strip().lower()
        unknown = "noma" in name and "lum" in name
        return bool(unknown or item.get("anomalies"))

    flagged = sum(1 for item in results if _flagged(item))

    top = sorted(
        results,
        key=lambda r: (float(r.get("percentage") or 0.0), float(r.get("score") or 0.0)),
        reverse=True,
    )[:3]

    lines = [
        "✅ <b>Albom yakunlandi</b>",
        f"📄 Tekshirildi: <b>{count}</b> ta",
        f"📊 O'rtacha: <b>{_num(round(average, 1))}%</b>",
    ]
    if top:
        lines.append("🏆 Eng yaxshilar:")
        for idx, item in enumerate(top, 1):
            name = html.escape(str(item.get("student_name") or "Noma’lum"))
            lines.append(
                f"{idx}. {name} — {_num(item.get('score'))}/"
                f"{_num(item.get('total'))} ({_num(item.get('percentage'))}%)"
            )
    if flagged:
        lines.append(f"⚠️ Tekshirish kerak: <b>{flagged}</b> ta")
    return _truncate_caption("\n".join(lines)), flagged


def build_question_detail(
    question: str,
    correct_answer: Any,
    student_answer: Any,
    is_correct: bool,
    *,
    is_open: bool = False,
) -> str:
    """Compact question-detail card shown before toggling an answer."""
    kind = "ochiq savol" if is_open else "yopiq savol"
    status = "✅ To'g'ri" if is_correct else "❌ Xato"
    lines = [f"🛠 <b>{html.escape(str(question))}-savol</b> ({kind})"]
    if student_answer not in (None, ""):
        lines.append(f"📝 Javob: <code>{html.escape(str(student_answer))}</code>")
    else:
        lines.append("📝 Javob: <i>bo'sh</i>")
    if correct_answer not in (None, ""):
        lines.append(f"🔑 Kalit: <code>{html.escape(str(correct_answer))}</code>")
    lines.append(f"Holat: {status}")
    return _truncate_caption("\n".join(lines))
