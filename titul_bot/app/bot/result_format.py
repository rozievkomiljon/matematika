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
from collections.abc import Iterable
from typing import Any

MAX_CAPTION_LEN = 1020
MAX_MESSAGE_LEN = 4090
MAX_CALLBACK_BYTES = 64
RANGE_SEP = "–"

_OPEN_TAG_RE = re.compile(r"<(/?)(b|i|u|s|code|pre|a)(?:\s[^>]*)?>", re.IGNORECASE)


def safe_truncate_html(text: str, max_len: int) -> str:
    """Truncate Telegram HTML safely to ``<= max_len`` without breaking tags or entities."""
    raw = str(text or "")
    if len(raw) <= max_len:
        return raw

    budget = max(1, max_len - 1)
    cut = raw[:budget]

    # Do not leave an unclosed '<tag...' or partial '&entity;' at the tail.
    last_lt = cut.rfind("<")
    last_gt = cut.rfind(">")
    if last_lt > last_gt:
        cut = cut[:last_lt]
    last_amp = cut.rfind("&")
    last_semi = cut.rfind(";")
    if last_amp > last_semi and len(cut) - last_amp <= 10:
        cut = cut[:last_amp]

    # Track unclosed simple tags and append their closing tags within budget.
    stack: list[str] = []
    for m in _OPEN_TAG_RE.finditer(cut):
        is_close = bool(m.group(1))
        tag = m.group(2).lower()
        if not is_close:
            stack.append(tag)
        elif stack and stack[-1] == tag:
            stack.pop()

    closing = "".join(f"</{tag}>" for tag in reversed(stack))
    reserve = len(closing) + 1
    if len(cut) + reserve > max_len:
        cut = cut[: max(0, max_len - reserve)]
        # Re-trim any tag/entity split by the reserve adjustment
        last_lt = cut.rfind("<")
        last_gt = cut.rfind(">")
        if last_lt > last_gt:
            cut = cut[:last_lt]
        stack = []
        for m in _OPEN_TAG_RE.finditer(cut):
            is_close = bool(m.group(1))
            tag = m.group(2).lower()
            if not is_close:
                stack.append(tag)
            elif stack and stack[-1] == tag:
                stack.pop()
        closing = "".join(f"</{tag}>" for tag in reversed(stack))

    return cut.rstrip() + "…" + closing


def safe_caption(text: str) -> str:
    """Guarantee Telegram photo/document caption length <= 1024 chars."""
    return safe_truncate_html(text, MAX_CAPTION_LEN)


def safe_message_text(text: str) -> str:
    """Guarantee Telegram text message length <= 4096 chars."""
    return safe_truncate_html(text, MAX_MESSAGE_LEN)


def safe_callback_data(data: str, max_bytes: int = MAX_CALLBACK_BYTES) -> str:
    """Guarantee Telegram inline button ``callback_data`` <= 64 UTF-8 bytes."""
    encoded = str(data or "").encode("utf-8")
    if len(encoded) <= max_bytes:
        return str(data or "")
    trimmed = encoded[:max_bytes]
    return trimmed.decode("utf-8", errors="ignore")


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
    return safe_caption(text)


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
    *,
    variant: str | None = None,
    variant_undetected: bool = False,
    variant_warning: str | None = None,
    variant_source: str | None = None,
    rasch_explanation: dict[str, Any] | None = None,
) -> str:
    """Build a compact, mode-aware result caption (HTML).

    * **45-question Milliy Sertifikat** (``rasch_explanation`` supplied):
      shows ``🎯 X/55 (Y%) | Rash: T-ball (Daraja)``, tier breakdown
      (``🟢 Oson | 🟡 O'rta | 🔴 Qiyin``), ``"Nima uchun [Daraja]?"`` reason +
      gap to next grade, subtle ``ℹ️ Kichik guruh rejimi`` when ``N < 20``,
      and wrong questions.
    * **30-question DTM / Custom exam** (``rasch_explanation=None``):
      clean 100% score (``🎯 X/N (Y%)``) and ``❌ Xato savollar: ...`` ONLY —
      zero Rasch / A+ / B+ text.
    """
    pct = float(percentage or 0.0)
    if pct >= 100:
        badge = "✅"
    elif pct >= 50:
        badge = "⚠️"
    else:
        badge = "❌"

    score_str = f"🎯 {_num(score)}/{_num(total)} ({_num(pct)}%)"
    if rasch_explanation:
        t_score = float(rasch_explanation.get("t_score", 0.0))
        grade = html.escape(str(rasch_explanation.get("grade") or ""))
        score_str += f" | Rash: <b>{t_score:.1f} ({grade})</b>"

    lines = [
        f"{badge} <b>{html.escape(str(student_name or 'Noma’lum'))}</b>",
        score_str,
    ]
    if variant is not None and str(variant).strip():
        v_str = html.escape(str(variant).strip())
        if variant_undetected:
            lines.append(f"📄 Variant: <b>{v_str}</b> (⚠️ avtomatik aniqlanmadi)")
        elif variant_source == "auto_matched":
            lines.append(f"📄 Variant: <b>{v_str}</b> (🎯 avtomatik aniqlandi)")
        elif variant_source == "auto_switched":
            lines.append(f"📄 Variant: <b>{v_str}</b> (🔄 avtomatik to'g'rilandi)")
        else:
            lines.append(f"📄 Variant: <b>{v_str}</b>")
    if variant_warning and str(variant_warning).strip():
        lines.append(html.escape(str(variant_warning).strip()))

    if rasch_explanation:
        tiers = rasch_explanation.get("tiers") or {}
        if tiers:
            t_oson = html.escape(str((tiers.get("Oson") or {}).get("label", "0/0 (0%)")))
            t_orta = html.escape(str((tiers.get("O'rta") or {}).get("label", "0/0 (0%)")))
            t_qiyin = html.escape(str((tiers.get("Qiyin") or {}).get("label", "0/0 (0%)")))
            lines.append(f"🟢 Oson: {t_oson} | 🟡 O'rta: {t_orta} | 🔴 Qiyin: {t_qiyin}")
        reason_title = html.escape(
            str(
                rasch_explanation.get("reason_title")
                or f"Nima uchun {rasch_explanation.get('grade', '')}?"
            )
        )
        reason_text = html.escape(str(rasch_explanation.get("reason_text") or ""))
        if reason_text:
            lines.append(f"💡 <b>{reason_title}</b> {reason_text}")
        if rasch_explanation.get("is_small_cohort"):
            cohort_n = int(rasch_explanation.get("cohort_size") or 0)
            note = (
                f"ℹ️ Kichik guruh rejimi (N={cohort_n})"
                if cohort_n > 0
                else "ℹ️ Kichik guruh rejimi"
            )
            lines.append(note)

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
        lines.append(f"❌ Xato savollar: {compress_ranges(wrong_only)}")
    if blank_qs:
        lines.append(f"⚠️ Bo'sh: {compress_ranges(blank_qs)}")
    if suspicious_qs:
        lines.append(f"⚠️ Shubhali: {compress_ranges(suspicious_qs)}")
    flagged = len(blank_qs) + len(suspicious_qs)
    if flagged >= 3 or variant_undetected or not str(student_name or "").strip():
        lines.append(
            f"🚨 {flagged} ta javob shubhali/bo'sh — ball ishonchsiz bo'lishi mumkin. "
            "✏️ Tahrirlash yoki 🔄 Qayta tekshirish bilan tekshiring."
        )
    if not (wrong_only or blank_qs or suspicious_qs):
        lines.append("✨ Barcha javoblar to'g'ri.")

    return _truncate_caption("\n".join(lines))


def build_batch_summary(
    results: list[dict[str, Any]],
    *,
    title: str = "Albom yakunlandi",
    failed_pages: list[tuple[int, str]] | None = None,
    is_rasch: bool = False,
    rasch_data: dict[str, Any] | None = None,
) -> tuple[str, int]:
    """Build the album / PDF ``Batch Summary Card`` text and flagged count.

    Each result item is the dict returned by ``_grade_image_bgr``:
    ``{"student_name", "score", "total", "percentage", "wrong", "anomalies", "variant", ...}``.

    When ``is_rasch=True`` and ``rasch_data`` is supplied (computed across the
    whole exam cohort in DB after all sheets finish), Top-3 ranking, grades,
    and mean T-ball reflect the final cohort-wide UZBMB 1PL Rasch results.
    """
    count = len(results)
    failed_pages = failed_pages or []
    if count == 0:
        if failed_pages:
            nums = compress_ranges([p for p, _ in failed_pages])
            return (
                f"❌ Hech bir varaq tekshirilmadi.\n⚠️ O'qilmagan sahifalar: {nums}",
                0,
            )
        return "❌ Hech bir varaq tekshirilmadi.", 0

    percentages = [float(r.get("percentage") or 0.0) for r in results]
    scores = [float(r.get("score") or 0.0) for r in results]
    average = sum(percentages) / count
    avg_score = sum(scores) / count

    def _flagged(item: dict[str, Any]) -> bool:
        name = str(item.get("student_name") or "").strip().lower()
        unknown = "noma" in name and "lum" in name
        return bool(
            unknown
            or item.get("anomalies")
            or item.get("variant_undetected")
            or item.get("variant_warning")
        )

    flagged = sum(1 for item in results if _flagged(item))

    # Variant breakdown (V1 / V2 / ...) when variant info is present
    variant_counts: dict[str, int] = {}
    for item in results:
        raw_v = item.get("variant")
        if raw_v is not None and str(raw_v).strip():
            v_key = str(raw_v).strip()
            variant_counts[v_key] = variant_counts.get(v_key, 0) + 1

    per_sub_rasch = (rasch_data or {}).get("per_submission") or {} if is_rasch else {}

    def _rasch_entry(item: dict[str, Any]) -> dict[str, Any] | None:
        if not per_sub_rasch:
            return None
        sid = item.get("submission_id")
        if sid is None:
            return None
        return per_sub_rasch.get(int(sid)) or per_sub_rasch.get(sid)

    if is_rasch and per_sub_rasch:
        top = sorted(
            results,
            key=lambda r: (
                float((_rasch_entry(r) or {}).get("t_score", 0.0)),
                float(r.get("score") or 0.0),
            ),
            reverse=True,
        )[:3]
    else:
        top = sorted(
            results,
            key=lambda r: (float(r.get("percentage") or 0.0), float(r.get("score") or 0.0)),
            reverse=True,
        )[:3]

    lines = [
        f"✅ <b>{html.escape(title)}</b>",
        f"📄 Tekshirildi: <b>{count}</b> ta",
    ]
    if variant_counts:
        v_parts = [
            f"V{html.escape(v)}: <b>{variant_counts[v]}</b>"
            for v in sorted(
                variant_counts,
                key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
            )
        ]
        lines.append("🔀 Variantlar: " + " | ".join(v_parts))
    lines.append(
        f"📊 O'rtacha: <b>{_num(round(average, 1))}%</b> "
        f"({_num(round(avg_score, 1))} ball)"
    )
    if is_rasch and per_sub_rasch:
        t_vals = [
            float(e["t_score"])
            for r in results
            if (e := _rasch_entry(r)) is not None and "t_score" in e
        ]
        if t_vals:
            avg_t = sum(t_vals) / len(t_vals)
            lines.append(f"📐 Rash o'rtacha T-ball: <b>{avg_t:.1f}</b>")
        if (rasch_data or {}).get("is_small_cohort"):
            cohort_n = int((rasch_data or {}).get("cohort_size") or count)
            lines.append(f"ℹ️ Kichik guruh rejimi (N={cohort_n})")
    if top:
        lines.append("🏆 Eng yaxshilar:")
        for idx, item in enumerate(top, 1):
            name = html.escape(str(item.get("student_name") or "Noma’lum"))
            r_exp = _rasch_entry(item)
            if r_exp is not None:
                t_val = float(r_exp.get("t_score", 50.0))
                grade = html.escape(str(r_exp.get("grade", "")))
                lines.append(
                    f"{idx}. {name} — {_num(item.get('score'))}/"
                    f"{_num(item.get('total'))} | <b>{t_val:.1f} ({grade})</b>"
                )
            else:
                lines.append(
                    f"{idx}. {name} — {_num(item.get('score'))}/"
                    f"{_num(item.get('total'))} ({_num(item.get('percentage'))}%)"
                )
    if flagged:
        lines.append(f"⚠️ Tekshirish kerak: <b>{flagged}</b> ta")
    if failed_pages:
        nums = compress_ranges([p for p, _ in failed_pages])
        lines.append(f"⚠️ O'qilmagan sahifalar: {nums}")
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
