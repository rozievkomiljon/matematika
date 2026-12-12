"""Phase 4/11/12 — Group export service for Titul Varaq exam results.

Produces:
  * a formatted Uzbek ranking message ready to forward to a Telegram group,
  * a styled 2-sheet Excel (.xlsx) report with item analysis,
  * a ZIP archive of all annotated JPG images for an exam,
  * class analytics and re-grade summary cards.
"""

from __future__ import annotations

import html
import os
import zipfile
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.utils import get_column_letter

from app.db.repository import build_renamed_filename, get_submissions_by_exam
from app.services.rasch_service import (
    build_correctness_matrix,
    compute_adaptive_group_scores,
    compute_class_statistics,
    compute_item_analysis,
    grade_badge,
    list_exam_questions,
)


# Excel fill palette shared by the ranked table.
GREEN_FILL = PatternFill("solid", fgColor="C6EFCE")
RED_FILL = PatternFill("solid", fgColor="FFC7CE")
SUMMARY_FILL = PatternFill("solid", fgColor="FFF2CC")
_THIN_BORDER = Border(
    left=Side(style="thin", color="999999"),
    right=Side(style="thin", color="999999"),
    top=Side(style="thin", color="999999"),
    bottom=Side(style="thin", color="999999"),
)


def _fmt_num(val: Any) -> str:
    """Format a number without a trailing ``.0``."""
    try:
        number = float(val)
    except (TypeError, ValueError):
        return str(val)
    return str(int(number)) if number.is_integer() else f"{number:g}"


def _clean_num(val: float) -> int | float:
    return int(val) if float(val).is_integer() else round(float(val), 2)


def _ordered_submissions(
    submissions: list[Any], rasch: dict[str, Any]
) -> list[tuple[int, Any]]:
    """Rank submissions weighted-first (when adaptive) or raw-score-first."""
    has_adaptive = bool(rasch["per_question"])
    if len(submissions) >= 2 and has_adaptive:
        return sorted(
            enumerate(submissions),
            key=lambda pair: (
                -rasch["per_submission"][
                    pair[1].id if getattr(pair[1], "id", None) is not None else pair[0]
                ]["weighted_pct"],
                -float(pair[1].score or 0),
                str(pair[1].student_name or ""),
            ),
        )
    return sorted(
        enumerate(submissions),
        key=lambda pair: (
            -float(pair[1].score or 0),
            str(pair[1].student_name or ""),
        ),
    )


# ---------------------------------------------------------------------------
# Ranking message (Uzbek)
# ---------------------------------------------------------------------------


def format_exam_results(exam: Any, submissions: list[Any]) -> str:
    """Build a formatted Uzbek ranking message for a Telegram group.

    Sorted highest to lowest score. Returns plain text (no Markdown
    escaping issues with parentheses/semicolons in names).
    """
    if not submissions:
        return (
            f"📊 <b>Natijalar: {html.escape(exam.title)}</b>\n"
            f"Guruh: {html.escape(exam.group_name or '—')}\n\n"
            "Hali hech qaysi varaq skanerlanmagan."
        )

    answer_key = getattr(exam, "answer_key_json", None) or {}
    rasch = compute_adaptive_group_scores(submissions, answer_key)
    has_adaptive = bool(rasch["per_question"])
    ordered = _ordered_submissions(submissions, rasch)

    lines = [
        f"📊 <b>Natijalar: {html.escape(exam.title)}</b>",
        f"Guruh: {html.escape(exam.group_name or '—')}",
        f"Jami: {len(ordered)} ta ish",
        "",
    ]

    for rank_idx, (orig_idx, sub) in enumerate(ordered, start=1):
        name = html.escape(sub.student_name or "Noma'lum")
        score = float(sub.score or 0)
        total = float(sub.total or 0)
        pct = float(sub.percentage or 0)
        sub_key = sub.id if getattr(sub, "id", None) is not None else orig_idx
        adapt = rasch["per_submission"].get(sub_key, {})

        wrong = (
            ", ".join(html.escape(str(x)) for x in sub.answers_json.get("wrong", []))
            if isinstance(sub.answers_json, dict)
            and sub.answers_json.get("wrong")
            else "—"
        )
        anomalies = ""
        if isinstance(sub.anomalies_json, dict) and sub.anomalies_json:
            anomaly_list = []
            for k, v in sub.anomalies_json.items():
                if isinstance(v, list):
                    anomaly_list.append(
                        f"{html.escape(str(k))}({', '.join(html.escape(str(x)) for x in v)})"
                    )
                else:
                    anomaly_list.append(f"{html.escape(str(k))}({html.escape(str(v))})")
            if anomaly_list:
                anomalies = f" ⚠️{'; '.join(anomaly_list)}"
        elif isinstance(sub.anomalies_json, list) and sub.anomalies_json:
            anomaly_list = [
                f"{html.escape(str(a.get('question', '?')))}:{html.escape(str(a.get('type', '')))}"
                for a in sub.anomalies_json
                if isinstance(a, dict)
            ]
            if anomaly_list:
                anomalies = f" ⚠️{'; '.join(anomaly_list)}"

        if has_adaptive and adapt:
            w_score = _fmt_num(adapt["weighted_score"])
            w_total = _fmt_num(adapt["weighted_total"])
            w_pct = adapt["weighted_pct"]
            badge = adapt["grade_level"]
            lines.append(
                f"{rank_idx}. {name} — {_fmt_num(score)}/{_fmt_num(total)} | "
                f"Vaznli: {w_score}/{w_total} ({w_pct}% · {badge}){anomalies}"
            )
        else:
            lines.append(
                f"{rank_idx}. {name} — {_fmt_num(score)}/{_fmt_num(total)} "
                f"({pct}%){anomalies}"
            )
        if wrong and wrong != "—":
            lines[-1] += f"\n   ❌ Xato: {wrong}"

    hardest = rasch.get("hardest_questions") or []
    if hardest:
        three_pt = [h for h in hardest if h["weight"] >= 3.0]
        featured = (three_pt or hardest)[:5]
        lines.append("")
        lines.append("📉 <b>Eng ko'p xato qilingan savollar (3 ballik):</b>")
        for h in featured:
            q_esc = html.escape(str(h["question"]))
            solve_pct = round(h["solve_rate"] * 100, 1)
            lines.append(
                f"• {q_esc}-savol: {solve_pct}% to'g'ri ({_fmt_num(h['weight'])} ball)"
            )

    lines.append("")
    lines.append("📥 Barcha natijalar Excel va rasmlar sifatida yuklab olinadi.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Phase 12 — Class analytics & re-grade summary cards
# ---------------------------------------------------------------------------


def _distribution_bar(count: int, max_count: int) -> str:
    if count <= 0 or max_count <= 0:
        return ""
    width = max(1, round((count / max_count) * 10))
    return " " + "█" * width


def format_exam_analytics(exam: Any, submissions: list[Any]) -> str:
    """Build the ``📊 Tahlil (Statistika)`` card for one exam."""
    title = html.escape(exam.title)
    group = html.escape(exam.group_name or "—")
    header = [f"📊 <b>Tahlil: {title}</b>", f"Guruh: {group}"]
    if not submissions:
        return "\n".join(header + ["", "Hali natijalar yo'q."])

    answer_key = getattr(exam, "answer_key_json", None) or {}
    stats = compute_class_statistics(submissions)
    analysis = compute_item_analysis(submissions, answer_key)

    lines = header + [
        "",
        f"👥 Qatnashchilar: <b>{stats['count']}</b> ta",
        f"📈 O'rtacha: <b>{_fmt_num(stats['mean_score'])}</b> ball "
        f"({_fmt_num(stats['mean_pct'])}%)",
        f"📊 Mediana: <b>{_fmt_num(stats['median_score'])}</b> ball "
        f"({_fmt_num(stats['median_pct'])}%)",
        f"🏆 Eng yuqori: <b>{_fmt_num(stats['max_score'])}</b> ball "
        f"({_fmt_num(stats['max_pct'])}%)",
        f"🔻 Eng past: <b>{_fmt_num(stats['min_score'])}</b> ball "
        f"({_fmt_num(stats['min_pct'])}%)",
        "",
        "📊 <b>Ball taqsimoti:</b>",
    ]
    max_bucket = max(item["count"] for item in stats["distribution"])
    for item in stats["distribution"]:
        lines.append(
            f"• {item['label']}: {item['count']} ta"
            f"{_distribution_bar(item['count'], max_bucket)}"
        )

    hardest = analysis.get("hardest_questions") or []
    if hardest:
        lines.append("")
        lines.append("📉 <b>Eng qiyin savollar:</b>")
        for item in hardest:
            q = html.escape(str(item["question"]))
            accuracy = _fmt_num(item["accuracy"])
            error_rate = _fmt_num(item["error_rate"])
            line = f"• {q}-savol — {accuracy}% to'g'ri (xato {error_rate}%)"
            if item.get("most_common_wrong"):
                wrong = html.escape(str(item["most_common_wrong"]))
                line += (
                    f"\n  eng ko'p xato: <code>{wrong}</code> "
                    f"({item['most_common_wrong_count']} ta)"
                )
            lines.append(line)
    return "\n".join(lines)


def format_regrade_summary(
    exam: Any, submissions: list[Any], updated_count: int | None = None
) -> str:
    """Summary shown after a one-tap bulk re-grade."""
    title = html.escape(exam.title)
    lines = [f"🔄 <b>Qayta hisoblash yakunlandi</b>", f"📋 {title}"]
    if not submissions:
        lines.append("")
        lines.append("Skanerlangan varaq topilmadi.")
        return "\n".join(lines)

    stats = compute_class_statistics(submissions)
    best = max(
        submissions,
        key=lambda s: (float(s.score or 0), str(s.student_name or "")),
    )
    worst = min(
        submissions,
        key=lambda s: (float(s.score or 0), str(s.student_name or "")),
    )

    def _person_line(icon: str, sub: Any) -> str:
        name = html.escape(sub.student_name or "Noma'lum")
        return (
            f"{icon}: {name} — {_fmt_num(sub.score)}/{_fmt_num(sub.total)} "
            f"({_fmt_num(sub.percentage)}%)"
        )

    lines += [
        "",
        f"📄 Varaqlar: <b>{updated_count if updated_count is not None else stats['count']}</b> ta",
        f"📈 O'rtacha: <b>{_fmt_num(stats['mean_pct'])}%</b> "
        f"({_fmt_num(stats['mean_score'])} ball)",
        _person_line("🏆 Eng yuqori", best),
        _person_line("🔻 Eng past", worst),
        "",
        "📊 Batafsil tahlil: «📊 Tahlil (Statistika)» bo'limida.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Excel export
# ---------------------------------------------------------------------------


def _style_header_cell(cell) -> None:
    cell.font = Font(bold=True, color="FFFFFF", size=11)
    cell.fill = PatternFill("solid", fgColor="1F4E78")
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border = _THIN_BORDER


def _style_data_cell(cell) -> None:
    cell.border = _THIN_BORDER
    cell.alignment = Alignment(
        horizontal="center", vertical="center", wrap_text=True
    )


def _auto_fit_columns(ws, *, min_width: int = 8, max_width: int = 42) -> None:
    for col in range(1, ws.max_column + 1):
        letter = get_column_letter(col)
        max_len = 0
        for cell in ws[letter]:
            if cell.value is None:
                continue
            max_len = max(max_len, len(str(cell.value)))
        ws.column_dimensions[letter].width = max(
            min_width, min(max_len + 2, max_width)
        )


def export_exam_excel(
    exam: Any, submissions: list[Any], output_path: str | os.PathLike
) -> str:
    """Export exam submissions to a styled 2-sheet .xlsx report.

    * ``Natijalar`` — ranked table with raw/weighted scores, per-question
      1/0 cells (green/red) and AVERAGE/MAX/MIN summary formulas.
    * ``Savollar tahlili`` — per-question difficulty, accuracy and the most
      frequent mistake.

    Returns the path to the saved file.
    """
    answer_key = getattr(exam, "answer_key_json", None) or {}
    rasch = compute_adaptive_group_scores(submissions, answer_key)
    has_adaptive = bool(rasch["per_question"])
    ordered = _ordered_submissions(submissions, rasch)

    questions = list_exam_questions(answer_key)
    correctness = build_correctness_matrix(submissions, answer_key)
    analysis = compute_item_analysis(submissions, answer_key)

    wb = Workbook()
    ws = wb.active
    ws.title = "Natijalar"

    headers = [
        "O'rin",
        "Ism-familiya",
        "To'g'ri",
        "Jami",
        "Foiz",
        "Xato savollar",
        "Shubhali holatlar",
        "Vaznli ball (1/2/3)",
        "Vaznli jami",
        "Vaznli %",
        "Daraja (A+/A/...)",
    ] + [f"{q}-savol" for q, _, _ in questions]
    ws.append(headers)
    for col in range(1, len(headers) + 1):
        _style_header_cell(ws.cell(row=1, column=col))

    for rank_idx, (orig_idx, sub) in enumerate(ordered, start=1):
        name = sub.student_name or "Noma'lum"
        score = float(sub.score or 0)
        total = float(sub.total or 0)
        pct = float(sub.percentage or 0)
        sub_key = sub.id if getattr(sub, "id", None) is not None else orig_idx
        adapt = rasch["per_submission"].get(
            sub_key,
            {
                "weighted_score": score,
                "weighted_total": total,
                "weighted_pct": pct,
                "grade_level": grade_badge(pct),
            },
        )

        wrong_list: list[str] = []
        if isinstance(sub.answers_json, dict):
            w = sub.answers_json.get("wrong", [])
            if isinstance(w, list):
                wrong_list = [str(x) for x in w]

        anomaly_parts: list[str] = []
        if isinstance(sub.anomalies_json, dict) and sub.anomalies_json:
            for k, v in sub.anomalies_json.items():
                if isinstance(v, list):
                    anomaly_parts.append(f"{k}({', '.join(str(x) for x in v)})")
                else:
                    anomaly_parts.append(f"{k}({v})")
        elif isinstance(sub.anomalies_json, list) and sub.anomalies_json:
            for a in sub.anomalies_json:
                if isinstance(a, dict):
                    anomaly_parts.append(f"{a.get('question', '?')}:{a.get('type', '')}")

        row: list[Any] = [
            rank_idx,
            name,
            _clean_num(score),
            _clean_num(total),
            round(pct, 2),
            ", ".join(wrong_list) if wrong_list else "—",
            "; ".join(anomaly_parts) if anomaly_parts else "—",
            _clean_num(adapt["weighted_score"]),
            _clean_num(adapt["weighted_total"]),
            round(float(adapt["weighted_pct"]), 2),
            adapt["grade_level"],
        ]
        sub_matrix = correctness.get(sub_key, {})
        row.extend(1 if sub_matrix.get(q) else 0 for q, _, _ in questions)

        ws.append(row)
        data_row = rank_idx + 1
        for col in range(1, len(headers) + 1):
            _style_data_cell(ws.cell(row=data_row, column=col))

        # Per-question 1/0 cells with green/red conditional colouring.
        for offset, (q, _, _) in enumerate(questions):
            cell = ws.cell(row=data_row, column=len(headers) - len(questions) + offset + 1)
            cell.fill = GREEN_FILL if sub_matrix.get(q) else RED_FILL
            cell.font = Font(color="006100" if sub_matrix.get(q) else "9C0006")
            cell.number_format = "0"

    last_data_row = len(ordered) + 1

    # Summary formulas (AVERAGE / MAX / MIN) below the ranked table.
    if ordered:
        summary_start = last_data_row + 2
        for idx, (label, func) in enumerate(
            [("O'rtacha", "AVERAGE"), ("Maksimal", "MAX"), ("Minimal", "MIN")]
        ):
            row_idx = summary_start + idx
            label_cell = ws.cell(row=row_idx, column=2, value=label)
            label_cell.font = Font(bold=True)
            for col in (3, 5, 8):
                letter = get_column_letter(col)
                cell = ws.cell(
                    row=row_idx,
                    column=col,
                    value=f"={func}({letter}2:{letter}{last_data_row})",
                )
                cell.font = Font(bold=True)
                cell.fill = SUMMARY_FILL
                cell.border = _THIN_BORDER
                cell.alignment = Alignment(horizontal="center")
            ws.cell(row=row_idx, column=1).fill = SUMMARY_FILL

    _auto_fit_columns(ws)
    ws.freeze_panes = "C2"

    # Second worksheet: Savollar tahlili
    ws2 = wb.create_sheet(title="Savollar tahlili")
    q_headers = [
        "Savol",
        "To'g'ri yechganlar (%)",
        "Berilgan ball (1 / 2 / 3)",
        "To'g'ri javoblar soni",
        "Xatolik darajasi (%)",
        "Eng ko'p uchraydigan xato",
    ]
    ws2.append(q_headers)
    for col in range(1, len(q_headers) + 1):
        _style_header_cell(ws2.cell(row=1, column=col))

    per_question = rasch["per_question"]
    analysis_pq = analysis["per_question"]
    for row_idx, (q, q_info) in enumerate(per_question.items(), start=2):
        item = analysis_pq.get(str(q), {})
        wrong_value = item.get("most_common_wrong")
        wrong_text = (
            f"{wrong_value} ({item.get('most_common_wrong_count', 0)} ta)"
            if wrong_value not in (None, "")
            else "—"
        )
        ws2.append(
            [
                str(q),
                round(float(q_info["solve_rate"]) * 100, 1),
                _clean_num(q_info["weight"]),
                int(q_info.get("correct_count", 0)),
                round(float(item.get("error_rate", 100.0 - float(q_info["solve_rate"]) * 100)), 1),
                wrong_text,
            ]
        )
        for col in range(1, len(q_headers) + 1):
            _style_data_cell(ws2.cell(row=row_idx, column=col))

        accuracy = float(q_info["solve_rate"]) * 100
        accuracy_cell = ws2.cell(row=row_idx, column=2)
        accuracy_cell.fill = GREEN_FILL if accuracy >= 70 else RED_FILL

    _auto_fit_columns(ws2)
    ws2.freeze_panes = "A2"

    output_path = str(output_path)
    wb.save(output_path)
    return output_path


# ---------------------------------------------------------------------------
# ZIP archive of annotated images
# ---------------------------------------------------------------------------


def export_exam_zip(
    exam: Any, submissions: list[Any], output_path: str | os.PathLike
) -> str:
    """Create a ZIP archive of all annotated JPG images for an exam.

    Archive entries use the canonical ``{score}_{total} - {student_name}.jpg``
    name and duplicate filenames are deduplicated (``... (2).jpg``). Only
    submissions whose ``annotated_image_path`` exists are included.
    """
    output_path = str(output_path)
    used: set[str] = set()
    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for sub in submissions:
            path = sub.annotated_image_path or ""
            if not path or not os.path.exists(path):
                continue

            source_ext = os.path.splitext(sub.renamed_filename or path)[1] or ".jpg"
            canonical = build_renamed_filename(
                float(sub.score or 0),
                float(sub.total or 0),
                str(sub.student_name or "Noma'lum"),
            )
            stem = os.path.splitext(canonical)[0]
            arcname = f"{stem}{source_ext}"
            counter = 2
            while arcname in used:
                arcname = f"{stem} ({counter}){source_ext}"
                counter += 1
            used.add(arcname)
            zf.write(path, arcname=arcname)
    return output_path


# ---------------------------------------------------------------------------
# Convenience: load submissions for an exam
# ---------------------------------------------------------------------------


async def load_exam_submissions(session: Any, exam_id: int) -> list[Any]:
    """Load all submissions for an exam (newest first)."""
    return await get_submissions_by_exam(session, exam_id=exam_id)


def format_group_statistics(
    group: Any,
    exams: list[Any],
    submissions_by_exam: dict[int, list[Any]],
) -> str:
    """Build an Uzbek summary of average scores and exam history per student in a group."""
    group_name_esc = html.escape(group.name)
    if not exams:
        return (
            f"📊 <b>Guruh statistikasi: {group_name_esc}</b>\n\n"
            "Bu guruhga hali imtihon biriktirilmagan."
        )

    student_records: dict[str, dict[str, Any]] = {}
    for canonical in group.roster_json or []:
        c = str(canonical).strip()
        if c:
            student_records[c] = {"scores": [], "pcts": [], "history": []}

    for ex in exams:
        subs = submissions_by_exam.get(ex.id, [])
        for sub in subs:
            name = (sub.student_name or "Noma'lum").strip()
            rec = student_records.setdefault(
                name, {"scores": [], "pcts": [], "history": []}
            )
            score = float(sub.score or 0)
            total = float(sub.total or 0)
            pct = float(sub.percentage or 0)
            rec["scores"].append(score)
            rec["pcts"].append(pct)
            s_str = str(int(score)) if score.is_integer() else f"{score:g}"
            t_str = str(int(total)) if total.is_integer() else f"{total:g}"
            rec["history"].append(f"{html.escape(ex.title)}: {s_str}/{t_str} ({pct}%)")

    lines = [
        f"📊 <b>Guruh statistikasi: {group_name_esc}</b>",
        f"Imtihonlar soni: {len(exams)}",
        "",
    ]

    # Sort students by average percentage desc, then name asc
    ranked = sorted(
        student_records.items(),
        key=lambda kv: (
            -(sum(kv[1]["pcts"]) / len(kv[1]["pcts"])) if kv[1]["pcts"] else 1.0,
            kv[0],
        ),
    )

    any_submissions = any(rec["pcts"] for _, rec in ranked)
    if not any_submissions:
        lines.append("Hali skanerlangan natijalar yo'q.")
        return "\n".join(lines)

    for idx, (name, rec) in enumerate(ranked, start=1):
        name_esc = html.escape(name)
        if not rec["pcts"]:
            lines.append(f"{idx}. {name_esc} — <i>hali topshirmagan</i>")
            continue
        avg_pct = round(sum(rec["pcts"]) / len(rec["pcts"]), 1)
        avg_score = round(sum(rec["scores"]) / len(rec["scores"]), 1)
        avg_s_str = str(int(avg_score)) if float(avg_score).is_integer() else f"{avg_score:g}"
        hist = "; ".join(rec["history"][-3:])
        lines.append(
            f"{idx}. <b>{name_esc}</b> — o'rtacha {avg_s_str} ball ({avg_pct}%)\n"
            f"   🗓 {hist}"
        )

    return "\n".join(lines)
