"""Phase 4 — Group export service for Titul Varaq exam results.

Produces:
  * a formatted Uzbek ranking message ready to forward to a Telegram group,
  * a styled Excel (.xlsx) table,
  * a ZIP archive of all annotated JPG images for an exam.
"""

from __future__ import annotations

import html
import io
import os
import zipfile
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.utils import get_column_letter

from app.db.repository import get_submissions_by_exam
from app.services.rasch_service import compute_adaptive_group_scores, grade_badge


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

    def _fmt_num(val: float) -> str:
        return str(int(val)) if float(val).is_integer() else f"{val:g}"

    # Sort students by weighted_pct when N >= 2 and adaptive questions exist,
    # breaking ties by raw score; otherwise sort by raw score.
    if len(submissions) >= 2 and has_adaptive:
        ordered = sorted(
            enumerate(submissions),
            key=lambda pair: (
                -rasch["per_submission"][
                    pair[1].id if getattr(pair[1], "id", None) is not None else pair[0]
                ]["weighted_pct"],
                -float(pair[1].score or 0),
                str(pair[1].student_name or ""),
            ),
        )
    else:
        ordered = sorted(
            enumerate(submissions),
            key=lambda pair: (
                -float(pair[1].score or 0),
                str(pair[1].student_name or ""),
            ),
        )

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
# Excel export
# ---------------------------------------------------------------------------


def _style_header_cell(cell) -> None:
    cell.font = Font(bold=True, color="FFFFFF", size=11)
    cell.fill = PatternFill("solid", fgColor="1F4E78")
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border = Border(
        left=Side(style="thin", color="999999"),
        right=Side(style="thin", color="999999"),
        top=Side(style="thin", color="999999"),
        bottom=Side(style="thin", color="999999"),
    )


def export_exam_excel(
    exam: Any, submissions: list[Any], output_path: str | os.PathLike
) -> str:
    """Export exam submissions to a styled .xlsx file.

    Returns the path to the saved file.
    """
    answer_key = getattr(exam, "answer_key_json", None) or {}
    rasch = compute_adaptive_group_scores(submissions, answer_key)
    has_adaptive = bool(rasch["per_question"])

    if len(submissions) >= 2 and has_adaptive:
        ordered = sorted(
            enumerate(submissions),
            key=lambda pair: (
                -rasch["per_submission"][
                    pair[1].id if getattr(pair[1], "id", None) is not None else pair[0]
                ]["weighted_pct"],
                -float(pair[1].score or 0),
                str(pair[1].student_name or ""),
            ),
        )
    else:
        ordered = sorted(
            enumerate(submissions),
            key=lambda pair: (
                -float(pair[1].score or 0),
                str(pair[1].student_name or ""),
            ),
        )

    wb = Workbook()
    ws = wb.active
    ws.title = f"{exam.title[:31]}"  # sheet name max 31 chars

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
    ]
    ws.append(headers)
    for col in range(1, len(headers) + 1):
        _style_header_cell(ws.cell(row=1, column=col))

    def _clean_num(val: float) -> int | float:
        return int(val) if float(val).is_integer() else round(float(val), 2)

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

        row = [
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
        ws.append(row)
        for col in range(1, len(headers) + 1):
            cell = ws.cell(row=rank_idx + 1, column=col)
            cell.border = Border(
                left=Side(style="thin", color="999999"),
                right=Side(style="thin", color="999999"),
                top=Side(style="thin", color="999999"),
                bottom=Side(style="thin", color="999999"),
            )
            cell.alignment = Alignment(
                horizontal="center", vertical="center", wrap_text=True
            )

    # Column widths
    widths = [8, 26, 10, 8, 10, 22, 28, 18, 12, 12, 16]
    for col, width in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(col)].width = width

    ws.freeze_panes = "A2"

    # Second worksheet: Savollar tahlili
    ws2 = wb.create_sheet(title="Savollar tahlili")
    q_headers = ["Savol", "To'g'ri yechganlar (%)", "Berilgan ball (1 / 2 / 3)"]
    ws2.append(q_headers)
    for col in range(1, len(q_headers) + 1):
        _style_header_cell(ws2.cell(row=1, column=col))

    for row_idx, (q, q_info) in enumerate(rasch["per_question"].items(), start=2):
        ws2.append(
            [
                str(q),
                round(float(q_info["solve_rate"]) * 100, 1),
                _clean_num(q_info["weight"]),
            ]
        )
        for col in range(1, len(q_headers) + 1):
            cell = ws2.cell(row=row_idx, column=col)
            cell.border = Border(
                left=Side(style="thin", color="999999"),
                right=Side(style="thin", color="999999"),
                top=Side(style="thin", color="999999"),
                bottom=Side(style="thin", color="999999"),
            )
            cell.alignment = Alignment(horizontal="center", vertical="center")

    for col, width in enumerate([14, 24, 24], start=1):
        ws2.column_dimensions[get_column_letter(col)].width = width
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

    Only submissions that have an ``annotated_image_path`` pointing to an
    existing file are included. Returns the path to the saved ZIP file.
    """
    output_path = str(output_path)
    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for sub in submissions:
            path = sub.annotated_image_path or ""
            if not path or not os.path.exists(path):
                continue
            # Prefer the auto-renamed filename for the archive entry
            arcname = sub.renamed_filename or os.path.basename(path)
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
