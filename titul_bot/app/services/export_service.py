"""Phase 4/11/12 — Group export service for Titul Varaq exam results.

Produces:
  * a formatted Uzbek ranking message ready to forward to a Telegram group,
  * a styled 2-sheet Excel (.xlsx) report with item analysis,
  * a ZIP archive of all annotated JPG images for an exam,
  * class analytics and re-grade summary cards.
"""

from __future__ import annotations

import html
import io
import math
import os
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.utils import get_column_letter

from app.db.repository import build_renamed_filename, get_submissions_by_exam
from app.services.rasch_service import (
    TIER_OSON,
    TIER_ORTA,
    TIER_QIYIN,
    UZBMB_NO_CERT_LABEL,
    build_correctness_matrix,
    compute_class_statistics,
    compute_distractor_alerts,
    compute_item_analysis,
    compute_rasch_1pl,
    compute_variant_fairness,
    is_milliy_sertifikat_45,
    list_exam_questions,
)
from app.services.roster_matcher import _normalize_name


# Excel fill palette shared by the ranked table.
GREEN_FILL = PatternFill("solid", fgColor="C6EFCE")
RED_FILL = PatternFill("solid", fgColor="FFC7CE")
AMBER_FILL = PatternFill("solid", fgColor="FFF2CC")
BLUE_FILL = PatternFill("solid", fgColor="D9E1F2")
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


def _sanitize_excel_value(val: Any) -> Any:
    """Sanitize a value for safe Excel cell insertion to prevent formula injection.

    Prepends a single quote to strings starting with ``=``, ``+``, ``-``, ``@``,
    tab/newline control chars, or leading whitespace followed by any formula
    trigger. Converts non-finite floats (``NaN``/``Inf``) to ``""``.
    """
    if val is None:
        return ""
    if isinstance(val, bool):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else ""
    if isinstance(val, int):
        return val
    s = str(val)
    if not s:
        return s
    stripped = s.lstrip()
    if s[0] in ("=", "+", "-", "@", "\t", "\r", "\n") or (
        stripped and stripped[0] in ("=", "+", "-", "@")
    ):
        return "'" + s
    return s


def _ordered_submissions(
    submissions: list[Any],
    *,
    use_rasch: bool = False,
    rasch: dict[str, Any] | None = None,
) -> list[tuple[int, Any]]:
    """Rank submissions by Rasch T-ball (45-q Milliy Sertifikat) or % (100% mode)."""
    if use_rasch and rasch and rasch.get("per_submission"):
        per_sub = rasch["per_submission"]
        return sorted(
            enumerate(submissions),
            key=lambda pair: (
                -float(
                    per_sub.get(
                        pair[1].id if getattr(pair[1], "id", None) is not None else pair[0],
                        {},
                    ).get("t_score", 0.0)
                ),
                -float(getattr(pair[1], "score", 0.0) or 0.0),
                str(getattr(pair[1], "student_name", "") or ""),
            ),
        )
    return sorted(
        enumerate(submissions),
        key=lambda pair: (
            -float(getattr(pair[1], "percentage", 0.0) or 0.0),
            -float(getattr(pair[1], "score", 0.0) or 0.0),
            str(getattr(pair[1], "student_name", "") or ""),
        ),
    )


# ---------------------------------------------------------------------------
# Ranking message (Uzbek)
# ---------------------------------------------------------------------------


def format_exam_results(exam: Any, submissions: list[Any]) -> str:
    """Build a mode-aware Uzbek ranking message for a Telegram chat.

    * **45-question Milliy Sertifikat**: ranked by UZBMB 1PL Rasch T-ball with
      tier breakdown, ``"Nima uchun [Daraja]?"`` reason, and Rasch β item stats.
    * **30-question DTM / Custom exam**: ranked by pure 100% percentage with
      clean ``🎯 X/N (Y%)`` and ``❌ Xato savollar: ...`` ONLY (zero Rasch text).
    """
    if not submissions:
        return (
            f"📊 <b>Natijalar: {html.escape(exam.title)}</b>\n"
            f"Guruh: {html.escape(exam.group_name or '—')}\n\n"
            "Hali hech qaysi varaq skanerlanmagan."
        )

    use_rasch = is_milliy_sertifikat_45(exam)
    answer_key = getattr(exam, "answer_key_json", None) or {}
    variants_map = exam.get_variants_map() if hasattr(exam, "get_variants_map") else None

    rasch: dict[str, Any] | None = None
    if use_rasch:
        rasch = compute_rasch_1pl(submissions, answer_key, variants_map=variants_map)
        ordered = _ordered_submissions(submissions, use_rasch=True, rasch=rasch)
    else:
        ordered = _ordered_submissions(submissions, use_rasch=False)

    lines = [
        f"📊 <b>Natijalar: {html.escape(exam.title)}</b>",
        f"Guruh: {html.escape(exam.group_name or '—')}",
        f"Jami: {len(ordered)} ta ish",
    ]
    if use_rasch and rasch and rasch.get("is_small_cohort"):
        lines.append(f"ℹ️ Kichik guruh rejimi (N={rasch['cohort_size']})")
    lines.append("")

    for rank_idx, (orig_idx, sub) in enumerate(ordered, start=1):
        name = html.escape(sub.student_name or "Noma'lum")
        score = float(sub.score or 0)
        total = float(sub.total or 0)
        pct = float(sub.percentage or 0)
        sub_key = sub.id if getattr(sub, "id", None) is not None else orig_idx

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

        if use_rasch and rasch:
            exp = rasch["per_submission"].get(sub_key)
            if exp:
                t_val = float(exp["t_score"])
                grade = html.escape(str(exp["grade"]))
                tiers = exp.get("tiers") or {}
                t_oson = html.escape(str((tiers.get(TIER_OSON) or {}).get("label", "0/0 (0%)")))
                t_orta = html.escape(str((tiers.get(TIER_ORTA) or {}).get("label", "0/0 (0%)")))
                t_qiyin = html.escape(str((tiers.get(TIER_QIYIN) or {}).get("label", "0/0 (0%)")))
                r_title = html.escape(str(exp["reason_title"]))
                r_text = html.escape(str(exp["reason_text"]))
                lines.append(
                    f"{rank_idx}. {name} — 🎯 {_fmt_num(exp['raw_score'])}/{_fmt_num(exp['total'])} "
                    f"({_fmt_num(exp['accuracy_pct'])}%) | Rash: <b>{t_val:.1f} ({grade})</b>{anomalies}"
                )
                lines.append(
                    f"   🟢 Oson: {t_oson} | 🟡 O'rta: {t_orta} | 🔴 Qiyin: {t_qiyin}"
                )
                lines.append(f"   💡 <b>{r_title}</b> {r_text}")
                if wrong and wrong != "—":
                    lines.append(f"   ❌ Xato savollar: {wrong}")
                continue

        lines.append(
            f"{rank_idx}. {name} — 🎯 {_fmt_num(score)}/{_fmt_num(total)} "
            f"({pct}%){anomalies}"
        )
        if wrong and wrong != "—":
            lines[-1] += f"\n   ❌ Xato savollar: {wrong}"

    if use_rasch and rasch and rasch.get("per_question"):
        hardest_rasch = sorted(
            rasch["per_question"].values(),
            key=lambda item: (-float(item["beta"]), float(item["solve_rate"])),
        )[:5]
        if hardest_rasch:
            lines.append("")
            lines.append("📉 <b>Eng qiyin savollar (Rash β):</b>")
            for h in hardest_rasch:
                q_esc = html.escape(str(h["question"]))
                acc = round(float(h["accuracy"]), 1)
                beta_v = float(h["beta"])
                tier_esc = html.escape(str(h["tier"]))
                lines.append(
                    f"• {q_esc}-savol: {acc}% to'g'ri (β={beta_v:+.2f}, {tier_esc})"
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
    variants_map = exam.get_variants_map() if hasattr(exam, "get_variants_map") else None
    stats = compute_class_statistics(submissions)
    analysis = compute_item_analysis(
        submissions, answer_key, variants_map=variants_map
    )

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

    fairness = compute_variant_fairness(submissions)
    if fairness.get("has_comparison"):
        lines.append("")
        lines.append("⚖️ <b>Variantlar taqqoslanishi:</b>")
        for v_key, v_info in fairness["variants"].items():
            lines.append(
                f"• V{html.escape(str(v_key))}: {v_info['count']} ta — "
                f"o'rtacha <b>{_fmt_num(v_info['mean_pct'])}%</b> "
                f"({_fmt_num(v_info['mean_score'])} ball)"
            )
        lines.append(f"• Qiyinlik farqi (Δ): <b>{_fmt_num(fairness['delta_pct'])}%</b>")

    if is_milliy_sertifikat_45(exam):
        rasch = compute_rasch_1pl(submissions, answer_key, variants_map=variants_map)
        t_scores = [float(v["t_score"]) for v in rasch["per_submission"].values()]
        mean_t = round(sum(t_scores) / len(t_scores), 1) if t_scores else 50.0
        pq = rasch.get("per_question") or {}
        n_oson = sum(1 for info in pq.values() if info["tier"] == TIER_OSON)
        n_orta = sum(1 for info in pq.values() if info["tier"] == TIER_ORTA)
        n_qiyin = sum(1 for info in pq.values() if info["tier"] == TIER_QIYIN)
        lines.append("")
        lines.append(f"📐 <b>UZBMB 1PL Rash:</b> o'rtacha T-ball <b>{mean_t:.1f}</b>")
        if pq:
            lines.append(
                f"🟢 Oson: {n_oson} ta | 🟡 O'rta: {n_orta} ta | 🔴 Qiyin: {n_qiyin} ta"
            )
        if rasch.get("is_small_cohort"):
            lines.append(f"ℹ️ Kichik guruh rejimi (N={rasch['cohort_size']})")

    alerts = compute_distractor_alerts(
        submissions, answer_key, variants_map=variants_map
    )
    if alerts:
        lines.append("")
        lines.append("🚨 <b>Kalit / distraktor ogohlantirishlari:</b>")
        for alert in alerts[:5]:
            lines.append(html.escape(str(alert["message"])))

    return "\n".join(lines)


def _lookup_progress_delta(
    student_name: str | None, progress_deltas: dict[str, float] | None
) -> float | None:
    """Resolve a student's percentage delta from a normalized-name map."""
    if not progress_deltas or not student_name:
        return None
    norm = _normalize_name(student_name)
    if norm in progress_deltas:
        return float(progress_deltas[norm])
    raw = str(student_name).strip()
    if raw in progress_deltas:
        return float(progress_deltas[raw])
    return None


def _format_delta_badge(delta: float | None, *, emoji: bool = True) -> str:
    if delta is None:
        return ""
    val = round(float(delta), 1)
    if val == 0.0:
        return ""
    sign = "+" if val > 0 else "-"
    num_s = _fmt_num(abs(val))
    if emoji:
        icon = "📈" if val > 0 else "📉"
        return f"{icon} {sign}{num_s}%"
    return f"{sign}{num_s}%"


def render_analytics_png(
    exam: Any,
    submissions: list[Any],
    output_path: str | os.PathLike | None = None,
) -> bytes:
    """Render a crisp high-DPI 2-panel Visual Analytics PNG chart via matplotlib (Agg).

    * Top panel: Score distribution histogram (split by V1 vs V2 when multi-variant).
    * Bottom panel: Per-question accuracy % bar chart (red < 40%, amber 40–70%, green >= 70%).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    answer_key = getattr(exam, "answer_key_json", None) or {}
    variants_map = exam.get_variants_map() if hasattr(exam, "get_variants_map") else None
    stats = compute_class_statistics(submissions)
    analysis = compute_item_analysis(
        submissions, answer_key, variants_map=variants_map
    )

    title_raw = str(getattr(exam, "title", "Imtihon") or "Imtihon").strip()
    group_raw = str(getattr(exam, "group_name", None) or "—").strip()

    fig, (ax_hist, ax_bar) = plt.subplots(
        2,
        1,
        figsize=(11.0, 8.2),
        dpi=150,
        gridspec_kw={"height_ratios": [1.0, 1.15]},
    )
    fig.patch.set_facecolor("#F8FAFC")

    try:
        fig.suptitle(
            f"{_truncate_text(title_raw, 48)}  |  Guruh: {_truncate_text(group_raw, 24)}",
            fontsize=14,
            fontweight="bold",
            color="#0F172A",
            y=0.975,
        )

        # ---- Top panel: Score distribution histogram -----------------------
        ax_hist.set_facecolor("#FFFFFF")
        bin_labels = ["0-20%", "21-40%", "41-60%", "61-80%", "81-100%"]
        x_idx = np.arange(len(bin_labels))

        def _bin_counts(subs_list: list[Any]) -> list[int]:
            counts = [0] * len(bin_labels)
            for s in subs_list:
                pct = max(0.0, min(100.0, float(getattr(s, "percentage", 0.0) or 0.0)))
                if pct <= 20:
                    counts[0] += 1
                elif pct <= 40:
                    counts[1] += 1
                elif pct <= 60:
                    counts[2] += 1
                elif pct <= 80:
                    counts[3] += 1
                else:
                    counts[4] += 1
            return counts

        grouped_by_var: dict[str, list[Any]] = {}
        for sub in submissions:
            rv = str(getattr(sub, "variant", "1") or "1").strip()
            vk = rv[1:] if rv.lower().startswith("v") and rv[1:].isdigit() else (rv or "1")
            grouped_by_var.setdefault(vk, []).append(sub)

        var_keys = sorted(
            grouped_by_var.keys(),
            key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
        )
        var_colors = {
            "1": "#2563EB",
            "2": "#7C3AED",
            "3": "#059669",
            "4": "#D97706",
        }

        if len(var_keys) >= 2:
            bar_w = min(0.36, 0.76 / len(var_keys))
            offsets = (np.arange(len(var_keys)) - (len(var_keys) - 1) / 2.0) * bar_w
            for idx_v, vk in enumerate(var_keys):
                counts = _bin_counts(grouped_by_var[vk])
                color = var_colors.get(vk, "#0284C7")
                bars = ax_hist.bar(
                    x_idx + offsets[idx_v],
                    counts,
                    width=bar_w * 0.92,
                    color=color,
                    alpha=0.90,
                    edgecolor="#FFFFFF",
                    linewidth=0.8,
                    label=f"Variant {vk} ({len(grouped_by_var[vk])} ta)",
                )
                for b in bars:
                    h_val = b.get_height()
                    if h_val > 0:
                        ax_hist.text(
                            b.get_x() + b.get_width() / 2.0,
                            h_val + 0.08,
                            str(int(h_val)),
                            ha="center",
                            va="bottom",
                            fontsize=8.5,
                            fontweight="bold",
                            color="#334155",
                        )
            ax_hist.legend(frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9)
        else:
            counts = _bin_counts(submissions)
            bars = ax_hist.bar(
                x_idx,
                counts,
                width=0.56,
                color="#0284C7",
                alpha=0.90,
                edgecolor="#FFFFFF",
                linewidth=1.0,
            )
            for b in bars:
                h_val = b.get_height()
                if h_val > 0:
                    ax_hist.text(
                        b.get_x() + b.get_width() / 2.0,
                        h_val + 0.08,
                        str(int(h_val)),
                        ha="center",
                        va="bottom",
                        fontsize=9,
                        fontweight="bold",
                        color="#1E293B",
                    )

        ax_hist.set_xticks(x_idx)
        ax_hist.set_xticklabels(bin_labels, fontsize=9.5, color="#1E293B")
        ax_hist.set_ylabel("O'quvchilar soni", fontsize=10, color="#334155", fontweight="bold")
        ax_hist.set_title(
            f"Ball taqsimoti  (Jami: {stats['count']} ta  |  "
            f"O'rtacha: {_fmt_num(stats['mean_pct'])}%  |  "
            f"Mediana: {_fmt_num(stats['median_pct'])}%)",
            fontsize=11,
            fontweight="bold",
            color="#1E293B",
            pad=10,
        )
        max_y = max(1, max((item["count"] for item in stats["distribution"]), default=1))
        ax_hist.set_ylim(0, max_y * 1.25 + 0.5)
        ax_hist.yaxis.grid(True, linestyle="--", alpha=0.45, color="#94A3B8")
        ax_hist.set_axisbelow(True)
        for spine in ("top", "right"):
            ax_hist.spines[spine].set_visible(False)

        # ---- Bottom panel: Per-question accuracy % bar chart ---------------
        ax_bar.set_facecolor("#FFFFFF")
        per_q = analysis.get("per_question") or {}
        if per_q:
            q_labels = list(per_q.keys())
            q_accs = [float(per_q[q]["accuracy"]) for q in q_labels]
            q_colors = [
                "#EF4444" if acc < 40.0 else ("#F59E0B" if acc < 70.0 else "#10B981")
                for acc in q_accs
            ]
            qx = np.arange(len(q_labels))
            bars_q = ax_bar.bar(
                qx,
                q_accs,
                width=0.72 if len(q_labels) <= 25 else 0.80,
                color=q_colors,
                edgecolor="#FFFFFF",
                linewidth=0.6,
            )
            ax_bar.axhline(40.0, color="#EF4444", linestyle="--", linewidth=1.0, alpha=0.65)
            ax_bar.axhline(70.0, color="#10B981", linestyle="--", linewidth=1.0, alpha=0.65)
            ax_bar.set_xticks(qx)
            tick_fs = 8.5 if len(q_labels) <= 20 else (7.0 if len(q_labels) <= 35 else 6.0)
            ax_bar.set_xticklabels(
                q_labels,
                fontsize=tick_fs,
                rotation=0 if len(q_labels) <= 18 else 45,
                ha="center" if len(q_labels) <= 18 else "right",
                color="#1E293B",
            )
            if len(q_labels) <= 20:
                for b, acc in zip(bars_q, q_accs, strict=False):
                    ax_bar.text(
                        b.get_x() + b.get_width() / 2.0,
                        min(103.0, acc + 2.0),
                        f"{int(round(acc))}%",
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                        color="#334155",
                        fontweight="bold",
                    )
        else:
            ax_bar.text(
                0.5,
                0.5,
                "Savollar bo'yicha ma'lumot mavjud emas",
                transform=ax_bar.transAxes,
                ha="center",
                va="center",
                fontsize=11,
                color="#64748B",
            )

        ax_bar.set_ylim(0, 112)
        ax_bar.set_ylabel("To'g'ri yechish (%)", fontsize=10, color="#334155", fontweight="bold")
        ax_bar.set_xlabel("Savol raqami", fontsize=9.5, color="#334155", fontweight="bold")
        ax_bar.set_title(
            "Savollar bo'yicha aniqlik  (Qizil < 40%  |  Sariq 40-70%  |  Yashil >= 70%)",
            fontsize=11,
            fontweight="bold",
            color="#1E293B",
            pad=10,
        )
        ax_bar.yaxis.grid(True, linestyle="--", alpha=0.45, color="#94A3B8")
        ax_bar.set_axisbelow(True)
        for spine in ("top", "right"):
            ax_bar.spines[spine].set_visible(False)

        fig.tight_layout(rect=(0.01, 0.01, 0.99, 0.94))
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, facecolor=fig.get_facecolor())
        png_bytes = buf.getvalue()
    finally:
        plt.close(fig)

    if output_path is not None:
        Path(output_path).write_bytes(png_bytes)
    return png_bytes


def format_regrade_summary(
    exam: Any, submissions: list[Any], updated_count: int | None = None
) -> str:
    """Summary shown after a one-tap bulk re-grade."""
    title = html.escape(exam.title)
    lines = ["🔄 <b>Qayta hisoblash yakunlandi</b>", f"📋 {title}"]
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


def _style_grade_cell(cell, grade: str) -> None:
    if grade in ("A+", "A"):
        cell.fill = GREEN_FILL
        cell.font = Font(bold=True, color="006100")
    elif grade in ("B+", "B"):
        cell.fill = BLUE_FILL
        cell.font = Font(bold=True, color="1F4E78")
    elif grade in ("C+", "C"):
        cell.fill = AMBER_FILL
        cell.font = Font(bold=True, color="7F6000")
    else:
        cell.fill = RED_FILL
        cell.font = Font(bold=True, color="9C0006")


def _style_tier_cell(cell, tier: str) -> None:
    if tier == TIER_OSON:
        cell.fill = GREEN_FILL
        cell.font = Font(bold=True, color="006100")
    elif tier == TIER_QIYIN:
        cell.fill = RED_FILL
        cell.font = Font(bold=True, color="9C0006")
    else:
        cell.fill = AMBER_FILL
        cell.font = Font(bold=True, color="7F6000")


def export_exam_excel(
    exam: Any,
    submissions: list[Any],
    output_path: str | os.PathLike,
    *,
    progress_deltas: dict[str, float] | None = None,
) -> str:
    """Export exam submissions to a mode-aware styled 2-sheet .xlsx report.

    * **45-question Milliy Sertifikat** (``is_milliy_sertifikat_45(exam)``):
      - ``Natijalar``: ranked by ``T-ball`` descending with Logit (θ), Z-ball,
        T-ball, official UZBMB ``Daraja (A+..C)``, ``Keyingi darajagacha``,
        ``Oson/O'rta/Qiyin (%)``, ``Nima uchun bu daraja?``, ``Xato savollar``,
        per-question ``1/0`` cells, and dynamic ``AVERAGE``/``MAX``/``MIN`` rows.
      - ``Savollar tahlili``: ``Savol``, ``To'g'ri (%)``,
        ``Rash qiyinligi (β logit)``, ``Toifa (Oson/O'rta/Qiyin)``,
        ``To'g'ri soni``, ``Xatolik (%)``, ``Eng ko'p xato`` + ``BarChart``.
    * **30-question DTM / Custom exam** (Pure 100% Mode):
      - ``Natijalar``: ranked by ``Foiz (100%)`` descending with clean 100%
        columns ONLY (zero Rasch/Logit/T-ball/Daraja columns), per-question
        ``1/0`` cells, and dynamic ``AVERAGE``/``MAX``/``MIN`` rows.
      - ``Savollar tahlili``: ``Savol``, ``To'g'ri (%)``, ``To'g'ri soni``,
        ``Xatolik (%)``, ``Eng ko'p xato`` + ``BarChart``.
    """
    use_rasch = is_milliy_sertifikat_45(exam)
    answer_key = getattr(exam, "answer_key_json", None) or {}
    variants_map = exam.get_variants_map() if hasattr(exam, "get_variants_map") else None
    has_deltas = bool(progress_deltas)

    rasch: dict[str, Any] | None = None
    if use_rasch:
        rasch = compute_rasch_1pl(submissions, answer_key, variants_map=variants_map)
        ordered = _ordered_submissions(submissions, use_rasch=True, rasch=rasch)
    else:
        ordered = _ordered_submissions(submissions, use_rasch=False)

    questions = list_exam_questions(answer_key)
    correctness = build_correctness_matrix(
        submissions, answer_key, variants_map=variants_map
    )
    analysis = compute_item_analysis(
        submissions, answer_key, variants_map=variants_map
    )

    wb = Workbook()
    ws = wb.active
    ws.title = "Natijalar"

    if use_rasch:
        base_headers = [
            "O'rin",
            "Ism-familiya",
            "Variant",
            "To'g'ri",
            "Jami",
            "Aniqlik (%)",
            "Rash Logit (θ)",
            "Z-ball",
            "T-ball",
            "Daraja (A+..C)",
            "Keyingi darajagacha",
            "Oson (%)",
            "O'rta (%)",
            "Qiyin (%)",
            "Nima uchun bu daraja?",
            "Xato savollar",
        ]
    else:
        base_headers = [
            "O'rin",
            "Ism-familiya",
            "Variant",
            "To'g'ri",
            "Jami",
            "Foiz (100%)",
            "Xato savollar",
        ]

    if has_deltas:
        base_headers.append("Dinamika")
    delta_col_idx = len(base_headers) if has_deltas else None
    headers = base_headers + [f"{q}-savol" for q, _, _ in questions]

    ws.append(headers)
    for col in range(1, len(headers) + 1):
        _style_header_cell(ws.cell(row=1, column=col))

    for rank_idx, (orig_idx, sub) in enumerate(ordered, start=1):
        raw_name = sub.student_name or "Noma'lum"
        name = _sanitize_excel_value(raw_name)
        score = float(sub.score or 0)
        total = float(sub.total or 0)
        pct = float(sub.percentage or 0)
        sub_key = sub.id if getattr(sub, "id", None) is not None else orig_idx

        wrong_list: list[str] = []
        if isinstance(sub.answers_json, dict):
            w = sub.answers_json.get("wrong", [])
            if isinstance(w, list):
                wrong_list = [str(x) for x in w]

        raw_var = str(getattr(sub, "variant", "1") or "1").strip()
        variant_label = _sanitize_excel_value(raw_var if raw_var.upper().startswith("V") else f"V{raw_var}")

        # Match against raw student name BEFORE Excel formula-injection sanitization
        delta_val = _lookup_progress_delta(raw_name, progress_deltas) if has_deltas else None
        if delta_val is None:
            delta_label = "—"
        elif round(delta_val, 1) == 0.0:
            delta_label = "0%"
        else:
            delta_label = _format_delta_badge(delta_val, emoji=False)

        if use_rasch and rasch is not None:
            exp = rasch["per_submission"].get(sub_key, {})
            tiers = exp.get("tiers") or {}
            row_wrong = exp.get("wrong_questions") if not wrong_list else wrong_list
            row: list[Any] = [
                rank_idx,
                name,
                variant_label,
                _clean_num(exp.get("raw_score", score)),
                _clean_num(exp.get("total", total)),
                round(float(exp.get("accuracy_pct", pct)), 1),
                round(float(exp.get("logit", 0.0)), 2),
                round(float(exp.get("z_score", 0.0)), 2),
                round(float(exp.get("t_score", 50.0)), 1),
                _sanitize_excel_value(str(exp.get("grade", UZBMB_NO_CERT_LABEL))),
                _sanitize_excel_value(str(exp.get("gap_text", "—"))),
                round(float((tiers.get(TIER_OSON) or {}).get("pct", 0.0)), 1),
                round(float((tiers.get(TIER_ORTA) or {}).get("pct", 0.0)), 1),
                round(float((tiers.get(TIER_QIYIN) or {}).get("pct", 0.0)), 1),
                _sanitize_excel_value(str(exp.get("reason_text", "—"))),
                _sanitize_excel_value(", ".join(str(x) for x in row_wrong) if row_wrong else "—"),
            ]
        else:
            row = [
                rank_idx,
                name,
                variant_label,
                _clean_num(score),
                _clean_num(total),
                round(pct, 2),
                _sanitize_excel_value(", ".join(wrong_list) if wrong_list else "—"),
            ]

        if has_deltas:
            row.append(delta_label)

        sub_matrix = correctness.get(sub_key, {})
        row.extend(1 if sub_matrix.get(q) else 0 for q, _, _ in questions)

        ws.append(row)
        data_row = rank_idx + 1
        for col in range(1, len(headers) + 1):
            _style_data_cell(ws.cell(row=data_row, column=col))

        if use_rasch:
            grade_cell = ws.cell(row=data_row, column=10)
            _style_grade_cell(grade_cell, str(grade_cell.value or ""))
            ws.cell(row=data_row, column=11).alignment = Alignment(
                horizontal="left", vertical="center", wrap_text=True
            )
            ws.cell(row=data_row, column=15).alignment = Alignment(
                horizontal="left", vertical="center", wrap_text=True
            )

        if delta_col_idx is not None:
            delta_cell = ws.cell(row=data_row, column=delta_col_idx)
            if delta_val is not None and round(delta_val, 1) > 0:
                delta_cell.fill = GREEN_FILL
                delta_cell.font = Font(bold=True, color="006100")
            elif delta_val is not None and round(delta_val, 1) < 0:
                delta_cell.fill = RED_FILL
                delta_cell.font = Font(bold=True, color="9C0006")

        # Per-question 1/0 cells with green/red conditional colouring.
        first_q_col = len(headers) - len(questions) + 1
        for offset, (q, _, _) in enumerate(questions):
            cell = ws.cell(row=data_row, column=first_q_col + offset)
            cell.fill = GREEN_FILL if sub_matrix.get(q) else RED_FILL
            cell.font = Font(color="006100" if sub_matrix.get(q) else "9C0006")
            cell.number_format = "0"

    last_data_row = len(ordered) + 1

    # Summary formulas (AVERAGE / MAX / MIN) below the ranked table.
    if ordered:
        summary_start = last_data_row + 2
        summary_cols = (4, 6, 7, 8, 9, 12, 13, 14) if use_rasch else (4, 6)
        for idx, (label, func) in enumerate(
            [("O'rtacha", "AVERAGE"), ("Maksimal", "MAX"), ("Minimal", "MIN")]
        ):
            row_idx = summary_start + idx
            label_cell = ws.cell(row=row_idx, column=2, value=label)
            label_cell.font = Font(bold=True)
            for col in summary_cols:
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
                cell.number_format = (
                    "0.0" if (use_rasch and col in (6, 9, 12, 13, 14)) else "0.00"
                )
            ws.cell(row=row_idx, column=1).fill = SUMMARY_FILL

        if use_rasch and rasch is not None and rasch.get("is_small_cohort"):
            note_row = summary_start + 4
            note_cell = ws.cell(
                row=note_row,
                column=2,
                value=(
                    f"ℹ️ Kichik guruh rejimi (N={rasch['cohort_size']} < 20): "
                    "gibrid referent stabilizator qo'llanildi."
                ),
            )
            note_cell.font = Font(italic=True, color="475569")

    _auto_fit_columns(ws, max_width=48 if use_rasch else 42)
    ws.freeze_panes = "C2"

    # Second worksheet: Savollar tahlili
    ws2 = wb.create_sheet(title="Savollar tahlili")
    analysis_pq = analysis["per_question"]

    if use_rasch:
        q_headers = [
            "Savol",
            "To'g'ri (%)",
            "Rash qiyinligi (β logit)",
            "Toifa (Oson/O'rta/Qiyin)",
            "To'g'ri soni",
            "Xatolik (%)",
            "Eng ko'p xato",
        ]
        ws2.append(q_headers)
        for col in range(1, len(q_headers) + 1):
            _style_header_cell(ws2.cell(row=1, column=col))

        per_question = (rasch or {}).get("per_question") or {}
        for row_idx, (q, q_info) in enumerate(per_question.items(), start=2):
            item = analysis_pq.get(str(q), {})
            wrong_value = item.get("most_common_wrong")
            wrong_text = _sanitize_excel_value(
                f"{wrong_value} ({item.get('most_common_wrong_count', 0)} ta)"
                if wrong_value not in (None, "")
                else "—"
            )
            acc_pct = round(float(q_info["accuracy"]), 1)
            err_pct = round(float(item.get("error_rate", 100.0 - acc_pct)), 1)
            tier = str(q_info["tier"])
            ws2.append(
                [
                    _sanitize_excel_value(str(q)),
                    acc_pct,
                    round(float(q_info["beta"]), 2),
                    _sanitize_excel_value(tier),
                    int(q_info.get("correct_count", 0)),
                    err_pct,
                    wrong_text,
                ]
            )
            for col in range(1, len(q_headers) + 1):
                _style_data_cell(ws2.cell(row=row_idx, column=col))

            ws2.cell(row=row_idx, column=2).fill = (
                GREEN_FILL if acc_pct >= 70.0 else RED_FILL
            )
            _style_tier_cell(ws2.cell(row=row_idx, column=4), tier)

        q_row_count = len(per_question)
        chart_anchor = "I2"
    else:
        q_headers = [
            "Savol",
            "To'g'ri (%)",
            "To'g'ri soni",
            "Xatolik (%)",
            "Eng ko'p xato",
        ]
        ws2.append(q_headers)
        for col in range(1, len(q_headers) + 1):
            _style_header_cell(ws2.cell(row=1, column=col))

        for row_idx, (q, _, _) in enumerate(questions, start=2):
            item = analysis_pq.get(str(q), {})
            wrong_value = item.get("most_common_wrong")
            wrong_text = _sanitize_excel_value(
                f"{wrong_value} ({item.get('most_common_wrong_count', 0)} ta)"
                if wrong_value not in (None, "")
                else "—"
            )
            acc_pct = round(float(item.get("accuracy", 0.0)), 1)
            err_pct = round(float(item.get("error_rate", 100.0 - acc_pct)), 1)
            ws2.append(
                [
                    _sanitize_excel_value(str(q)),
                    acc_pct,
                    int(item.get("correct_count", 0)),
                    err_pct,
                    wrong_text,
                ]
            )
            for col in range(1, len(q_headers) + 1):
                _style_data_cell(ws2.cell(row=row_idx, column=col))

            ws2.cell(row=row_idx, column=2).fill = (
                GREEN_FILL if acc_pct >= 70.0 else RED_FILL
            )

        q_row_count = len(questions) if analysis_pq else 0
        chart_anchor = "G2"

    _auto_fit_columns(ws2)
    ws2.freeze_panes = "A2"

    # Embedded native openpyxl BarChart showing per-question accuracy %
    if q_row_count > 0:
        last_q_row = q_row_count + 1
        chart = BarChart()
        chart.type = "col"
        chart.style = 10
        chart.title = "Savollar bo'yicha to'g'ri yechish (%)"
        chart.y_axis.title = "Aniqlik (%)"
        chart.x_axis.title = "Savol"
        chart.y_axis.scaling.min = 0
        chart.y_axis.scaling.max = 100
        data_ref = Reference(ws2, min_col=2, min_row=1, max_row=last_q_row)
        cats_ref = Reference(ws2, min_col=1, min_row=2, max_row=last_q_row)
        chart.add_data(data_ref, titles_from_data=True)
        chart.set_categories(cats_ref)
        chart.legend = None
        chart.width = 18
        chart.height = 10
        ws2.add_chart(chart, chart_anchor)

    output_path = str(output_path)
    wb.save(output_path)
    return output_path


# ---------------------------------------------------------------------------
# ZIP archive of annotated images
# ---------------------------------------------------------------------------


def _unique_zip_arcname(
    sub: Any, source_hint: str, used: set[str]
) -> str:
    """Build a canonical, deduplicated archive filename for a submission."""
    source_ext = os.path.splitext(sub.renamed_filename or source_hint)[1] or ".jpg"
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
    return arcname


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

            arcname = _unique_zip_arcname(sub, path, used)
            zf.write(path, arcname=arcname)
    return output_path


async def _download_telegram_file_to_path(
    bot: Any, file_id: str, destination: str
) -> bool:
    """Download a Telegram cloud file by ``file_id`` into ``destination``."""
    try:
        if hasattr(bot, "download"):
            await bot.download(file_id, destination=destination)
            if os.path.exists(destination) and os.path.getsize(destination) > 0:
                return True
    except Exception:  # noqa: BLE001 - fall back to get_file + download_file
        pass

    try:
        file_info = await bot.get_file(file_id)
        file_path = getattr(file_info, "file_path", None)
        if not file_path:
            return False
        buf = await bot.download_file(file_path)
        raw = buf.read() if hasattr(buf, "read") else bytes(buf)
        if not raw:
            return False
        with open(destination, "wb") as fh:
            fh.write(raw)
        return True
    except Exception:  # noqa: BLE001
        return False


async def export_exam_zip_async(
    exam: Any,
    submissions: list[Any],
    output_path: str | os.PathLike,
    *,
    bot: Any = None,
) -> tuple[str, int]:
    """Build a ZIP of annotated sheets using local files or on-demand Telegram ``file_id``s.

    Any files fetched from Telegram cloud storage are written into a
    ``tempfile.TemporaryDirectory`` that is guaranteed to be removed before
    this function returns, keeping the VPS disk clean.

    Returns ``(output_path, added_count)``.
    """
    import tempfile

    output_path = str(output_path)
    used: set[str] = set()
    added = 0

    with tempfile.TemporaryDirectory(prefix="titul_zip_dl_") as tmpdir:
        with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for idx, sub in enumerate(submissions):
                local_path = getattr(sub, "annotated_image_path", None) or ""
                if local_path and os.path.exists(local_path):
                    arcname = _unique_zip_arcname(sub, local_path, used)
                    zf.write(local_path, arcname=arcname)
                    added += 1
                    continue

                file_id = (getattr(sub, "telegram_file_id", None) or "").strip()
                if file_id and bot is not None:
                    ext = (
                        os.path.splitext(
                            getattr(sub, "renamed_filename", None) or ".jpg"
                        )[1]
                        or ".jpg"
                    )
                    tmp_file = os.path.join(tmpdir, f"sub_{idx}{ext}")
                    ok = await _download_telegram_file_to_path(bot, file_id, tmp_file)
                    if ok:
                        arcname = _unique_zip_arcname(sub, tmp_file, used)
                        zf.write(tmp_file, arcname=arcname)
                        added += 1

    return output_path, added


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


# ---------------------------------------------------------------------------
# Phase 3 — Visual PNG Leaderboard Poster & Distribution Captions
# ---------------------------------------------------------------------------

_FONT_CANDIDATES_BOLD = (
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/calibrib.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
)

_FONT_CANDIDATES_REGULAR = (
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/calibri.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
)


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a UTF-8 capable TrueType font with safe cross-platform fallback."""
    candidates = _FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REGULAR
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _truncate_text(text: str, max_chars: int) -> str:
    s = (text or "").strip()
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 1].rstrip() + "…"


def _rank_submissions_for_leaderboard(
    exam: Any, submissions: list[Any]
) -> list[Any]:
    """Return submissions ordered highest-to-lowest (matching Excel/results order)."""
    if is_milliy_sertifikat_45(exam):
        answer_key = getattr(exam, "answer_key_json", None) or {}
        variants_map = (
            exam.get_variants_map() if hasattr(exam, "get_variants_map") else None
        )
        rasch = compute_rasch_1pl(submissions, answer_key, variants_map=variants_map)
        ordered = _ordered_submissions(submissions, use_rasch=True, rasch=rasch)
    else:
        ordered = _ordered_submissions(submissions, use_rasch=False)
    return [sub for _, sub in ordered]


def render_leaderboard_png(
    exam: Any,
    submissions: list[Any],
    output_path: str | os.PathLike | None = None,
    *,
    max_rows: int = 25,
    progress_deltas: dict[str, float] | None = None,
) -> bytes:
    """Render a modern visual PNG Leaderboard Card using Pillow.

    Includes:
      * Dark slate header with exam title, group name, and participant count
      * Gold / Silver / Bronze rank badges for Top 3
      * Student names (full UTF-8 Uzbek), Variant pill (`V1`/`V2`), score &
        color-coded percentage bars
      * Class average footer strip
    Returns PNG bytes (and optionally writes to ``output_path``).
    """
    ranked = _rank_submissions_for_leaderboard(exam, submissions)
    stats = compute_class_statistics(ranked)
    visible = ranked[:max_rows]
    overflow = max(0, len(ranked) - len(visible))

    width = 1080
    header_h = 152
    pad_x = 36
    row_h = 66
    row_gap = 10
    body_top_pad = 24
    body_bot_pad = 24
    overflow_h = 36 if overflow > 0 else 0
    footer_h = 84

    rows_block_h = (
        len(visible) * row_h + max(0, len(visible) - 1) * row_gap
        if visible
        else 90
    )
    height = header_h + body_top_pad + rows_block_h + overflow_h + body_bot_pad + footer_h

    img = Image.new("RGB", (width, height), color=(241, 245, 249))
    draw = ImageDraw.Draw(img)

    f_title = _load_font(34, bold=True)
    f_subtitle = _load_font(20, bold=False)
    f_rank = _load_font(20, bold=True)
    f_name = _load_font(22, bold=True)
    f_var = _load_font(16, bold=True)
    f_score = _load_font(20, bold=True)
    f_pct = _load_font(18, bold=True)
    f_footer = _load_font(20, bold=True)

    # ---- Dark slate header -----------------------------------------------
    draw.rectangle([(0, 0), (width, header_h)], fill=(15, 23, 42))
    draw.rectangle([(0, 0), (width, 8)], fill=(56, 189, 248))

    title_str = _truncate_text(str(getattr(exam, "title", "Imtihon") or "Imtihon"), 40)
    group_str = str(getattr(exam, "group_name", None) or "—")
    draw.text((pad_x, 30), title_str, font=f_title, fill=(255, 255, 255))
    draw.text(
        (pad_x, 86),
        f"Guruh: {group_str}   •   Natijalar jadvali",
        font=f_subtitle,
        fill=(148, 163, 184),
    )

    # Participant pill on header right
    count_label = f"{len(ranked)} ta o'quvchi"
    bbox = draw.textbbox((0, 0), count_label, font=f_subtitle)
    pill_w = max(140, (bbox[2] - bbox[0]) + 36)
    pill_x2 = width - pad_x
    pill_x1 = pill_x2 - pill_w
    draw.rounded_rectangle(
        [(pill_x1, 48), (pill_x2, 92)],
        radius=22,
        fill=(30, 41, 59),
        outline=(56, 189, 248),
        width=2,
    )
    tx = pill_x1 + (pill_w - (bbox[2] - bbox[0])) // 2
    draw.text((tx, 58), count_label, font=f_subtitle, fill=(224, 242, 254))

    # ---- Ranked student rows ---------------------------------------------
    y = header_h + body_top_pad
    if not visible:
        draw.rounded_rectangle(
            [(pad_x, y), (width - pad_x, y + 80)],
            radius=14,
            fill=(255, 255, 255),
            outline=(226, 232, 240),
            width=2,
        )
        draw.text(
            (pad_x + 28, y + 26),
            "Hali natijalar mavjud emas.",
            font=f_name,
            fill=(100, 116, 139),
        )
        y += 90
    else:
        badge_palette = {
            1: ((245, 158, 11), (255, 255, 255)),   # Gold
            2: ((148, 163, 184), (255, 255, 255)),  # Silver
            3: ((205, 127, 50), (255, 255, 255)),   # Bronze
        }
        variant_palette = {
            "1": ((219, 234, 254), (29, 78, 216)),   # Blue
            "2": ((237, 233, 254), (109, 40, 217)),  # Violet
            "3": ((209, 250, 229), (4, 120, 87)),    # Emerald
            "4": ((254, 243, 199), (180, 83, 9)),    # Amber
        }

        for rank, sub in enumerate(visible, start=1):
            row_x1 = pad_x
            row_x2 = width - pad_x
            row_y1 = y
            row_y2 = y + row_h

            # Subtle highlight for Top 3 cards
            card_outline = (245, 158, 11) if rank == 1 else (226, 232, 240)
            card_bg = (255, 251, 235) if rank == 1 else (255, 255, 255)
            draw.rounded_rectangle(
                [(row_x1, row_y1), (row_x2, row_y2)],
                radius=14,
                fill=card_bg,
                outline=card_outline,
                width=2 if rank == 1 else 1,
            )

            # Rank circle badge
            cx, cy = row_x1 + 36, row_y1 + row_h // 2
            r = 20
            b_fill, b_txt = badge_palette.get(rank, ((226, 232, 240), (51, 65, 85)))
            draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], fill=b_fill)
            r_label = str(rank)
            rb = draw.textbbox((0, 0), r_label, font=f_rank)
            draw.text(
                (cx - (rb[2] - rb[0]) // 2, cy - (rb[3] - rb[1]) // 2 - 2),
                r_label,
                font=f_rank,
                fill=b_txt,
            )

            # Student name (+ optional compact progress delta tag)
            raw_student_name = str(getattr(sub, "student_name", None) or "Noma'lum")
            delta_val = _lookup_progress_delta(raw_student_name, progress_deltas)
            delta_tag = _format_delta_badge(delta_val, emoji=False)
            name_str = _truncate_text(raw_student_name, 22 if delta_tag else 26)
            draw.text(
                (row_x1 + 72, row_y1 + 19),
                name_str,
                font=f_name,
                fill=(15, 23, 42),
            )
            if delta_tag and delta_val is not None:
                nb = draw.textbbox((0, 0), name_str, font=f_name)
                dx1 = min(row_x1 + 412, row_x1 + 72 + (nb[2] - nb[0]) + 10)
                db = draw.textbbox((0, 0), delta_tag, font=f_var)
                dw = (db[2] - db[0]) + 14
                d_bg = (220, 252, 231) if delta_val > 0 else (254, 226, 226)
                d_fg = (21, 128, 61) if delta_val > 0 else (185, 28, 28)
                draw.rounded_rectangle(
                    [(dx1, row_y1 + 19), (dx1 + dw, row_y2 - 19)],
                    radius=8,
                    fill=d_bg,
                )
                draw.text((dx1 + 7, row_y1 + 24), delta_tag, font=f_var, fill=d_fg)

            # Variant pill badge (V1 / V2)
            raw_v = str(getattr(sub, "variant", "1") or "1").strip()
            v_num = raw_v[1:] if raw_v.lower().startswith("v") else raw_v
            v_fill, v_txt = variant_palette.get(v_num, ((226, 232, 240), (51, 65, 85)))
            vp_x1, vp_x2 = row_x1 + 495, row_x1 + 547
            vp_y1, vp_y2 = row_y1 + 18, row_y2 - 18
            draw.rounded_rectangle([(vp_x1, vp_y1), (vp_x2, vp_y2)], radius=10, fill=v_fill)
            v_label = f"V{v_num}"
            vb = draw.textbbox((0, 0), v_label, font=f_var)
            draw.text(
                (vp_x1 + (52 - (vb[2] - vb[0])) // 2, vp_y1 + 5),
                v_label,
                font=f_var,
                fill=v_txt,
            )

            # Score & percentage progress bar
            score_val = float(getattr(sub, "score", 0.0) or 0.0)
            total_val = float(getattr(sub, "total", 0.0) or 0.0)
            pct_val = max(0.0, min(100.0, float(getattr(sub, "percentage", 0.0) or 0.0)))

            score_str = f"{_fmt_num(score_val)}/{_fmt_num(total_val)}"
            draw.text(
                (row_x1 + 566, row_y1 + 20),
                score_str,
                font=f_score,
                fill=(30, 41, 59),
            )

            bar_x1, bar_x2 = row_x1 + 675, row_x2 - 108
            bar_y1, bar_y2 = row_y1 + 24, row_y1 + 42
            draw.rounded_rectangle(
                [(bar_x1, bar_y1), (bar_x2, bar_y2)],
                radius=9,
                fill=(226, 232, 240),
            )
            bar_fill_w = int(round((bar_x2 - bar_x1) * (pct_val / 100.0)))
            if pct_val >= 80.0:
                bar_color = (16, 185, 129)   # emerald
            elif pct_val >= 50.0:
                bar_color = (245, 158, 11)   # amber
            else:
                bar_color = (239, 68, 68)    # red
            if bar_fill_w >= 8:
                draw.rounded_rectangle(
                    [(bar_x1, bar_y1), (bar_x1 + bar_fill_w, bar_y2)],
                    radius=9,
                    fill=bar_color,
                )

            pct_str = f"{_fmt_num(round(pct_val, 1))}%"
            pb = draw.textbbox((0, 0), pct_str, font=f_pct)
            draw.text(
                (row_x2 - 20 - (pb[2] - pb[0]), row_y1 + 21),
                pct_str,
                font=f_pct,
                fill=bar_color,
            )

            y += row_h + row_gap

    if overflow > 0:
        draw.text(
            (pad_x + 12, y + 4),
            f"+ yana {overflow} ta o'quvchi (to'liq jadval Excel faylda)",
            font=f_subtitle,
            fill=(100, 116, 139),
        )

    # ---- Dark slate class-average footer ---------------------------------
    fy1 = height - footer_h
    draw.rectangle([(0, fy1), (width, height)], fill=(15, 23, 42))
    footer_text = (
        f"O'rtacha: {_fmt_num(stats['mean_pct'])}% ({_fmt_num(stats['mean_score'])} ball)   |   "
        f"Eng yuqori: {_fmt_num(stats['max_pct'])}%   |   "
        f"Jami: {stats['count']} ta"
    )
    fb = draw.textbbox((0, 0), footer_text, font=f_footer)
    draw.text(
        ((width - (fb[2] - fb[0])) // 2, fy1 + (footer_h - (fb[3] - fb[1])) // 2 - 2),
        footer_text,
        font=f_footer,
        fill=(226, 232, 240),
    )

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    png_bytes = buf.getvalue()
    if output_path is not None:
        Path(output_path).write_bytes(png_bytes)
    return png_bytes


def format_group_leaderboard_caption(
    exam: Any,
    submissions: list[Any],
    *,
    max_listed: int = 15,
    progress_deltas: dict[str, float] | None = None,
) -> str:
    """Compact Uzbek HTML caption for a Telegram group leaderboard photo (<= 1020 chars).

    Reserves space for the header and class-stats footer so neither HTML tags
    nor the summary stats are ever cut mid-line.
    """
    ranked = _rank_submissions_for_leaderboard(exam, submissions)
    stats = compute_class_statistics(ranked)
    title = html.escape(str(getattr(exam, "title", "Imtihon") or "Imtihon"))
    group = html.escape(str(getattr(exam, "group_name", None) or "—"))

    header_lines = [
        f"🏆 <b>{title}</b>",
        f"👥 Guruh: {group}",
        "",
    ]
    footer_lines = [
        "",
        f"📊 O'rtacha: <b>{_fmt_num(stats['mean_pct'])}%</b> | "
        f"Eng yuqori: <b>{_fmt_num(stats['max_pct'])}%</b> | "
        f"Jami: <b>{stats['count']}</b> ta",
    ]
    medals = {1: "🥇", 2: "🥈", 3: "🥉"}
    body_lines: list[str] = []
    shown = 0
    for rank, sub in enumerate(ranked[:max_listed], start=1):
        prefix = medals.get(rank, f"{rank}.")
        raw_name = str(getattr(sub, "student_name", None) or "Noma'lum")
        name = html.escape(raw_name)
        raw_v = str(getattr(sub, "variant", "1") or "1").strip()
        v_tag = raw_v if raw_v.upper().startswith("V") else f"V{raw_v}"
        delta_val = _lookup_progress_delta(raw_name, progress_deltas)
        delta_str = _format_delta_badge(delta_val, emoji=True)
        delta_part = f" {delta_str}" if delta_str else ""
        candidate = (
            f"{prefix} {name} ({v_tag}) — "
            f"<b>{_fmt_num(sub.score)}/{_fmt_num(sub.total)}</b> "
            f"({_fmt_num(sub.percentage)}%){delta_part}"
        )
        remaining = len(ranked) - rank
        overflow_preview = (
            [f"… va yana {remaining} ta o'quvchi"] if remaining > 0 else []
        )
        trial = "\n".join(header_lines + body_lines + [candidate] + overflow_preview + footer_lines)
        if len(trial) > 1020:
            break
        body_lines.append(candidate)
        shown = rank

    remaining_final = len(ranked) - shown
    if remaining_final > 0:
        body_lines.append(f"… va yana {remaining_final} ta o'quvchi")

    return "\n".join(header_lines + body_lines + footer_lines)


def format_student_personal_result(
    exam: Any,
    submission: Any,
    *,
    rank: int,
    total_students: int,
    rasch_explanation: dict[str, Any] | None = None,
) -> str:
    """Personal Uzbek HTML result message sent directly to one student."""
    from app.bot.result_format import compress_ranges, safe_caption

    title = html.escape(str(getattr(exam, "title", "Imtihon") or "Imtihon"))
    group = html.escape(str(getattr(exam, "group_name", None) or "—"))
    name = html.escape(str(getattr(submission, "student_name", None) or "O'quvchi"))
    raw_v = str(getattr(submission, "variant", "1") or "1").strip()
    v_str = raw_v[1:] if raw_v.lower().startswith("v") else raw_v

    score = float(getattr(submission, "score", 0.0) or 0.0)
    total = float(getattr(submission, "total", 0.0) or 0.0)
    pct = float(getattr(submission, "percentage", 0.0) or 0.0)

    wrong_qs = []
    if isinstance(getattr(submission, "answers_json", None), dict):
        wrong_qs = list(submission.answers_json.get("wrong") or [])

    use_rasch = is_milliy_sertifikat_45(exam) and bool(rasch_explanation)
    score_line = f"🎯 {_fmt_num(score)}/{_fmt_num(total)} ({_fmt_num(pct)}%)"
    if use_rasch and rasch_explanation:
        t_val = float(rasch_explanation.get("t_score", 0.0))
        grade = html.escape(str(rasch_explanation.get("grade") or ""))
        score_line += f" | Rash: <b>{t_val:.1f} ({grade})</b>"

    lines = [
        f"📋 <b>{title}</b> ({group})",
        f"👤 {name}",
        f"📄 Variant: <b>{html.escape(v_str)}</b>",
        score_line,
        f"🏆 O'rin: <b>{rank}/{total_students}</b>",
    ]
    if use_rasch and rasch_explanation:
        tiers = rasch_explanation.get("tiers") or {}
        if tiers:
            t_oson = html.escape(str((tiers.get(TIER_OSON) or {}).get("label", "0/0 (0%)")))
            t_orta = html.escape(str((tiers.get(TIER_ORTA) or {}).get("label", "0/0 (0%)")))
            t_qiyin = html.escape(str((tiers.get(TIER_QIYIN) or {}).get("label", "0/0 (0%)")))
            lines.append(f"🟢 Oson: {t_oson} | 🟡 O'rta: {t_orta} | 🔴 Qiyin: {t_qiyin}")
        r_title = html.escape(str(rasch_explanation.get("reason_title") or ""))
        r_text = html.escape(str(rasch_explanation.get("reason_text") or ""))
        if r_text:
            lines.append(f"💡 <b>{r_title}</b> {r_text}")
        if rasch_explanation.get("is_small_cohort"):
            lines.append(f"ℹ️ Kichik guruh rejimi (N={rasch_explanation.get('cohort_size', 0)})")

    if wrong_qs:
        lines.append(f"❌ Xato savollar: {html.escape(compress_ranges(wrong_qs))}")
    else:
        lines.append("✨ Barcha javoblar to'g'ri! Barakalla!")

    return safe_caption("\n".join(lines))
