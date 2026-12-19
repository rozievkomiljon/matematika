"""Professional 2-page Uzbek PDF exam report generator (ReportLab + matplotlib Agg).

Design inspired by modern mock-exam result sheets (e.g. ``147-MOCK.pdf``):
  * **Page 1+** (auto-paginated for 30–40+ students with repeating table header):
      - Center / Teacher header strip + date
      - Deep navy title banner: ``<IMTIHON NOMI> TEST NATIJALARI`` + mode subtitle
      - Ranked student table:
          * 45-question Milliy Sertifikat (Rasch): ``№``, ``Ism Familiya``, ``V``,
            ``Yopiq`` / ``Ochiq`` (when present), ``Ball``, color-coded ``Baho``,
            ``Foiz``, ``T-ball``
          * 30-question / 100% mode: ``№``, ``Ism Familiya``, ``V``, ``To'g'ri``,
            ``Xato``, ``Jami``, ``Foiz``, color-coded ``Baho``
  * **Last Page (Statistika va Tahlil)**:
      - ``Markaz statistikasi`` — 4 KPI cards (``O'quvchilar soni``, ``O'rtacha ball``,
        ``Eng yuqori ball``, ``Mediana``)
      - ``Savollar bo'yicha to'g'ri javoblar ulushi`` — color-coded bar chart
        (green >=70%, blue 40–70%, orange 15–40%, red <15%) with dashed black
        average reference line
      - 3-column analysis cards: ``Eng qiyin savollar``,
        ``O'rtachadan ortda qolgan``, ``O'rtachadan ustun``
      - Closing summary card + exact ``1 / N`` page numbers on every page

Lightweight for the 700 MB VPS: zero Chromium/Playwright, strict ``plt.close(fig)``
and ``BytesIO`` cleanup, full Uzbek Latin Unicode via ``DejaVuSans`` TTF.
"""

from __future__ import annotations

import io
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as pdf_canvas
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.services.rasch_service import (
    UZBMB_NO_CERT_LABEL,
    compute_class_statistics,
    compute_item_analysis,
    compute_rasch_1pl,
    grade_badge,
    is_milliy_sertifikat_45,
    list_exam_questions,
)

# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------

NAVY = colors.HexColor("#0F172A")
NAVY_MID = colors.HexColor("#1E3A5F")
CYAN_ACCENT = colors.HexColor("#38BDF8")
SLATE = colors.HexColor("#475569")
MUTED = colors.HexColor("#64748B")
BORDER = colors.HexColor("#CBD5E1")
LIGHT_BG = colors.HexColor("#F8FAFC")
ZEBRA_BG = colors.HexColor("#F1F5F9")
WHITE = colors.white

# Grade badge colors (bg, text)
_GRADE_COLORS: dict[str, tuple[colors.Color, colors.Color]] = {
    "A+": (colors.HexColor("#059669"), WHITE),
    "A": (colors.HexColor("#10B981"), WHITE),
    "B+": (colors.HexColor("#2563EB"), WHITE),
    "B": (colors.HexColor("#3B82F6"), WHITE),
    "C+": (colors.HexColor("#EA580C"), WHITE),
    "C": (colors.HexColor("#EAB308"), colors.HexColor("#1E293B")),
    "NC": (colors.HexColor("#DC2626"), WHITE),
    "-": (colors.HexColor("#DC2626"), WHITE),
    UZBMB_NO_CERT_LABEL: (colors.HexColor("#DC2626"), WHITE),
}

_FONT_CANDIDATES: list[tuple[str, str]] = [
    # Linux (VPS Debian/Ubuntu) — guaranteed full Uzbek Latin Unicode
    (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ),
    (
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ),
    (
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ),
    # Windows local development
    ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/segoeuib.ttf"),
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    ("C:/Windows/Fonts/calibri.ttf", "C:/Windows/Fonts/calibrib.ttf"),
]

_FONT_LOCK = threading.Lock()
_FONTS_REGISTERED: tuple[str, str] | None = None


def _ensure_unicode_fonts() -> tuple[str, str]:
    """Register Unicode TrueType font pair once for Uzbek Latin glyphs."""
    global _FONTS_REGISTERED
    if _FONTS_REGISTERED is not None:
        return _FONTS_REGISTERED
    with _FONT_LOCK:
        if _FONTS_REGISTERED is not None:
            return _FONTS_REGISTERED
        for reg_path, bold_path in _FONT_CANDIDATES:
            if os.path.exists(reg_path) and os.path.exists(bold_path):
                try:
                    pdfmetrics.registerFont(TTFont("TitulSans", reg_path))
                    pdfmetrics.registerFont(TTFont("TitulSans-Bold", bold_path))
                    pdfmetrics.registerFontFamily(
                        "TitulSans",
                        normal="TitulSans",
                        bold="TitulSans-Bold",
                    )
                    _FONTS_REGISTERED = ("TitulSans", "TitulSans-Bold")
                    return _FONTS_REGISTERED
                except Exception:  # noqa: BLE001
                    continue
        # Fallback if no TTF is present on system
        _FONTS_REGISTERED = ("Helvetica", "Helvetica-Bold")
        return _FONTS_REGISTERED


def _fmt_num(val: Any) -> str:
    try:
        n = float(val)
    except (TypeError, ValueError):
        return str(val)
    return str(int(n)) if n.is_integer() else f"{n:.1f}"


def _esc(val: Any) -> str:
    """Escape XML/ReportLab markup characters cleanly."""
    s = str(val if val is not None else "")
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _short_grade(grade: str) -> str:
    g = (grade or "").strip()
    if g == UZBMB_NO_CERT_LABEL:
        return "NC"
    return g or "—"


def _count_closed_open_correct(
    sub: Any, closed_qs: set[str], open_qs: set[str]
) -> tuple[int, int]:
    """Compute student's closed and open correct counts using ``answers_json``."""
    ans_json = getattr(sub, "answers_json", None)
    if not isinstance(ans_json, dict):
        return 0, 0
    wrong = {str(w) for w in (ans_json.get("wrong") or [])}
    c_ok = sum(1 for q in closed_qs if q not in wrong)
    o_ok = sum(1 for q in open_qs if q not in wrong)
    return c_ok, o_ok


class _NumberedCanvas(pdf_canvas.Canvas):
    """Two-pass canvas printing ``1 / N`` footer page numbers and subtle rule."""

    def __init__(self, *args, font_name: str = "TitulSans", footer_left: str = "", **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict] = []
        self._font_name = font_name
        self._footer_left = footer_left

    def showPage(self):  # noqa: N802
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_footer(total_pages)
            super().showPage()
        super().save()

    def _draw_footer(self, total_pages: int) -> None:
        width, _ = A4
        self.saveState()
        self.setStrokeColor(BORDER)
        self.setLineWidth(0.6)
        self.line(14 * mm, 13 * mm, width - 14 * mm, 13 * mm)
        self.setFont(self._font_name, 8)
        self.setFillColor(MUTED)
        if self._footer_left:
            self.drawString(14 * mm, 8.5 * mm, self._footer_left)
        self.drawRightString(width - 14 * mm, 8.5 * mm, f"{self._pageNumber} / {total_pages}")
        self.restoreState()


def _render_question_accuracy_chart_png(
    per_question: dict[str, dict[str, Any]],
    *,
    avg_line_pct: float,
    avg_line_label: str = "O'rtacha",
) -> bytes:
    """Render a crisp color-coded bar chart PNG via matplotlib (Agg).

    Colors:
      * Green  (`#10B981`): ``>= 70%``
      * Blue   (`#3B82F6`): ``40% – <70%``
      * Orange (`#F97316`): ``15% – <40%``
      * Red    (`#EF4444`): ``< 15%``
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(8.6, 3.6), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    try:
        ax.set_facecolor("#F8FAFC")
        if per_question:
            labels = list(per_question.keys())
            accs = [float(per_question[q].get("accuracy", 0.0)) for q in labels]
            bar_colors = []
            for a in accs:
                if a >= 70.0:
                    bar_colors.append("#10B981")
                elif a >= 40.0:
                    bar_colors.append("#3B82F6")
                elif a >= 15.0:
                    bar_colors.append("#F97316")
                else:
                    bar_colors.append("#EF4444")

            xs = np.arange(len(labels))
            width = 0.78 if len(labels) <= 35 else 0.84
            bars = ax.bar(xs, accs, width=width, color=bar_colors, edgecolor="#FFFFFF", linewidth=0.4)

            ax.axhline(
                avg_line_pct,
                color="#0F172A",
                linestyle="--",
                linewidth=1.35,
                label=f"{avg_line_label}: {avg_line_pct:.1f}%",
            )
            ax.set_xticks(xs)
            fs = 7.5 if len(labels) <= 22 else (6.0 if len(labels) <= 36 else 4.9)
            ax.set_xticklabels(
                labels,
                fontsize=fs,
                rotation=0 if len(labels) <= 20 else 55,
                ha="center" if len(labels) <= 20 else "right",
                color="#1E293B",
            )
            if len(labels) <= 18:
                for b, acc in zip(bars, accs, strict=False):
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        min(104.0, acc + 2.0),
                        f"{int(round(acc))}%",
                        ha="center",
                        va="bottom",
                        fontsize=6.5,
                        color="#1E293B",
                        fontweight="bold",
                    )

            from matplotlib.patches import Patch

            legend_handles = [
                Patch(facecolor="#10B981", label="70%+"),
                Patch(facecolor="#3B82F6", label="40–70%"),
                Patch(facecolor="#F97316", label="15–40%"),
                Patch(facecolor="#EF4444", label="<15%"),
                plt.Line2D([0], [0], color="#0F172A", linestyle="--", lw=1.3, label=f"{avg_line_label}: {avg_line_pct:.1f}%"),
            ]
            ax.legend(
                handles=legend_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 1.15),
                ncol=5,
                frameon=False,
                fontsize=7.3,
            )
        else:
            ax.text(
                0.5,
                0.5,
                "Savollar bo'yicha ma'lumot mavjud emas",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=10,
                color="#64748B",
            )

        ax.set_ylim(0, 110)
        ax.set_ylabel("To'g'ri ulush (%)", fontsize=8.5, fontweight="bold", color="#334155")
        ax.yaxis.grid(True, linestyle=":", alpha=0.55, color="#94A3B8")
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=160, facecolor="#FFFFFF")
        return buf.getvalue()
    finally:
        plt.close(fig)


def generate_exam_pdf_report(
    exam: Any,
    submissions: list[Any],
    output_path: str | os.PathLike,
    *,
    center_name: str | None = None,
    teacher_name: str | None = None,
    benchmark_avg_pct: float | None = None,
) -> str:
    """Generate a styled 2-page (auto-paginated for 30–40+ students) PDF report.

    Returns ``str(output_path)``. Caller should write inside a
    ``tempfile.TemporaryDirectory`` for Zero-Disk VPS hygiene.
    """
    font_reg, font_bold = _ensure_unicode_fonts()
    use_rasch = is_milliy_sertifikat_45(exam)
    answer_key = getattr(exam, "answer_key_json", None) or {}
    variants_map = exam.get_variants_map() if hasattr(exam, "get_variants_map") else None
    questions = list_exam_questions(answer_key)
    closed_qs = {q for q, _, is_c in questions if is_c}
    open_qs = {q for q, _, is_c in questions if not is_c}

    stats = compute_class_statistics(submissions)
    analysis = compute_item_analysis(submissions, answer_key, variants_map=variants_map)
    rasch = (
        compute_rasch_1pl(submissions, answer_key, variants_map=variants_map)
        if use_rasch and submissions
        else None
    )

    # Sort submissions descending by Rasch T-score (45-q) or % (30-q / 100%)
    if use_rasch and rasch is not None:
        per_sub = rasch["per_submission"]
        ordered = sorted(
            enumerate(submissions),
            key=lambda p: (
                -float(per_sub.get(p[1].id if getattr(p[1], "id", None) is not None else p[0], {}).get("t_score", 0.0)),
                -float(getattr(p[1], "score", 0.0) or 0.0),
                str(getattr(p[1], "student_name", "") or ""),
            ),
        )
    else:
        ordered = sorted(
            enumerate(submissions),
            key=lambda p: (
                -float(getattr(p[1], "percentage", 0.0) or 0.0),
                -float(getattr(p[1], "score", 0.0) or 0.0),
                str(getattr(p[1], "student_name", "") or ""),
            ),
        )

    title_raw = str(getattr(exam, "title", "Imtihon") or "Imtihon").strip()
    group_raw = str(getattr(exam, "group_name", None) or "").strip()
    org_line = (center_name or teacher_name or "Titul Varaq — Matematika markazi").strip()
    date_str = datetime.now().strftime("%d.%m.%Y")
    total_q_count = len(closed_qs) + len(open_qs) or int(getattr(exam, "closed_count", 0) or 0) + int(getattr(exam, "open_count", 0) or 0)
    mode_subtitle = (
        "Milliy sertifikat formatida (UZBMB 1PL Rash)"
        if use_rasch
        else f"{total_q_count or 30} talik test formatida (100%)"
    )

    # Text styles
    s_org = ParagraphStyle("Org", fontName=font_bold, fontSize=9.5, textColor=NAVY_MID, alignment=TA_LEFT)
    s_date = ParagraphStyle("Date", fontName=font_reg, fontSize=8.5, textColor=MUTED, alignment=TA_RIGHT)
    s_banner_title = ParagraphStyle("BannerTitle", fontName=font_bold, fontSize=15.5, leading=19, textColor=WHITE, alignment=TA_CENTER)
    s_banner_sub = ParagraphStyle("BannerSub", fontName=font_reg, fontSize=9.5, leading=13, textColor=CYAN_ACCENT, alignment=TA_CENTER)
    s_sec_title = ParagraphStyle("SecTitle", fontName=font_bold, fontSize=13, leading=16, textColor=NAVY, alignment=TA_LEFT, spaceBefore=2, spaceAfter=6)
    s_sub_title = ParagraphStyle("SubTitle", fontName=font_bold, fontSize=10.5, leading=13, textColor=NAVY_MID, alignment=TA_LEFT, spaceBefore=6, spaceAfter=4)
    s_cell_name = ParagraphStyle("CellName", fontName=font_reg, fontSize=8.5, leading=10.5, textColor=NAVY, alignment=TA_LEFT)
    s_kpi_lbl = ParagraphStyle("KpiLbl", fontName=font_reg, fontSize=8.2, leading=10, textColor=MUTED, alignment=TA_CENTER)
    s_kpi_val = ParagraphStyle("KpiVal", fontName=font_bold, fontSize=17, leading=20, textColor=NAVY, alignment=TA_CENTER)
    s_kpi_sub = ParagraphStyle("KpiSub", fontName=font_reg, fontSize=7.5, leading=9.5, textColor=SLATE, alignment=TA_CENTER)
    s_card_hdr = ParagraphStyle("CardHdr", fontName=font_bold, fontSize=9.2, leading=12, textColor=WHITE, alignment=TA_LEFT)
    s_card_body = ParagraphStyle("CardBody", fontName=font_reg, fontSize=8.2, leading=12, textColor=NAVY, alignment=TA_LEFT)
    s_close = ParagraphStyle("Close", fontName=font_reg, fontSize=8.8, leading=12.5, textColor=SLATE, alignment=TA_CENTER)

    usable_w = A4[0] - 28 * mm  # ~182 mm
    story: list[Any] = []

    # ---- Top header bar --------------------------------------------------
    group_meta = f"Guruh: {group_raw}  •  " if group_raw else ""
    hdr_tbl = Table(
        [
            [
                Paragraph(f"<b>{_esc(org_line)}</b>", s_org),
                Paragraph(f"{_esc(group_meta)}{_esc(date_str)}", s_date),
            ]
        ],
        colWidths=[usable_w * 0.62, usable_w * 0.38],
    )
    hdr_tbl.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(hdr_tbl)

    # ---- Deep navy banner ------------------------------------------------
    banner = Table(
        [
            [Paragraph(f"{_esc(title_raw.upper())} TEST NATIJALARI", s_banner_title)],
            [Paragraph(_esc(mode_subtitle), s_banner_sub)],
        ],
        colWidths=[usable_w],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("LINEABOVE", (0, 0), (-1, 0), 3, CYAN_ACCENT),
                ("TOPPADDING", (0, 0), (-1, 0), 10),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
                ("TOPPADDING", (0, 1), (-1, 1), 0),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 10),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 5 * mm))

    # ---- Page 1+: Ranked Student Results Table (auto-paginating) ---------
    has_closed = bool(closed_qs)
    has_open = bool(open_qs)

    if use_rasch:
        headers = ["№", "Ism Familiya", "V"]
        col_widths = [10 * mm, 64 * mm, 10 * mm]
        if has_closed and has_open:
            headers.extend(["Yopiq", "Ochiq"])
            col_widths.extend([15 * mm, 15 * mm])
            col_widths[1] = 56 * mm
        headers.extend(["Ball", "Baho", "Foiz", "T-ball"])
        if has_closed and has_open:
            col_widths.extend([18 * mm, 17 * mm, 18 * mm, 17 * mm])
        else:
            col_widths.extend([24 * mm, 24 * mm, 24 * mm, 26 * mm])
        # Normalize exactly to usable_w
        scale_f = usable_w / sum(col_widths)
        col_widths = [w * scale_f for w in col_widths]
        grade_col_idx = headers.index("Baho")
    else:
        headers = ["№", "Ism Familiya", "V", "To'g'ri", "Xato", "Jami", "Foiz", "Baho"]
        raw_w = [10 * mm, 68 * mm, 11 * mm, 18 * mm, 16 * mm, 16 * mm, 22 * mm, 21 * mm]
        scale_f = usable_w / sum(raw_w)
        col_widths = [w * scale_f for w in raw_w]
        grade_col_idx = 7

    table_data: list[list[Any]] = [headers]
    style_cmds: list[tuple[Any, ...]] = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY_MID),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("FONTNAME", (0, 0), (-1, 0), font_bold),
        ("FONTSIZE", (0, 0), (-1, 0), 8.6),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
        ("ALIGN", (1, 0), (1, 0), "LEFT"),
        ("FONTNAME", (0, 1), (-1, -1), font_reg),
        ("FONTSIZE", (0, 1), (-1, -1), 8.4),
        ("ALIGN", (0, 1), (-1, -1), "CENTER"),
        ("ALIGN", (1, 1), (1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, 0), 6.5),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 6.5),
        ("TOPPADDING", (0, 1), (-1, -1), 5.0),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 5.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]

    if not ordered:
        empty_row = ["—", Paragraph("Hali natijalar mavjud emas.", s_cell_name)] + [""] * (len(headers) - 2)
        table_data.append(empty_row)
    else:
        for rank_idx, (orig_idx, sub) in enumerate(ordered, start=1):
            sub_key = sub.id if getattr(sub, "id", None) is not None else orig_idx
            raw_name = str(getattr(sub, "student_name", None) or "Noma'lum").strip()
            raw_var = str(getattr(sub, "variant", "1") or "1").strip()
            var_lbl = raw_var if raw_var.upper().startswith("V") else f"V{raw_var}"
            sc = float(getattr(sub, "score", 0.0) or 0.0)
            tot = float(getattr(sub, "total", 0.0) or 0.0)
            pct = float(getattr(sub, "percentage", 0.0) or 0.0)

            if use_rasch and rasch is not None:
                exp = rasch["per_submission"].get(sub_key, {})
                t_val = float(exp.get("t_score", 50.0))
                grade_txt = _short_grade(str(exp.get("grade", UZBMB_NO_CERT_LABEL)))
                raw_sc = float(exp.get("raw_score", sc))
                raw_tot = float(exp.get("total", tot))
                acc_pct = float(exp.get("accuracy_pct", pct))
                row: list[Any] = [str(rank_idx), Paragraph(_esc(raw_name), s_cell_name), var_lbl]
                if has_closed and has_open:
                    c_ok, o_ok = _count_closed_open_correct(sub, closed_qs, open_qs)
                    row.extend([f"{c_ok}/{len(closed_qs)}", f"{o_ok}/{len(open_qs)}"])
                row.extend([
                    f"{_fmt_num(raw_sc)}/{_fmt_num(raw_tot)}",
                    grade_txt,
                    f"{acc_pct:.1f}%",
                    f"{t_val:.1f}",
                ])
            else:
                wrong_cnt = max(0, int(round(tot - sc)))
                grade_txt = _short_grade(grade_badge(pct))
                row = [
                    str(rank_idx),
                    Paragraph(_esc(raw_name), s_cell_name),
                    var_lbl,
                    _fmt_num(sc),
                    str(wrong_cnt),
                    _fmt_num(tot),
                    f"{pct:.1f}%",
                    grade_txt,
                ]

            table_data.append(row)
            r_idx = rank_idx
            # Subtle podium tint for top 3, zebra otherwise
            if rank_idx == 1:
                row_bg = colors.HexColor("#FEF9C3")
            elif rank_idx == 2:
                row_bg = colors.HexColor("#E2E8F0")
            elif rank_idx == 3:
                row_bg = colors.HexColor("#FFEDD5")
            elif rank_idx % 2 == 0:
                row_bg = ZEBRA_BG
            else:
                row_bg = WHITE
            style_cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), row_bg))

            # Color-coded Baho cell
            g_bg, g_fg = _GRADE_COLORS.get(grade_txt, (colors.HexColor("#DC2626"), WHITE))
            style_cmds.append(("BACKGROUND", (grade_col_idx, r_idx), (grade_col_idx, r_idx), g_bg))
            style_cmds.append(("TEXTCOLOR", (grade_col_idx, r_idx), (grade_col_idx, r_idx), g_fg))
            style_cmds.append(("FONTNAME", (grade_col_idx, r_idx), (grade_col_idx, r_idx), font_bold))

    results_tbl = Table(table_data, colWidths=col_widths, repeatRows=1)
    results_tbl.setStyle(TableStyle(style_cmds))
    story.append(results_tbl)

    if use_rasch and rasch is not None and rasch.get("is_small_cohort"):
        story.append(Spacer(1, 3 * mm))
        s_note = ParagraphStyle("Note", fontName=font_reg, fontSize=7.8, textColor=MUTED)
        story.append(
            Paragraph(
                f"Eslatma: Kichik guruh rejimi (N={rasch['cohort_size']} &lt; 20) — "
                "UZBMB gibrid referent stabilizatori qo'llanildi.",
                s_note,
            )
        )

    # ---- Final Page: Markaz statistikasi & Tahlil ------------------------
    story.append(PageBreak())
    story.append(Paragraph("Markaz statistikasi", s_sec_title))
    story.append(HRFlowable(width="100%", thickness=1.5, color=CYAN_ACCENT, spaceAfter=8))

    # 4 KPI Cards
    kpi_items = [
        ("O'quvchilar soni", f"{stats['count']} ta", "Jami qatnashgan"),
        ("O'rtacha ball", f"{_fmt_num(stats['mean_score'])}", f"{stats['mean_pct']:.1f}% o'rtacha"),
        ("Eng yuqori ball", f"{_fmt_num(stats['max_score'])}", f"{stats['max_pct']:.1f}% maksimum"),
        ("Mediana", f"{_fmt_num(stats['median_score'])}", f"{stats['median_pct']:.1f}% o'rtancha"),
    ]
    kpi_cells = []
    for lbl, val, sub_lbl in kpi_items:
        card = Table(
            [
                [Paragraph(_esc(lbl), s_kpi_lbl)],
                [Paragraph(_esc(val), s_kpi_val)],
                [Paragraph(_esc(sub_lbl), s_kpi_sub)],
            ],
            colWidths=[(usable_w - 9 * mm) / 4.0],
        )
        card.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                    ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
                    ("LINEABOVE", (0, 0), (-1, 0), 2.5, NAVY_MID),
                    ("TOPPADDING", (0, 0), (-1, 0), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
                    ("TOPPADDING", (0, 1), (-1, 1), 1),
                    ("BOTTOMPADDING", (0, 1), (-1, 1), 1),
                    ("TOPPADDING", (0, 2), (-1, 2), 0),
                    ("BOTTOMPADDING", (0, 2), (-1, 2), 8),
                ]
            )
        )
        kpi_cells.append(card)

    kpi_row = Table([kpi_cells], colWidths=[usable_w / 4.0] * 4)
    kpi_row.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 1.5 * mm),
                ("RIGHTPADDING", (0, 0), (-1, -1), 1.5 * mm),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(kpi_row)
    story.append(Spacer(1, 6 * mm))

    # Color-coded Bar Chart: Savollar bo'yicha to'g'ri javoblar ulushi
    story.append(Paragraph("Savollar bo'yicha to'g'ri javoblar ulushi", s_sub_title))
    per_q = analysis.get("per_question") or {}
    own_avg_q = (
        sum(float(info.get("accuracy", 0.0)) for info in per_q.values()) / len(per_q)
        if per_q
        else 0.0
    )
    line_pct = float(benchmark_avg_pct) if benchmark_avg_pct is not None else own_avg_q
    line_label = "Umumiy o'rtacha" if benchmark_avg_pct is not None else "O'rtacha"

    chart_png = _render_question_accuracy_chart_png(
        per_q, avg_line_pct=line_pct, avg_line_label=line_label
    )
    chart_buf = io.BytesIO(chart_png)
    rl_chart = RLImage(chart_buf, width=usable_w, height=usable_w * (3.6 / 8.6))
    story.append(rl_chart)
    story.append(Spacer(1, 6 * mm))

    # 3-column analysis block
    hardest_items = sorted(
        per_q.values(), key=lambda x: (float(x.get("accuracy", 0.0)), str(x.get("question", "")))
    )[:6]
    below_avg = [
        x for x in sorted(per_q.values(), key=lambda item: float(item.get("accuracy", 0.0)))
        if float(x.get("accuracy", 0.0)) < line_pct - 0.05
    ][:6]
    above_avg = [
        x for x in sorted(per_q.values(), key=lambda item: -float(item.get("accuracy", 0.0)))
        if float(x.get("accuracy", 0.0)) > line_pct + 0.05
    ][:6]

    def _fmt_item_lines(items: list[dict[str, Any]], empty_txt: str) -> str:
        if not items:
            return f"<i>{_esc(empty_txt)}</i>"
        out = []
        for it in items:
            q_lbl = _esc(str(it.get("question", "?")))
            acc = float(it.get("accuracy", 0.0))
            diff = acc - line_pct
            sign = "+" if diff >= 0 else ""
            out.append(f"• <b>{q_lbl}-savol:</b> {acc:.1f}% ({sign}{diff:.1f}%)")
        return "<br/>".join(out)

    col_card_w = (usable_w - 6 * mm) / 3.0
    cards_3_specs = [
        ("Eng qiyin savollar", colors.HexColor("#DC2626"), _fmt_item_lines(hardest_items, "Ma'lumot yo'q")),
        ("O'rtachadan ortda qolgan", colors.HexColor("#EA580C"), _fmt_item_lines(below_avg, "Barchasi o'rtachadan yuqori")),
        ("O'rtachadan ustun", colors.HexColor("#059669"), _fmt_item_lines(above_avg, "Ma'lumot yo'q")),
    ]
    cards_3 = []
    for c_title, c_color, c_html in cards_3_specs:
        c_tbl = Table(
            [
                [Paragraph(_esc(c_title), s_card_hdr)],
                [Paragraph(c_html, s_card_body)],
            ],
            colWidths=[col_card_w],
        )
        c_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), c_color),
                    ("BACKGROUND", (0, 1), (-1, 1), LIGHT_BG),
                    ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
                    ("TOPPADDING", (0, 0), (-1, 0), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
                    ("LEFTPADDING", (0, 0), (-1, -1), 7),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                    ("TOPPADDING", (0, 1), (-1, 1), 7),
                    ("BOTTOMPADDING", (0, 1), (-1, 1), 8),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        cards_3.append(c_tbl)

    row_3 = Table([cards_3], colWidths=[usable_w / 3.0] * 3)
    row_3.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 1 * mm),
                ("RIGHTPADDING", (0, 0), (-1, -1), 1 * mm),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(KeepTogether(row_3))
    story.append(Spacer(1, 8 * mm))

    # Closing appreciation / summary card
    closing_text = (
        f"<b>{_esc(org_line)}</b> — «{_esc(title_raw)}» imtihoni bo'yicha barcha "
        f"{stats['count']} ta ish avtomatik tekshirildi va tahlil qilindi.<br/>"
        "Barcha o'quvchilarga keyingi sinovlarda muvaffaqiyat va yuqori natijalar tilaymiz!"
    )
    closing_card = Table([[Paragraph(closing_text, s_close)]], colWidths=[usable_w])
    closing_card.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), ZEBRA_BG),
                ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
                ("LINEBEFORE", (0, 0), (0, -1), 3, NAVY_MID),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ]
        )
    )
    story.append(closing_card)

    output_path_str = str(output_path)
    footer_left = f"{org_line}  •  {title_raw}"
    doc = SimpleDocTemplate(
        output_path_str,
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=12 * mm,
        bottomMargin=17 * mm,
        title=f"{title_raw} — Natijalar hisoboti",
    )
    try:
        doc.build(
            story,
            canvasmaker=lambda *args, **kwargs: _NumberedCanvas(
                *args, font_name=font_reg, footer_left=footer_left, **kwargs
            ),
        )
    finally:
        chart_buf.close()
        del chart_png
    return output_path_str
