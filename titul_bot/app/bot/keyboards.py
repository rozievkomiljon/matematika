"""Telegram bot keyboards (reply + inline) for the Titul Varaq bot.

All text is in Uzbek Latin as specified in Phase 4.
"""

from __future__ import annotations

from aiogram.types import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    ReplyKeyboardMarkup,
    WebAppInfo,
)

from app.bot.result_format import safe_callback_data
from app.config import settings

# ---------------------------------------------------------------------------
# Reply keyboards
# ---------------------------------------------------------------------------

MAIN_MENU_KEYBOARD = ReplyKeyboardMarkup(
    keyboard=[
        [
            KeyboardButton(text="📝 Yangi imtihon"),
            KeyboardButton(text="📂 Imtihonlarim"),
        ],
        [
            KeyboardButton(text="👥 Guruhlar"),
            KeyboardButton(text="❓ Yordam"),
        ],
    ],
    resize_keyboard=True,
    one_time_keyboard=False,
)

CANCEL_KEYBOARD = ReplyKeyboardMarkup(
    keyboard=[[KeyboardButton(text="❌ Bekor qilish")]],
    resize_keyboard=True,
    one_time_keyboard=True,
)

# ---------------------------------------------------------------------------
# Inline keyboards
# ---------------------------------------------------------------------------

def exam_presets_keyboard() -> InlineKeyboardMarkup:
    """Preset exam structures for 'Yangi imtihon' flow."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="📘 Milliy Sertifikat (45 — Rash)",
                    callback_data="preset:milliy_sertifikat",
                )
            ],
            [
                InlineKeyboardButton(
                    text="📗 DTM (30 — 100%)",
                    callback_data="preset:dtm_30",
                )
            ],
            [
                InlineKeyboardButton(
                    text="📙 35 talik (100%)",
                    callback_data="preset:closed_35",
                )
            ],
            [
                InlineKeyboardButton(
                    text="✏️ Boshqa son kiritish",
                    callback_data="preset:custom_count",
                )
            ],
            [
                InlineKeyboardButton(
                    text="⚡ Kalitdan avto-yaratish",
                    callback_data="preset:auto_key",
                )
            ],
            [
                InlineKeyboardButton(
                    text="❌ Bekor qilish",
                    callback_data="exam:cancel",
                )
            ],
        ]
    )


def answer_key_method_keyboard() -> InlineKeyboardMarkup:
    """How the teacher wants to provide the answer key."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="⌨️ Matn orqali kiritish",
                    callback_data="akey:text",
                )
            ],
            [
                InlineKeyboardButton(
                    text="📸 Kalit titul varaqni skaner qilish",
                    callback_data="akey:scan",
                )
            ],
            [
                InlineKeyboardButton(
                    text="❌ Bekor qilish",
                    callback_data="exam:cancel",
                )
            ],
        ]
    )


def exam_dashboard_keyboard(
    exam_id: int,
    webapp_url: str | None = None,
    review_count: int = 0,
    *,
    variants: list[str] | None = None,
) -> InlineKeyboardMarkup:
    """Exam dashboard shown after an exam is created.

    If ``webapp_url`` is configured, a "📷 Jonli Skaner (Mini App)" button
    opens the Telegram Mini App scanner for this exam. When ``review_count``
    is positive, a review-queue shortcut is added above the results button.
    """
    configured = [str(v) for v in (variants or [])]
    has_v2 = "2" in configured or len(configured) > 1
    variant_btn_text = (
        "🔀 Variantlar (V1 / V2)" if has_v2 else "➕ Variant 2 qo'shish"
    )
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text="📄 Titul varaq (PDF)",
                callback_data=f"dashboard:pdf:{exam_id}",
            )
        ],
        [
            InlineKeyboardButton(
                text="📸 Varaq skanerlash",
                callback_data=f"dashboard:scan:{exam_id}",
            )
        ],
    ]
    if webapp_url is None:
        webapp_url = settings.WEBAPP_URL
    clean_url = (webapp_url or "").strip().rstrip("/")
    if clean_url:
        rows.append(
            [
                InlineKeyboardButton(
                    text="📷 Jonli Skaner (Mini App)",
                    web_app=WebAppInfo(url=f"{clean_url}/scanner?exam_id={exam_id}"),
                )
            ]
        )
    rows.extend(
        [
            [
                InlineKeyboardButton(
                    text="👥 O'quvchilar ro'yxati",
                    callback_data=f"dashboard:roster:{exam_id}",
                )
            ],
            [
                InlineKeyboardButton(
                    text="✏️ Imtihonni nomlash",
                    callback_data=f"dashboard:rename:{exam_id}",
                ),
                InlineKeyboardButton(
                    text="🔑 Kalitni tahrirlash",
                    callback_data=f"dashboard:editkey:{exam_id}",
                ),
            ],
            [
                InlineKeyboardButton(
                    text=variant_btn_text,
                    callback_data=f"dashboard:variants:{exam_id}",
                ),
                InlineKeyboardButton(
                    text="📋 Nusxalash",
                    callback_data=f"dashboard:clone:{exam_id}",
                ),
            ],
            [
                InlineKeyboardButton(
                    text="📊 Tahlil (Statistika)",
                    callback_data=f"dashboard:analytics:{exam_id}",
                )
            ],
            [
                InlineKeyboardButton(
                    text="📊 Excel yuklab olish",
                    callback_data=f"export:xlsx:{exam_id}",
                ),
                InlineKeyboardButton(
                    text="📄 PDF hisobot",
                    callback_data=f"export:pdf:{exam_id}",
                ),
            ],
            [
                InlineKeyboardButton(
                    text="📊 Guruh natijalari",
                    callback_data=f"dashboard:results:{exam_id}",
                )
            ],
            [
                InlineKeyboardButton(
                    text="📤 Guruhga yuborish",
                    callback_data=f"publish:group:{exam_id}",
                ),
                InlineKeyboardButton(
                    text="📋 Guruh uchun nusxa",
                    callback_data=f"publish:copy:{exam_id}",
                ),
            ],
            [
                InlineKeyboardButton(
                    text="📤 O'quvchilarga yuborish",
                    callback_data=f"publish:students:{exam_id}",
                ),
                InlineKeyboardButton(
                    text="🔗 Telegram guruh",
                    callback_data=f"exam:linkchat:{exam_id}",
                ),
            ],
            [
                InlineKeyboardButton(
                    text="⬅️ Orqaga",
                    callback_data="exam:list",
                ),
                InlineKeyboardButton(
                    text="🏠 Bosh menyu",
                    callback_data="menu:main",
                ),
            ],
        ]
    )
    if review_count > 0:
        rows.insert(
            -1,
            [
                InlineKeyboardButton(
                    text=f"⚠️ Tekshirish kerak ({review_count} ta)",
                    callback_data=f"review:start:{exam_id}",
                )
            ],
        )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def variants_menu_keyboard(
    exam_id: int, variants_map: dict[str, dict]
) -> InlineKeyboardMarkup:
    """Variant management screen: add/edit V1, V2 (extensible to V3, V4) + PDF."""
    configured = set(variants_map.keys())
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text="✏️ Variant 1 kaliti" if "1" in configured else "➕ Variant 1 qo'shish",
                callback_data=f"variant:edit:{exam_id}:1",
            )
        ],
        [
            InlineKeyboardButton(
                text="✏️ Variant 2 kaliti" if "2" in configured else "➕ Variant 2 qo'shish",
                callback_data=f"variant:edit:{exam_id}:2",
            )
        ],
    ]
    if "2" in configured or "3" in configured:
        rows.append(
            [
                InlineKeyboardButton(
                    text="✏️ Variant 3 kaliti" if "3" in configured else "➕ Variant 3 qo'shish",
                    callback_data=f"variant:edit:{exam_id}:3",
                )
            ]
        )
    if "3" in configured or "4" in configured:
        rows.append(
            [
                InlineKeyboardButton(
                    text="✏️ Variant 4 kaliti" if "4" in configured else "➕ Variant 4 qo'shish",
                    callback_data=f"variant:edit:{exam_id}:4",
                )
            ]
        )
    rows.append(
        [
            InlineKeyboardButton(
                text="📄 PDF yaratish (V1 / V2)",
                callback_data=f"pdf:menu:{exam_id}",
            )
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text="⬅️ Imtihonga qaytish",
                callback_data=f"dashboard:open:{exam_id}",
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)



def pdf_variant_picker_keyboard(
    exam_id: int, variants: list[str] | None = None
) -> InlineKeyboardMarkup:
    """Choose Variant 1, Variant 2, ... or a combined multi-page PDF."""
    configured = sorted({str(v) for v in (variants or [])}, key=int)
    to_show = list(configured)
    for v in ("1", "2"):
        if v not in to_show:
            to_show.append(v)
    to_show = sorted(set(to_show), key=int)

    rows: list[list[InlineKeyboardButton]] = []
    pair: list[InlineKeyboardButton] = []
    for v in to_show:
        pair.append(
            InlineKeyboardButton(
                text=f"📄 Variant {v} (PDF)",
                callback_data=f"dashboard:pdfv:{exam_id}:{v}",
            )
        )
        if len(pair) == 2:
            rows.append(pair)
            pair = []
    if pair:
        rows.append(pair)

    combo_label = " + ".join(f"V{v}" for v in to_show)
    rows.append(
        [
            InlineKeyboardButton(
                text=f"📚 Barchasi ({combo_label}, {len(to_show)} sahifa)",
                callback_data=f"dashboard:pdfv:{exam_id}:all",
            )
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text="⬅️ Imtihonga qaytish",
                callback_data=f"dashboard:open:{exam_id}",
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)



_CATEGORY_ICONS: dict[str, str] = {
    "Milliy Sertifikat": "📘",
    "DTM": "📗",
    "Olimpiada": "🏆",
    "Maktab": "🏫",
    "Boshqa": "📁",
}

_GROUP_FILTER_ROWS: tuple[tuple[str, ...], ...] = (
    ("Hammasi", "Milliy Sertifikat", "DTM"),
    ("Olimpiada", "Maktab", "Boshqa"),
)


def group_category_badge(category: str | None) -> str:
    """Return emoji + category label for a ``StudentGroup``."""
    cat = (category or "Boshqa").strip() or "Boshqa"
    icon = _CATEGORY_ICONS.get(cat, "📁")
    return f"{icon} {cat}"


def groups_list_keyboard(
    groups: list,
    *,
    active_category: str = "Hammasi",
) -> InlineKeyboardMarkup:
    """Inline list of teacher's persistent StudentGroups with 1-tap category filters."""
    rows: list[list[InlineKeyboardButton]] = []
    active_low = (active_category or "Hammasi").strip().lower()
    for filter_row in _GROUP_FILTER_ROWS:
        btn_row: list[InlineKeyboardButton] = []
        for cat in filter_row:
            prefix = "✅ " if cat.lower() == active_low else ""
            btn_row.append(
                InlineKeyboardButton(
                    text=f"{prefix}{cat}",
                    callback_data=safe_callback_data(f"group:filter:{cat}"),
                )
            )
        rows.append(btn_row)

    for g in groups:
        count = len(getattr(g, "roster_json", None) or [])
        cat = getattr(g, "category", None) or "Boshqa"
        icon = _CATEGORY_ICONS.get(cat, "📁")
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"{icon} {g.name} [{cat}] ({count} ta)",
                    callback_data=f"group:open:{g.id}",
                )
            ]
        )
    rows.append(
        [InlineKeyboardButton(text="➕ Yangi guruh", callback_data="group:new")]
    )
    rows.append(
        [InlineKeyboardButton(text="🏠 Bosh menyu", callback_data="menu:main")]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def group_category_picker_keyboard(
    group_id: int, *, allow_skip: bool = True
) -> InlineKeyboardMarkup:
    """1-tap category selector for creating or reclassifying a group."""
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text=group_category_badge(cat),
                callback_data=safe_callback_data(f"group:setcat:{group_id}:{cat}"),
            )
        ]
        for cat in ("Milliy Sertifikat", "DTM", "Olimpiada", "Maktab", "Boshqa")
    ]
    if allow_skip:
        rows.append(
            [
                InlineKeyboardButton(
                    text="⏭ O'tkazib yuborish",
                    callback_data=f"group:open:{group_id}",
                )
            ]
        )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def group_schedule_skip_keyboard(group_id: int) -> InlineKeyboardMarkup:
    """Skip optional schedule note entry and open group detail."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="⏭ O'tkazib yuborish",
                    callback_data=f"group:sched_skip:{group_id}",
                )
            ]
        ]
    )


def group_detail_keyboard(group_id: int) -> InlineKeyboardMarkup:
    """Action buttons on a StudentGroup detail screen."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="✏️ Guruh nomini o'zgartirish",
                    callback_data=f"group:rename:{group_id}",
                ),
                InlineKeyboardButton(
                    text="🏷 Toifa / Jadval",
                    callback_data=f"group:classify:{group_id}",
                ),
            ],
            [
                InlineKeyboardButton(
                    text="📝 Ro'yxatni tahrirlash",
                    callback_data=f"group:roster:{group_id}",
                )
            ],
            [
                InlineKeyboardButton(
                    text="📊 Guruh statistikasi",
                    callback_data=f"group:stats:{group_id}",
                )
            ],
            [
                InlineKeyboardButton(
                    text="🔗 Telegram guruh ulash",
                    callback_data=f"group:linkchat:{group_id}",
                ),
                InlineKeyboardButton(
                    text="📲 O'quvchi havolasi",
                    callback_data=f"group:invite:{group_id}",
                ),
            ],
            [
                InlineKeyboardButton(
                    text="🗑 Guruhni o'chirish",
                    callback_data=f"group:delete:{group_id}",
                )
            ],
            [
                InlineKeyboardButton(
                    text="⬅️ Orqaga",
                    callback_data="group:list",
                ),
                InlineKeyboardButton(
                    text="🏠 Bosh menyu",
                    callback_data="menu:main",
                ),
            ],
        ]
    )


def exam_group_picker_keyboard(groups: list) -> InlineKeyboardMarkup:
    """1-tap existing group picker shown during '➕ Yangi imtihon'."""
    rows: list[list[InlineKeyboardButton]] = []
    for g in groups:
        count = len(getattr(g, "roster_json", None) or [])
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"👥 {g.name} ({count} ta)",
                    callback_data=f"exam_group_pick:{g.id}",
                )
            ]
        )
    rows.append(
        [
            InlineKeyboardButton(
                text="➕ Yangi guruh kiritish",
                callback_data="exam_group_pick:new",
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def _variant_toggle_label(
    current_variant: str | None, available_variants: list[str]
) -> str:
    """Return a concise 1-tap variant toggle button label."""
    ordered = sorted({str(v) for v in available_variants}, key=int)
    if ordered == ["1", "2"]:
        return "🔄 Variant (V1 ↔ V2)"
    cur = str(current_variant or ordered[0])
    if cur in ordered:
        nxt = ordered[(ordered.index(cur) + 1) % len(ordered)]
    else:
        nxt = ordered[0]
    return f"🔄 Variant (V{cur} → V{nxt})"


def submission_actions_keyboard(
    submission_id: int,
    flagged_count: int = 0,
    *,
    variant: str | None = None,
    available_variants: list[str] | None = None,
    duplicate_of_id: int | None = None,
) -> InlineKeyboardMarkup:
    """Inline buttons under a graded scan result (1-tap teacher review)."""
    fix_label = "🛠 Tuzatish"
    if flagged_count > 0:
        fix_label = f"🛠 Tuzatish ({flagged_count})"
    rows: list[list[InlineKeyboardButton]] = []
    if duplicate_of_id is not None:
        rows.append(
            [
                InlineKeyboardButton(
                    text="🔄 Eskisini o'chirib yangisini qoldirish",
                    callback_data=f"sub:dup_replace:{duplicate_of_id}:{submission_id}",
                )
            ]
        )
        rows.append(
            [
                InlineKeyboardButton(
                    text="🗑 Yangisini o'chirish",
                    callback_data=f"sub:dup_drop_new:{submission_id}",
                )
            ]
        )
    rows.extend(
        [
            [
                InlineKeyboardButton(
                    text="✏️ Ism",
                    callback_data=f"sub:rename:{submission_id}",
                ),
                InlineKeyboardButton(
                    text=fix_label,
                    callback_data=f"sub:fixmenu:{submission_id}:0",
                ),
            ],
            [
                InlineKeyboardButton(
                    text="🗑 O'chirish",
                    callback_data=f"sub:delask:{submission_id}",
                )
            ],
        ]
    )
    if available_variants and len(set(available_variants)) >= 2:
        rows.append(
            [
                InlineKeyboardButton(
                    text=_variant_toggle_label(variant, available_variants),
                    callback_data=f"sub:variant:{submission_id}",
                )
            ]
        )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def rename_suggestions_keyboard(
    submission_id: int, suggestions: list[str]
) -> InlineKeyboardMarkup:
    """Top-3 roster matches + a free-text fallback, shown above the rename prompt."""
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text=f"👤 {name}",
                callback_data=f"sub:pickname:{submission_id}:{idx}",
            )
        ]
        for idx, name in enumerate(suggestions[:3])
    ]
    rows.append(
        [
            InlineKeyboardButton(
                text="✍️ Qo'lda yozish",
                callback_data=f"sub:manrename:{submission_id}",
            )
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text="❌ Bekor qilish",
                callback_data=f"sub:cancel_edit:{submission_id}",
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def fix_questions_keyboard(
    submission_id: int,
    items: list[dict],
    page: int = 0,
    page_size: int = 8,
) -> InlineKeyboardMarkup:
    """Paginated question grid, prioritising wrong / flagged / open questions."""
    page_count = max(1, (len(items) + page_size - 1) // page_size)
    page = max(0, min(page, page_count - 1))
    start = page * page_size
    page_items = items[start : start + page_size]

    icons = {"wrong": "❌", "review": "⚠️", "open": "📝", "correct": "✅"}

    rows: list[list[InlineKeyboardButton]] = []
    pair: list[InlineKeyboardButton] = []
    for item in page_items:
        q = str(item.get("q"))
        status = str(item.get("status", "correct"))
        pair.append(
            InlineKeyboardButton(
                text=f"{icons.get(status, '•')} {q}",
                callback_data=safe_callback_data(f"sub:q:{submission_id}:{q}"),
            )
        )
        if len(pair) == 2:
            rows.append(pair)
            pair = []
    if pair:
        rows.append(pair)

    nav: list[InlineKeyboardButton] = []
    if page > 0:
        nav.append(
            InlineKeyboardButton(
                text="⬅️",
                callback_data=f"sub:fixmenu:{submission_id}:{page - 1}",
            )
        )
    if page_count > 1:
        nav.append(
            InlineKeyboardButton(
                text=f"{page + 1}/{page_count}",
                callback_data=f"sub:fixmenu:{submission_id}:{page}",
            )
        )
    if page + 1 < page_count:
        nav.append(
            InlineKeyboardButton(
                text="➡️",
                callback_data=f"sub:fixmenu:{submission_id}:{page + 1}",
            )
        )
    if nav:
        rows.append(nav)

    rows.append(
        [
            InlineKeyboardButton(
                text="⬅️ Yopish",
                callback_data=f"sub:cancel_edit:{submission_id}",
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def question_actions_keyboard(
    submission_id: int,
    question: str,
    *,
    is_correct: bool,
    page: int = 0,
) -> InlineKeyboardMarkup:
    """Toggle ✅/❌ or enter a new answer for one question."""
    toggle_text = "❌ Xato deb belgilash" if is_correct else "✅ To'g'ri deb belgilash"
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=toggle_text,
                    callback_data=safe_callback_data(f"sub:toggle:{submission_id}:{question}"),
                )
            ],
            [
                InlineKeyboardButton(
                    text="✍️ Javob kiritish",
                    callback_data=safe_callback_data(f"sub:ans:{submission_id}:{question}"),
                )
            ],
            [
                InlineKeyboardButton(
                    text="⬅️ Savollarga qaytish",
                    callback_data=f"sub:fixmenu:{submission_id}:{page}",
                )
            ],
        ]
    )


def delete_confirm_keyboard(submission_id: int) -> InlineKeyboardMarkup:
    """Quick two-step delete confirmation."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="🗑 Ha, o'chirish",
                    callback_data=f"sub:delok:{submission_id}",
                ),
                InlineKeyboardButton(
                    text="⬅️ Bekor qilish",
                    callback_data=f"sub:cancel_edit:{submission_id}",
                ),
            ]
        ]
    )


def batch_summary_keyboard(exam_id: int, flagged_count: int) -> InlineKeyboardMarkup:
    """Batch summary actions: Excel + PDF exports, review queue, results, publishing."""
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text="📊 Excel yuklab olish",
                callback_data=f"export:xlsx:{exam_id}",
            ),
            InlineKeyboardButton(
                text="📄 PDF hisobot",
                callback_data=f"export:pdf:{exam_id}",
            ),
        ]
    ]
    if flagged_count > 0:
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"⚠️ Tekshirish kerak ({flagged_count} ta)",
                    callback_data=f"review:start:{exam_id}",
                )
            ]
        )
    rows.append(
        [
            InlineKeyboardButton(
                text="📤 Guruhga yuborish",
                callback_data=f"publish:group:{exam_id}",
            ),
            InlineKeyboardButton(
                text="📋 Guruh uchun nusxa",
                callback_data=f"publish:copy:{exam_id}",
            ),
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text="📤 O'quvchilarga yuborish",
                callback_data=f"publish:students:{exam_id}",
            )
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text="📊 Natijalar",
                callback_data=f"dashboard:results:{exam_id}",
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def link_chat_picker_keyboard(
    groups: list, chat_id: int
) -> InlineKeyboardMarkup:
    """1-tap group picker shown inside a Telegram group after ``/link_group``."""
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text=f"👥 {g.name}",
                callback_data=f"linkchat:group:{g.id}:{chat_id}",
            )
        ]
        for g in groups
    ]
    return InlineKeyboardMarkup(inline_keyboard=rows)


def group_not_linked_keyboard(exam_id: int) -> InlineKeyboardMarkup:
    """Offered when teacher tries to publish to group before linking a chat."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="🔗 Telegram guruh ulash",
                    callback_data=f"exam:linkchat:{exam_id}",
                )
            ],
            [
                InlineKeyboardButton(
                    text="📋 Guruh uchun nusxa",
                    callback_data=f"publish:copy:{exam_id}",
                )
            ],
            [
                InlineKeyboardButton(
                    text="⬅️ Imtihonga qaytish",
                    callback_data=f"dashboard:open:{exam_id}",
                )
            ],
        ]
    )


def confirm_student_delivery_keyboard(
    exam_id: int,
    matched_count: int,
    *,
    group_id: int | None = None,
) -> InlineKeyboardMarkup:
    """Confirmation before sending personal results to linked students."""
    rows: list[list[InlineKeyboardButton]] = []
    if matched_count > 0:
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"✅ Ha, yuborish ({matched_count} ta)",
                    callback_data=f"publish:students_go:{exam_id}",
                )
            ]
        )
    if group_id is not None:
        rows.append(
            [
                InlineKeyboardButton(
                    text="📲 O'quvchi ulash havolasi",
                    callback_data=f"group:invite:{group_id}",
                )
            ]
        )
    rows.append(
        [
            InlineKeyboardButton(
                text="⬅️ Bekor qilish",
                callback_data=f"dashboard:open:{exam_id}",
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def student_name_confirm_keyboard(
    group_id: int, suggestions: list[str], raw_name: str
) -> InlineKeyboardMarkup:
    """Confirm fuzzy-matched roster name or register with typed name."""
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text=f"👤 {name}",
                callback_data=f"student:confirm:{group_id}:{idx}",
            )
        ]
        for idx, name in enumerate(suggestions[:3])
    ]
    rows.append(
        [
            InlineKeyboardButton(
                text=f"✍️ «{raw_name[:28]}» sifatida ulanish",
                callback_data=f"student:confirm_raw:{group_id}",
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def review_nav_keyboard(
    exam_id: int,
    index: int,
    total: int,
    submission_id: int,
    *,
    variant: str | None = None,
    available_variants: list[str] | None = None,
) -> InlineKeyboardMarkup:
    """Smart Review Queue inline actions: approve, rename, fix, V1<->V2, next/prev."""
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text="✅ Tasdiqlash",
                callback_data=safe_callback_data(
                    f"review:ok:{exam_id}:{submission_id}:{index}"
                ),
            ),
            InlineKeyboardButton(
                text="✏️ Ism",
                callback_data=f"sub:rename:{submission_id}",
            ),
        ]
    ]
    action_row = [
        InlineKeyboardButton(
            text="🛠 Tuzatish",
            callback_data=f"sub:fixmenu:{submission_id}:0",
        )
    ]
    if available_variants and len(set(available_variants)) >= 2:
        action_row.append(
            InlineKeyboardButton(
                text=_variant_toggle_label(variant, available_variants),
                callback_data=f"sub:variant:{submission_id}",
            )
        )
    rows.append(action_row)

    nav: list[InlineKeyboardButton] = []
    if index > 0:
        nav.append(
            InlineKeyboardButton(
                text="⬅️ Oldingi",
                callback_data=f"review:go:{exam_id}:{index - 1}",
            )
        )
    if index + 1 < total:
        nav.append(
            InlineKeyboardButton(
                text="⏭ Keyingisi",
                callback_data=f"review:go:{exam_id}:{index + 1}",
            )
        )
    if nav:
        rows.append(nav)

    rows.append(
        [
            InlineKeyboardButton(
                text="✅ Tugatish",
                callback_data=f"review:done:{exam_id}",
            ),
            InlineKeyboardButton(
                text="🏠 Bosh menyu",
                callback_data="menu:main",
            ),
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def score_override_keyboard(
    submission_id: int, questions: list[str]
) -> InlineKeyboardMarkup:
    """Quick 1-tap '+1' override buttons for wrong/anomalous questions."""
    rows: list[list[InlineKeyboardButton]] = []
    pair: list[InlineKeyboardButton] = []
    for q in questions[:12]:
        pair.append(
            InlineKeyboardButton(
                text=f"✅ {q} ni to'g'ri (+1)",
                callback_data=safe_callback_data(f"sub:fixq:{submission_id}:{q}"),
            )
        )
        if len(pair) == 2:
            rows.append(pair)
            pair = []
    if pair:
        rows.append(pair)
    rows.append(
        [
            InlineKeyboardButton(
                text="❌ Bekor qilish",
                callback_data=f"sub:cancel_edit:{submission_id}",
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def back_to_exam_keyboard(exam_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="⬅️ Orqaga",
                    callback_data=f"dashboard:open:{exam_id}",
                ),
                InlineKeyboardButton(
                    text="🏠 Bosh menyu",
                    callback_data="menu:main",
                ),
            ]
        ]
    )


def exam_analytics_keyboard(exam_id: int) -> InlineKeyboardMarkup:
    """Actions shown under the ``📊 Tahlil (Statistika)`` card."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="📊 Excel yuklab olish",
                    callback_data=f"export:xlsx:{exam_id}",
                ),
                InlineKeyboardButton(
                    text="📄 PDF hisobot",
                    callback_data=f"export:pdf:{exam_id}",
                ),
            ],
            [
                InlineKeyboardButton(
                    text="📦 Rasmlar (.zip)",
                    callback_data=f"export:zip:{exam_id}",
                ),
                InlineKeyboardButton(
                    text="📊 Guruh natijalari",
                    callback_data=f"dashboard:results:{exam_id}",
                ),
            ],
            [
                InlineKeyboardButton(
                    text="⬅️ Orqaga",
                    callback_data=f"dashboard:open:{exam_id}",
                )
            ],
        ]
    )


def regrade_offer_keyboard(exam_id: int, submission_count: int) -> InlineKeyboardMarkup:
    """One-tap optional bulk re-grade offered after the answer key changes."""
    rows: list[list[InlineKeyboardButton]] = []
    if submission_count > 0:
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"🔄 Barchasini qayta hisoblash ({submission_count} ta)",
                    callback_data=f"regrade:run:{exam_id}",
                )
            ]
        )
    rows.append(
        [
            InlineKeyboardButton(
                text="⬅️ Imtihonga qaytish",
                callback_data=f"dashboard:open:{exam_id}",
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


# ---------------------------------------------------------------------------
# Owner / Admin Access Control Keyboards
# ---------------------------------------------------------------------------


def admin_panel_keyboard() -> InlineKeyboardMarkup:
    """Main ``/admin`` owner control panel actions."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="➕ O'qituvchi qo'shish",
                    callback_data="admin:add",
                ),
                InlineKeyboardButton(
                    text="📋 Ruxsat etilganlar",
                    callback_data="admin:list",
                ),
            ],
            [
                InlineKeyboardButton(
                    text="🔄 Yangilash",
                    callback_data="admin:panel",
                ),
                InlineKeyboardButton(
                    text="🏠 Bosh menyu",
                    callback_data="menu:main",
                ),
            ],
        ]
    )


def admin_allowed_users_keyboard(users: list) -> InlineKeyboardMarkup:
    """List of active whitelisted teachers with 1-tap remove buttons."""
    rows: list[list[InlineKeyboardButton]] = []
    for u in users[:25]:
        label_parts = []
        if getattr(u, "full_name", None):
            label_parts.append(str(u.full_name))
        if getattr(u, "username", None):
            label_parts.append(f"@{u.username}")
        elif getattr(u, "telegram_user_id", None) is not None:
            label_parts.append(str(u.telegram_user_id))
        label = " ".join(label_parts) or f"ID:{u.id}"
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"🚫 O'chirish: {label[:32]}",
                    callback_data=f"admin:revoke:{u.id}",
                )
            ]
        )
    rows.append(
        [
            InlineKeyboardButton(text="➕ O'qituvchi qo'shish", callback_data="admin:add"),
            InlineKeyboardButton(text="⬅️ Admin panel", callback_data="admin:panel"),
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)
