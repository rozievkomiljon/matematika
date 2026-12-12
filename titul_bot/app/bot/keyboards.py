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

from app.config import settings

# ---------------------------------------------------------------------------
# Reply keyboards
# ---------------------------------------------------------------------------

MAIN_MENU_KEYBOARD = ReplyKeyboardMarkup(
    keyboard=[
        [KeyboardButton(text="➕ Yangi imtihon")],
        [
            KeyboardButton(text="📂 Mening imtihonlarim"),
            KeyboardButton(text="👥 Mening guruhlarim"),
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
                    text="🎯 Milliy Sertifikat (45 ta)",
                    callback_data="preset:milliy_sertifikat",
                )
            ],
            [
                InlineKeyboardButton(
                    text="📝 DTM / Oddiy (30 ta A-D)",
                    callback_data="preset:dtm_30",
                )
            ],
            [
                InlineKeyboardButton(
                    text="⚙️ O'zim kiritaman (Custom)",
                    callback_data="preset:custom",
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
) -> InlineKeyboardMarkup:
    """Exam dashboard shown after an exam is created.

    If ``webapp_url`` is configured, a "📷 Jonli Skaner (Mini App)" button
    opens the Telegram Mini App scanner for this exam. When ``review_count``
    is positive, a review-queue shortcut is added above the results button.
    """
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
                    text="📊 Tahlil (Statistika)",
                    callback_data=f"dashboard:analytics:{exam_id}",
                )
            ],
            [
                InlineKeyboardButton(
                    text="📊 Guruh natijalari",
                    callback_data=f"dashboard:results:{exam_id}",
                )
            ],
            [
                InlineKeyboardButton(
                    text="⬅️ Orqaga",
                    callback_data="exam:list",
                )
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


def groups_list_keyboard(groups: list) -> InlineKeyboardMarkup:
    """Inline list of teacher's persistent StudentGroups + 'Yangi guruh'."""
    rows: list[list[InlineKeyboardButton]] = []
    for g in groups:
        count = len(getattr(g, "roster_json", None) or [])
        rows.append(
            [
                InlineKeyboardButton(
                    text=f"👥 {g.name} ({count} ta)",
                    callback_data=f"group:open:{g.id}",
                )
            ]
        )
    rows.append(
        [InlineKeyboardButton(text="➕ Yangi guruh", callback_data="group:new")]
    )
    rows.append(
        [InlineKeyboardButton(text="⬅️ Asosiy menyu", callback_data="menu:main")]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def group_detail_keyboard(group_id: int) -> InlineKeyboardMarkup:
    """Action buttons on a StudentGroup detail screen."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="✏️ Guruh nomini o'zgartirish",
                    callback_data=f"group:rename:{group_id}",
                )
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
                    text="🗑 Guruhni o'chirish",
                    callback_data=f"group:delete:{group_id}",
                )
            ],
            [
                InlineKeyboardButton(
                    text="⬅️ Guruhlar ro'yxati",
                    callback_data="group:list",
                )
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


def submission_actions_keyboard(
    submission_id: int, flagged_count: int = 0
) -> InlineKeyboardMarkup:
    """Inline buttons under a graded scan result (1-tap teacher review)."""
    fix_label = "🛠 Tuzatish"
    if flagged_count > 0:
        fix_label = f"🛠 Tuzatish ({flagged_count})"
    return InlineKeyboardMarkup(
        inline_keyboard=[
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
                callback_data=f"sub:q:{submission_id}:{q}",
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
                    callback_data=f"sub:toggle:{submission_id}:{question}",
                )
            ],
            [
                InlineKeyboardButton(
                    text="✍️ Javob kiritish",
                    callback_data=f"sub:ans:{submission_id}:{question}",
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
    """Batch summary actions: jump into the review queue or open results."""
    rows: list[list[InlineKeyboardButton]] = []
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
                text="📊 Natijalar",
                callback_data=f"dashboard:results:{exam_id}",
            )
        ]
    )
    return InlineKeyboardMarkup(inline_keyboard=rows)


def review_nav_keyboard(
    exam_id: int,
    index: int,
    total: int,
    submission_id: int,
) -> InlineKeyboardMarkup:
    """Previous/next navigation for the flagged-submission review queue."""
    rows: list[list[InlineKeyboardButton]] = []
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
                text="➡️ Keyingi",
                callback_data=f"review:go:{exam_id}:{index + 1}",
            )
        )
    if nav:
        rows.append(nav)
    rows.append(
        [
            InlineKeyboardButton(
                text="🛠 Tuzatish",
                callback_data=f"sub:fixmenu:{submission_id}:0",
            )
        ]
    )
    rows.append(
        [
            InlineKeyboardButton(
                text="✅ Tugatish",
                callback_data=f"review:done:{exam_id}",
            )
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
                callback_data=f"sub:fixq:{submission_id}:{q}",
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
                    text="⬅️ Imtihonga qaytish",
                    callback_data=f"dashboard:open:{exam_id}",
                )
            ]
        ]
    )


def exam_analytics_keyboard(exam_id: int) -> InlineKeyboardMarkup:
    """Actions shown under the ``📊 Tahlil (Statistika)`` card."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="📥 Excel hisobot",
                    callback_data=f"export:xlsx:{exam_id}",
                ),
                InlineKeyboardButton(
                    text="📦 Rasmlar (.zip)",
                    callback_data=f"export:zip:{exam_id}",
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
