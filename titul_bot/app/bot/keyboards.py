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


def exam_dashboard_keyboard(exam_id: int, webapp_url: str | None = None) -> InlineKeyboardMarkup:
    """Exam dashboard shown after an exam is created.

    If ``webapp_url`` is configured, a "📷 Jonli Skaner (Mini App)" button
    opens the Telegram Mini App scanner for this exam.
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


def submission_actions_keyboard(submission_id: int) -> InlineKeyboardMarkup:
    """Inline buttons under a graded scan result."""
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="✏️ Ismni o'zgartirish",
                    callback_data=f"sub:rename:{submission_id}",
                ),
                InlineKeyboardButton(
                    text="🔢 Ball/Javobni tuzatish",
                    callback_data=f"sub:score:{submission_id}",
                ),
            ],
            [
                InlineKeyboardButton(
                    text="🗑 O'chirish",
                    callback_data=f"sub:delete:{submission_id}",
                )
            ],
        ]
    )


def rename_suggestions_keyboard(
    submission_id: int, suggestions: list[str]
) -> InlineKeyboardMarkup:
    """1-tap closest roster match buttons shown above the rename prompt."""
    rows: list[list[InlineKeyboardButton]] = [
        [
            InlineKeyboardButton(
                text=f"👤 {name}",
                callback_data=f"sub:pickname:{submission_id}:{idx}",
            )
        ]
        for idx, name in enumerate(suggestions[:4])
    ]
    rows.append(
        [
            InlineKeyboardButton(
                text="❌ Bekor qilish",
                callback_data=f"sub:cancel_edit:{submission_id}",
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
