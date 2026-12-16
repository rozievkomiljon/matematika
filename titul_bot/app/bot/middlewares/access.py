"""Owner-controlled access whitelist outer middleware for Aiogram 3.

Behavior:
  * If ``settings.ADMIN_IDS`` is empty, open access is preserved (backward
    compatible with local development and existing tests).
  * If ``settings.ADMIN_IDS`` is configured:
      - Users in ``ADMIN_IDS`` are always allowed.
      - Active, non-expired ``AllowedUser`` rows are allowed.
      - Students onboarding via ``/start join_<group_id>``, the
        ``StudentOnboarding`` FSM state, and ``student:confirm*`` callbacks are
        ALWAYS allowed so students can link their Telegram accounts without
        gaining teacher access.
      - The ``access:request`` callback is allowed so unauthorized users can
        submit an access request to all admins.
      - All other unauthorized users receive a polite Uzbek locked-system
        notice with a 1-tap ``"📩 Ruxsat so'rash"`` button.
"""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable

from aiogram import BaseMiddleware
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    TelegramObject,
)

from app.bot.states import StudentOnboarding
from app.config import settings
from app.db.repository import is_user_allowed
from app.db.session import async_session_factory

logger = logging.getLogger(__name__)

LOCKED_BOT_MESSAGE = (
    "🔒 Bu bot yopiq tizim. Foydalanish uchun admin ruxsati kerak."
)


def build_access_request_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="📩 Ruxsat so'rash",
                    callback_data="access:request",
                )
            ]
        ]
    )


def _is_student_onboarding_message(event: Message) -> bool:
    text = (event.text or "").strip()
    if not text:
        return False
    if text.startswith("/start"):
        parts = text.split(maxsplit=1)
        if len(parts) > 1 and parts[1].strip().startswith("join_"):
            return True
    return False


def _is_student_or_access_callback(event: CallbackQuery) -> bool:
    data = event.data or ""
    return (
        data == "access:request"
        or data.startswith("student:confirm:")
        or data.startswith("student:confirm_raw:")
    )


class AccessControlMiddleware(BaseMiddleware):
    """Outer middleware enforcing owner-managed whitelist access."""

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        admin_ids = settings.admin_ids_set
        if not admin_ids:
            # Open access mode when ADMIN_IDS is not configured
            return await handler(event, data)

        user = getattr(event, "from_user", None)
        if user is None:
            return await handler(event, data)

        user_id = int(user.id)
        if user_id in admin_ids:
            return await handler(event, data)

        # Always permit student onboarding & access-request callback
        if isinstance(event, Message) and _is_student_onboarding_message(event):
            return await handler(event, data)
        if isinstance(event, CallbackQuery) and _is_student_or_access_callback(event):
            return await handler(event, data)

        state = data.get("state")
        if state is not None:
            try:
                cur_state = await state.get_state()
                if cur_state == StudentOnboarding.waiting_for_name.state:
                    return await handler(event, data)
            except Exception:  # noqa: BLE001
                pass

        # Check database whitelist (AllowedUser)
        async with async_session_factory() as session:
            allowed = await is_user_allowed(
                session,
                telegram_user_id=user_id,
                username=getattr(user, "username", None),
            )
            if allowed:
                await session.commit()
                return await handler(event, data)

        # Unauthorized: reply politely with 1-tap access request button
        kb = build_access_request_keyboard()
        if isinstance(event, Message):
            await event.answer(LOCKED_BOT_MESSAGE, reply_markup=kb)
        elif isinstance(event, CallbackQuery):
            if event.message is not None and hasattr(event.message, "answer"):
                await event.message.answer(LOCKED_BOT_MESSAGE, reply_markup=kb)
            try:
                await event.answer("🔒 Admin ruxsati kerak.", show_alert=True)
            except Exception:  # noqa: BLE001
                pass
        return None
