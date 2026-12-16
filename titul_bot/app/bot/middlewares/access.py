"""Strict owner-controlled access whitelist outer middleware for Aiogram 3.

Policy:
  * If ``settings.ADMIN_IDS`` is empty, open access is preserved (local/test mode).
  * If ``settings.ADMIN_IDS`` is configured:
      - ONLY users in ``ADMIN_IDS`` and active, non-expired ``AllowedUser``
        records explicitly added by an admin may use teacher/admin features.
      - No self-signup, no open registration, and no unsolicited notifications
        to admins from strangers.
      - ``/start join_<group_id>`` (and the active ``StudentOnboarding`` flow)
        is permitted ONLY when ``<group_id>`` matches an existing ``StudentGroup``
        so students can receive their personal results without gaining teacher
        access.
      - All other unauthorized users receive ONLY:
        ``🔒 Bu bot yopiq tizim. Foydalanish uchun admin ruxsati kerak.``
"""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable

from aiogram import BaseMiddleware
from aiogram.types import CallbackQuery, Message, TelegramObject

from app.bot.states import StudentOnboarding
from app.config import settings
from app.db.repository import get_group, is_user_allowed
from app.db.session import async_session_factory

logger = logging.getLogger(__name__)

LOCKED_BOT_MESSAGE = (
    "🔒 Bu bot yopiq tizim. Foydalanish uchun admin ruxsati kerak."
)


def _extract_student_join_group_id(event: Message) -> int | None:
    text = (event.text or "").strip()
    if not text.startswith("/start"):
        return None
    parts = text.split(maxsplit=1)
    if len(parts) < 2:
        return None
    arg = parts[1].strip()
    if arg.startswith("join_") and arg[5:].isdigit():
        return int(arg[5:])
    return None


def _extract_student_confirm_group_id(event: CallbackQuery) -> int | None:
    data = event.data or ""
    if data.startswith(("student:confirm:", "student:confirm_raw:")):
        parts = data.split(":")
        if len(parts) >= 3 and parts[2].isdigit():
            return int(parts[2])
    return None


class AccessControlMiddleware(BaseMiddleware):
    """Outer middleware enforcing strict private owner/whitelist access."""

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        admin_ids = settings.admin_ids_set
        if not admin_ids:
            return await handler(event, data)

        user = getattr(event, "from_user", None)
        if user is None:
            return await handler(event, data)

        user_id = int(user.id)
        if user_id in admin_ids:
            return await handler(event, data)

        # Allow student result onboarding ONLY for valid existing StudentGroups
        if isinstance(event, Message):
            join_gid = _extract_student_join_group_id(event)
            if join_gid is not None:
                async with async_session_factory() as session:
                    if await get_group(session, group_id=join_gid) is not None:
                        return await handler(event, data)

        if isinstance(event, CallbackQuery):
            confirm_gid = _extract_student_confirm_group_id(event)
            if confirm_gid is not None:
                async with async_session_factory() as session:
                    if await get_group(session, group_id=confirm_gid) is not None:
                        return await handler(event, data)

        state = data.get("state")
        if state is not None:
            try:
                cur_state = await state.get_state()
                if cur_state == StudentOnboarding.waiting_for_name.state:
                    st_data = await state.get_data()
                    join_gid = st_data.get("join_group_id")
                    if join_gid is not None:
                        async with async_session_factory() as session:
                            if await get_group(session, group_id=int(join_gid)) is not None:
                                return await handler(event, data)
            except Exception:  # noqa: BLE001
                pass

        # Check database whitelist (AllowedUser) explicitly managed by admin
        async with async_session_factory() as session:
            allowed = await is_user_allowed(
                session,
                telegram_user_id=user_id,
                username=getattr(user, "username", None),
            )
            if allowed:
                await session.commit()
                return await handler(event, data)

        # Strict block: plain Uzbek message only, no self-signup or admin spam
        if isinstance(event, Message):
            await event.answer(LOCKED_BOT_MESSAGE)
        elif isinstance(event, CallbackQuery):
            if event.message is not None and hasattr(event.message, "answer"):
                await event.message.answer(LOCKED_BOT_MESSAGE)
            try:
                await event.answer(LOCKED_BOT_MESSAGE, show_alert=True)
            except Exception:  # noqa: BLE001
                pass
        return None
