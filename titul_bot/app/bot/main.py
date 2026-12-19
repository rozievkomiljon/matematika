"""Phase 4/5 — Aiogram 3 bot entry point.

Wires up the bot, dispatcher, and all handler routers. Intended to be
importable without a live bot token (the Dispatcher is created lazily in
``main()``).
"""

from __future__ import annotations

import asyncio
import logging

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.enums import ParseMode
from aiogram.fsm.storage.memory import MemoryStorage

from app.config import settings
from app.db.session import close_db, init_db
from app.services.cleanup_service import cleanup_old_files
from app.bot.handlers.exam import router as exam_router
from app.bot.handlers.scan import router as scan_router
from app.bot.handlers.export import router as export_router
from app.bot.middlewares.access import AccessControlMiddleware

logger = logging.getLogger(__name__)


def build_dispatcher() -> Dispatcher:
    """Create and configure the Dispatcher with middlewares and all routers."""
    dp = Dispatcher(storage=MemoryStorage())
    access_mw = AccessControlMiddleware()
    dp.message.outer_middleware.register(access_mw)
    dp.callback_query.outer_middleware.register(access_mw)
    dp.include_router(exam_router)
    dp.include_router(scan_router)
    dp.include_router(export_router)
    return dp


async def main() -> None:
    """Run the bot (long polling)."""
    if not settings.TELEGRAM_BOT_TOKEN:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN is not set. Copy .env.example to .env and fill it in."
        )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Initialize database tables and clean up expired uploads/exports
    await init_db()
    await asyncio.to_thread(
        cleanup_old_files, ("uploads", "exports"), settings.CLEANUP_MAX_AGE_DAYS
    )

    bot = Bot(
        token=settings.TELEGRAM_BOT_TOKEN,
        session=AiohttpSession(timeout=120),
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = build_dispatcher()

    try:
        logger.info("Starting Titul Varaq bot (long polling)...")
        await dp.start_polling(bot)
    finally:
        await close_db()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
