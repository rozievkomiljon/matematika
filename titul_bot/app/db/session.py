"""Async SQLAlchemy engine, session factory and declarative base.

The default URL is SQLite for local development. Switching to PostgreSQL/Neon
only requires a DSN such as::

    DATABASE_URL=postgresql+asyncpg://USER:PASSWORD@HOST/DB?ssl=require

``asyncpg`` must be installed (see ``requirements.txt``). Pool sizes,
overflow and recycling are configurable via ``DB_*`` settings and are ignored
for SQLite.
"""

import os
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.config import settings


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


def _engine_kwargs(database_url: str | None = None) -> dict[str, Any]:
    """Build dialect-aware ``create_async_engine`` options.

    SQLite gets a busy timeout so concurrent scans tolerate short write locks;
    PostgreSQL/Neon gets a small pool, ``pool_pre_ping`` and ``pool_recycle`` so
    idle connections are refreshed before Neon drops them.
    """
    url = make_url(database_url or settings.DATABASE_URL)
    kwargs: dict[str, Any] = {"echo": False, "pool_pre_ping": True}
    if url.drivername.startswith("sqlite"):
        kwargs["connect_args"] = {"timeout": 30}
    else:
        kwargs.update(
            pool_size=settings.DB_POOL_SIZE,
            max_overflow=settings.DB_MAX_OVERFLOW,
            pool_recycle=settings.DB_POOL_RECYCLE_SECONDS,
        )
    return kwargs


engine = create_async_engine(settings.DATABASE_URL, **_engine_kwargs())

async_session_factory = async_sessionmaker(
    engine,
    expire_on_commit=False,
    class_=AsyncSession,
)


async def get_db() -> AsyncSession:
    """FastAPI dependency that yields an async DB session."""
    async with async_session_factory() as session:
        yield session


async def init_db() -> None:
    """Create all tables defined on ``Base`` and apply lightweight column migrations."""
    url = make_url(settings.DATABASE_URL)
    if url.drivername.startswith("sqlite") and url.database and url.database != ":memory:":
        db_dir = os.path.dirname(os.path.abspath(url.database))
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        # Ensure newly added nullable columns exist on pre-existing SQLite DBs
        if conn.dialect.name == "sqlite":
            cols = (await conn.execute(text("PRAGMA table_info(exams)"))).fetchall()
            col_names = {row[1] for row in cols}
            if "roster_json" not in col_names:
                await conn.execute(text("ALTER TABLE exams ADD COLUMN roster_json JSON"))
            if "group_id" not in col_names:
                await conn.execute(
                    text(
                        "ALTER TABLE exams ADD COLUMN group_id INTEGER "
                        "REFERENCES student_groups(id) ON DELETE SET NULL"
                    )
                )


async def close_db() -> None:
    """Dispose the async engine connection pool. Call on app shutdown."""
    await engine.dispose()
