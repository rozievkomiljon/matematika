"""Async SQLAlchemy engine, session factory and declarative base."""

import os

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


engine = create_async_engine(settings.DATABASE_URL, echo=False, pool_pre_ping=True)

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
