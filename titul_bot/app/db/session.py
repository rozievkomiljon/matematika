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
    AsyncConnection,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.config import settings


# Declarative list of additive, zero-downtime column migrations:
# (table_name, column_name, sqlite_ddl, postgres_ddl)
SCHEMA_COLUMN_MIGRATIONS: tuple[tuple[str, str, str, str], ...] = (
    ("exams", "roster_json", "JSON", "JSON"),
    (
        "exams",
        "group_id",
        "INTEGER REFERENCES student_groups(id) ON DELETE SET NULL",
        "INTEGER REFERENCES student_groups(id) ON DELETE SET NULL",
    ),
    ("exams", "variants_json", "JSON", "JSON"),
    ("exams", "telegram_chat_id", "BIGINT", "BIGINT"),
    ("student_groups", "telegram_chat_id", "BIGINT", "BIGINT"),
    (
        "student_groups",
        "category",
        "VARCHAR(64) DEFAULT 'Boshqa'",
        "VARCHAR(64) DEFAULT 'Boshqa'",
    ),
    ("student_groups", "schedule_note", "VARCHAR(255)", "VARCHAR(255)"),
    ("students", "telegram_user_id", "BIGINT", "BIGINT"),
    (
        "submissions",
        "variant",
        "VARCHAR(16) NOT NULL DEFAULT '1'",
        "VARCHAR(16) NOT NULL DEFAULT '1'",
    ),
    ("submissions", "telegram_file_id", "VARCHAR(255)", "VARCHAR(255)"),
)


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


async def _existing_table_columns(
    conn: AsyncConnection, table: str
) -> set[str] | None:
    """Return existing column names for ``table``, or ``None`` if table is absent."""
    dialect = conn.dialect.name
    if dialect == "sqlite":
        tbl_row = (
            await conn.execute(
                text(
                    "SELECT name FROM sqlite_master "
                    "WHERE type='table' AND name = :tbl"
                ),
                {"tbl": table},
            )
        ).first()
        if tbl_row is None:
            return None
        rows = (await conn.execute(text(f"PRAGMA table_info({table})"))).fetchall()
        return {str(row[1]) for row in rows}

    # PostgreSQL / Neon (and ANSI information_schema-compatible databases)
    tbl_row = (
        await conn.execute(
            text(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = current_schema() AND table_name = :tbl"
            ),
            {"tbl": table},
        )
    ).first()
    if tbl_row is None:
        return None
    rows = (
        await conn.execute(
            text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = current_schema() AND table_name = :tbl"
            ),
            {"tbl": table},
        )
    ).fetchall()
    return {str(row[0]) for row in rows}


# Indexes that must also exist on legacy DBs upgraded via ALTER TABLE.
SCHEMA_INDEX_MIGRATIONS: tuple[tuple[str, str, str], ...] = (
    ("exams", "ix_exams_group_id", "CREATE INDEX IF NOT EXISTS ix_exams_group_id ON exams (group_id)"),
    (
        "students",
        "ix_students_telegram_user_id",
        "CREATE INDEX IF NOT EXISTS ix_students_telegram_user_id ON students (telegram_user_id)",
    ),
)


async def ensure_schema_columns(
    conn: AsyncConnection,
) -> list[tuple[str, str]]:
    """Idempotently add missing additive columns on SQLite and PostgreSQL/Neon.

    Safe to call on every startup without losing existing data. Returns the
    list of ``(table_name, column_name)`` pairs that were added.
    """
    added: list[tuple[str, str]] = []
    dialect = conn.dialect.name
    col_cache: dict[str, set[str] | None] = {}

    for table, column, sqlite_ddl, pg_ddl in SCHEMA_COLUMN_MIGRATIONS:
        if table not in col_cache:
            col_cache[table] = await _existing_table_columns(conn, table)
        existing = col_cache[table]
        if existing is None or column in existing:
            continue

        if dialect == "sqlite":
            ddl = sqlite_ddl
            stmt = f"ALTER TABLE {table} ADD COLUMN {column} {ddl}"
        else:
            ddl = pg_ddl
            stmt = f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {ddl}"

        await conn.execute(text(stmt))
        existing.add(column)
        added.append((table, column))

    # Ensure matching indexes exist on legacy tables that received columns via ALTER TABLE.
    for table, _index_name, create_index_sql in SCHEMA_INDEX_MIGRATIONS:
        if table not in col_cache:
            col_cache[table] = await _existing_table_columns(conn, table)
        if col_cache[table] is not None:
            await conn.execute(text(create_index_sql))

    return added


async def init_db() -> None:
    """Create all tables defined on ``Base`` and apply additive column migrations."""
    # Ensure ORM models are registered on Base.metadata before create_all.
    import app.db.models  # noqa: F401

    url = make_url(settings.DATABASE_URL)
    if url.drivername.startswith("sqlite") and url.database and url.database != ":memory:":
        db_dir = os.path.dirname(os.path.abspath(url.database))
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await ensure_schema_columns(conn)


async def close_db() -> None:
    """Dispose the async engine connection pool. Call on app shutdown."""
    await engine.dispose()
