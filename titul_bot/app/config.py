"""Application configuration powered by Pydantic Settings.

Values are read from environment variables and an optional ``.env`` file.
Copy ``.env.example`` to ``.env`` and fill in the real secrets before running.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Telegram Bot
    TELEGRAM_BOT_TOKEN: str = ""
    BOT_USERNAME: str = ""
    # Comma-separated owner/admin Telegram user IDs (empty = open access)
    ADMIN_IDS: str = ""

    # Database (async SQLAlchemy + aiosqlite for dev/tests)
    DATABASE_URL: str = "sqlite+aiosqlite:///./titul.db"

    # Webhook (used when running in webhook mode instead of long polling)
    WEBHOOK_URL: str | None = None
    WEBHOOK_SECRET: str = ""

    # Environment
    APP_ENV: str = "dev"

    # OCR / Vision (used for student name + open-answer handwriting crops)
    OCR_MODE: str = "mock"                      # "mock" for offline/dev, "real" for API
    OCR_API_BASE_URL: str = "http://localhost:8000/v1"
    OCR_API_KEY: str = ""
    OCR_MODEL: str = "gpt-4o-mini"

    # Optional Fallback Vision endpoint (retried once on 429/5xx/timeout/bad JSON)
    OCR_FALLBACK_BASE_URL: str = ""
    OCR_FALLBACK_API_KEY: str = ""
    OCR_FALLBACK_MODEL: str = ""

    # Per-request Vision OCR timeout (seconds); keeps polling responsive.
    OCR_TIMEOUT_SECONDS: float = 90.0

    # Auto Free-First OpenRouter Vision Router (DeepSeek remains last-resort paid fallback)
    OCR_AUTO_FREE_ENABLED: bool = True
    OCR_FREE_DISCOVERY_TTL_SEC: int = 21600  # 6 hours
    OCR_FREE_TIMEOUT_SEC: float = 25.0
    OCR_FREE_MAX_CANDIDATES: int = 5
    OCR_FREE_SEED_MODELS: str = (
        "nvidia/nemotron-3.5-super-vl:free,"
        "google/gemma-4-26b-a4b-it:free,"
        "particle-ai/particle-1:free"
    )
    OCR_PAID_FALLBACK_MODEL: str = "deepseek/deepseek-v4.1-flash-1214"  # empty = fall back to OCR_MODEL

    # Database pool tuning (used for PostgreSQL/Neon; ignored for SQLite)
    DB_POOL_SIZE: int = 5
    DB_MAX_OVERFLOW: int = 10
    DB_POOL_RECYCLE_SECONDS: int = 1800

    # Safety-net cleanup of any orphan temp files older than N days (default 1 day)
    CLEANUP_MAX_AGE_DAYS: int = 1

    # Abuse / OOM protection limits (tuned for 700 MB RAM VPS)
    RATE_LIMIT_SCAN_PER_MIN: int = 12
    RATE_LIMIT_MUTATION_PER_MIN: int = 60
    RATE_LIMIT_EXPORT_PER_MIN: int = 15
    PDF_MAX_PAGES: int = 100
    MAX_IMAGE_PIXELS: int = 25_000_000

    # WebApp / Dev
    DEV_MODE: bool = False                      # bypass Telegram initData validation in dev (MUST be False in production)
    WEBAPP_URL: str = ""                        # public HTTPS URL for Mini App (e.g. https://titul.example.com)

    @property
    def admin_ids_set(self) -> set[int]:
        """Parse comma-separated ``ADMIN_IDS`` into a set of integer Telegram IDs."""
        ids: set[int] = set()
        for raw in (self.ADMIN_IDS or "").split(","):
            token = raw.strip()
            if token and token.lstrip("-").isdigit():
                ids.add(int(token))
        return ids


settings = Settings()
