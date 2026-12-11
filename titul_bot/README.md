# titul_bot — Math Exam Answer Sheet ("Titul Varaq") Telegram Bot + Mini App Scanner

Dynamic A4 PDF answer sheet generator, OpenCV ArUco OMR scanner, SymPy math equivalence grader, Aiogram 3 Telegram bot, and FastAPI + Telegram Mini App camera scanner.

## Stack

- **Python 3.12+** (tested on Python 3.13)
- **FastAPI** + **Uvicorn** (`app/api/main.py`)
- **Aiogram 3** (`app/bot/main.py`)
- **SQLAlchemy 2.0 (async)** + `aiosqlite`
- **OpenCV** (`opencv-contrib-python-headless`) + **ReportLab** + **SymPy** + **OpenPyXL**
- **pytest** + **pytest-asyncio**

## Directory structure

```text
titul_bot/
  app/
    config.py                 # Pydantic-settings configuration
    db/
      session.py              # Async engine, session factory, init_db, close_db
      models.py               # Teacher, Exam, Submission ORM models
      repository.py           # Async CRUD layer
    services/
      sheet_generator.py      # Dynamic A4 PDF + ArUco + QR + template_map
      omr_engine.py           # Perspective warp, bubble classifier, annotation
      ocr_service.py          # MockOCRProvider + OpenAI-compatible Vision OCR
      math_grader.py          # SymPy symbolic math equivalence grader
      export_service.py       # Uzbek ranking text, .xlsx, .zip exports
    bot/
      main.py                 # Aiogram 3 polling entrypoint
      keyboards.py            # Reply & inline keyboards (+ Mini App WebApp button)
      states.py               # FSM states
      handlers/
        exam.py               # Exam creation, presets, answer-key parser, dashboard
        scan.py               # Photo/album OMR scan + rename/score-edit handlers
        export.py             # Excel (.xlsx) & ZIP exports
    api/
      main.py                 # FastAPI backend (/health, /scanner, /api/scan, /api/submissions/{id})
    webapp/
      index.html              # Single-file Telegram Mini App camera scanner
  tests/                      # Phase 0..5 test suite
  Dockerfile
  docker-compose.yml
  requirements.txt
  .env.example
```

## Local Setup

```bash
cd titul_bot
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Edit .env with TELEGRAM_BOT_TOKEN, WEBAPP_URL (optional), OCR_MODE, etc.
```

## Run Locally (API + Bot)

Run the FastAPI server and the Telegram bot in two terminals from inside `titul_bot/`:

```bash
# Terminal 1 — FastAPI Scanner API & Mini App
uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 — Aiogram 3 Telegram Bot
python -m app.bot.main
```

- Health check: `http://localhost:8000/health`
- Mini App scanner UI: `http://localhost:8000/scanner?exam_id=1`

## Run with Docker Compose

```bash
cp .env.example .env
# Fill TELEGRAM_BOT_TOKEN and WEBAPP_URL in .env
docker compose up -d --build
```

## Run Tests

```bash
pytest -v
```
