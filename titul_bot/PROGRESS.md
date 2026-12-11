# PROGRESS.md — Titul Varaq Bot & Mini App Scanner

## Maqsad
Matematika imtihonlarining dinamik A4 titul varaqlarini PDF ko'rinishida yaratish, OpenCV ArUco OMR + Vision OCR + SymPy yordamida avtomatik tekshirish, Telegram bot hamda Telegram Mini App kamera skaneri orqali natijalarni boshqarish va eksport qilish.

## Bajarildi
- **Phase 0**: Loyiha strukturasi, `app/config.py`, SQLAlchemy 2.0 async modellar (`Teacher`, `Exam`, `Submission`) va CRUD (`app/db/repository.py`).
- **Phase 1**: Dinamik A4 PDF generator (`app/services/sheet_generator.py`) — 4 ta ArUco marker, QR kod, `mcq_4`, `mcq_6`, `open_single`, `open_ab` bo'limlari va `template_map_json`.
- **Phase 2**: OpenCV OMR dvigateli (`app/services/omr_engine.py`) — perspektiv tekislash, yorug'lik normalizatsiyasi, QR o'qish, yopiq savollar tasnifi (`filled`, `blank`, `double_mark`, `low_confidence`), qo'lyozma qirqish va annotatsiyali JPG saqlash.
- **Phase 3**: SymPy matematik ekvivalentlik tekshirgichi (`app/services/math_grader.py`) va Vision OCR (`app/services/ocr_service.py`: `MockOCRProvider`, `OpenAICompatibleVisionOCR`).
- **Phase 4**: Aiogram 3 bot handlerlari (`exam.py`, `scan.py`, `export.py`), klaviaturalar (`keyboards.py`), holatlar (`states.py`) va Excel/ZIP eksport (`export_service.py`).
- **Phase 5**:
  - FastAPI backend (`app/api/main.py`): `GET /health`, `GET /scanner`, `POST /api/scan`, `PATCH /api/submissions/{submission_id}`, `lifespan` ichida `init_db()` / `close_db()`.
  - `POST /api/scan` va `annotate_and_save` dagi `total=0` muammosi ildizidan tuzatildi: `Exam.answer_key_json` (`{"closed": ..., "open": ...}`), `grade_submission`, `annotate_and_save` va `PATCH` qayta generatsiyasi to'liq uyg'unlashtirildi.
  - Telegram Mini App skaner (`app/webapp/index.html`): `facingMode: "environment"`, A4 burchak ramkasi, `/api/scan` yuklash, inline ism/ball `PATCH` tahrirlash va "Keyingi varaq" sikli (kamera aks ettirish va JS xatolari tuzatildi).
  - Exam Dashboard'ga `WEBAPP_URL` mavjud bo'lganda `"📷 Jonli Skaner (Mini App)"` tugmasi qo'shildi (`app/bot/keyboards.py`).
  - `Dockerfile` (`curl` bilan), `docker-compose.yml`, `.env.example`, `README.md` yangilandi.
  - `tests/test_api.py` va `tests/test_bot_services.py` da `await engine.dispose()` bilan `SAWarning` to'liq bartaraf etildi; barcha 65 ta test muvaffaqiyatli o'tdi.

- **Phase 6**:
  - `math_grader.py`: o'zbek/MDH matematik belgilari (`ctg`/`arcctg`, `tg`/`arctg`, `lg(x)` -> `log(x, 10)`, `ln` -> `log`, `e` -> `sympy.E`).
  - `omr_engine.py`: ochiq savollar uchun ink pre-filter (`< 0.008` qora piksel -> `"blank"`, OCR gridga qo'shilmaydi; barchasi bo'sh bo'lsa `open_grid_bytes=None`).
  - `scan.py` & `api/main.py`: `asyncio.to_thread` bilan bloklanmaydigan OpenCV, `asyncio.Semaphore(3)` albom parallelligi.
  - `webapp/index.html`: yuklashdan oldin rasmni offscreen `<canvas>` da max `1600px` va `0.82` JPEG sifatigacha siqish.
  - `roster_matcher.py`, `Exam.roster_json`, Exam Dashboard `"👥 O'quvchilar ro'yxati"` oqimi va fuzzy OCR ism moslashtirish (`difflib.SequenceMatcher`).

- **Phase 7**:
  - `StudentGroup` modeli (`app/db/models.py`), `Exam.group_id` FK (`ondelete="SET NULL"`) va `init_db()` SQLite migratsiyasi.
  - Repository CRUD (`create_group`, `list_groups`, `rename_group`, `update_group_roster`, `delete_group`, `rename_exam`, `regrade_exam_submissions`, `override_submission_question`).
  - Asosiy menyuda `"👥 Mening guruhlarim"`, guruh boshqaruvi va `"📊 Guruh statistikasi"` (`format_group_statistics`).
  - `"➕ Yangi imtihon"` da 1-tap guruh tanlash, Exam Dashboard'da `"✏️ Imtihonni nomlash"` va `"🔑 Kalitni tahrirlash"` (barcha varaqlarni qayta tekshirish).
  - `"✏️ Ismni o'zgartirish"` da top-4 yaqin ro'yxat takliflari (`top_roster_matches`) va `"🔢 Ball/Javobni tuzatish"` da 1-tap savol override (`+1`).

- **Runtime Audit & Handler Smoke Tests**:
  - `akey_text` / `akey_scan` da `edit_text(..., reply_markup=CANCEL_KEYBOARD)` (`ReplyKeyboardMarkup` Pydantic xatosi) bartaraf etildi.
  - `exam:list` (`⬅️ Orqaga`) handler qo'shildi, `exam:cancel` `CallbackQuery`/`Message` to'qnashuvi va global `"❌ Bekor qilish"` barcha FSM holatlari uchun tuzatildi.
  - `exam.py` va `export.py` o'rtasidagi dublikat `dashboard:results:` handler olib tashlanib Excel/ZIP eksport tugmalari tiklandi.
  - `Bot(..., default=DefaultBotProperties(parse_mode=ParseMode.HTML))` yoqildi va `exam.py`, `scan.py`, `export_service.py`, `api/main.py` da `html.escape(...)` qo'llandi.
  - `delete_submission` qo'shildi, PDF/eksport fayl nomlari va papkalar (`uploads/pdfs`, `exports`, `data`) xavfsizlashtirildi, `tests/test_bot_handlers.py` (77/77 pass) qo'shildi.

- **Phase 8**:
  - `omr_engine.py`: `is_aruco_sheet_present()` va `warp_document_fallback()` (4-burchak qog'oz/jadval konturi perspektiv tekislash + LAB CLAHE fallback).
  - `ocr_service.py`: `extract_full_sheet(image_bytes, sections, answer_key)` (`OCRProvider`, `OpenAICompatibleVisionOCR` high-detail JPEG `quality=90` max `2000px`, `MockOCRProvider`) va `full_sheet_to_grader_inputs()`.
  - `scan.py` & `api/main.py`: ArUco topilmaganda (`SheetDetectionError`) faol imtihon bo'yicha avtomatik tashqi BMB/Abiturient varaq fallback zanjiri ulandi.

- **Phase 9**:
  - `rasch_service.py`: adaptiv 1/2/3 ballik vaznlash (`p_q >= 0.70 -> 1`, `0.40..0.70 -> 2`, `< 0.40 -> 3`), `A+..C` darajalar va top-5 eng qiyin savollar.
  - `export_service.py`: `format_exam_results` da vaznli tartiblash + 3 ballik eng qiyin savollar footer, `export_exam_excel` da 4 ta vaznli ustun va 2-varaqa `"Savollar tahlili"`.
  - `config.py`, `.env.example`, `ocr_service.py`: `OCR_FALLBACK_*` zanjiri (`429`/`5xx`/timeout/bad JSON da retry), `response_format` fallback va markdown code-fence tozalash.
  - `omr_engine.py`: tashqi non-ArUco varaqlar uchun annotatsiya rasmiga pastki yarim-shaffof savol natija chizig'i (`_draw_external_summary_overlay`).
  - `cleanup_service.py`, `bot/main.py`, `api/main.py`: ishga tushganda 30 kundan eski `uploads/` va `exports/` fayllarini avtomatik tozalash.

## Jarayonda
- Hozircha ochiq texnik vazifa yo'q; Phase 0–9 to'liq yakunlangan.

## Keyingi qadamlar
- Real muhitda `.env` faylga `TELEGRAM_BOT_TOKEN`, `WEBAPP_URL` (HTTPS) va ixtiyoriy `OCR_MODE=real` sozlamalarini kiritib ishga tushirish.
- Zarurat bo'lsa Docker Compose (`docker compose up -d --build`) orqali serverga joylashtirish.

## Muhim qarorlar
- `Exam.answer_key_json` uchun yagona kanonik format `{"closed": {...}, "open": {...}}` sifatida belgilandi (`grade_submission` esa eski flat kalitlar bilan ham mos ishlaydi).
- `annotate_and_save` `grade_submission` dan kelgan `score`/`total`/`percentage` qiymatlarini to'g'ridan-to'g'ri ishlatadi, shu bilan Phase 2 `answers` formati bilan ham moslik saqlab qolindi.
- Rear kamera (`facingMode: "environment"`) tasviri gorizontal akslantirilmasligi shart, aks holda ArUco va QR kodlar teskari bo'lib qoladi.
