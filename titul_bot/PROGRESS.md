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

- **Live-Testing Bug Fixes**:
  - `scan.py` & `exam.py`: tahrirlash (`_finish_submission_edit`) dan keyin `active_exam_id` / `scan_exam_id` FSM da saqlanadi, yo'q bo'lsa o'qituvchining oxirgi imtihoniga avtomatik fallback qilinadi; anomaliyalar `> 8` bo'lsa ixcham xulosa ko'rsatiladi.
  - `omr_engine.py`: `warp_sheet` va `is_aruco_sheet_present` kamida 3 ta haqiqiy `ArucoDetector` ID (`0..3`) dekodlanishini talab qiladi, shunda BMB burchak belgilari soxta ArUco sifatida ushlanmaydi.
  - `ocr_service.py` & `api/main.py`: `OpenAICompatibleVisionOCR` HTTP/API xatolarini loglaydi (`timeout=90.0`) va foydalanuvchiga aniq `RuntimeError("Vision OCR xatosi (HTTP ...): ...")` qaytaradi.
  - `bot/main.py` & `scan.py`: `AiohttpSession(timeout=120)`, `_download_file_with_retry(..., retries=3)` (1s backoff) va tarmoq uzilganda tushunarli o'zbekcha xabar qo'shildi.

- **Phase 10 — Hybrid CV + Region-cropped OCR**:
  - `warp_document_fallback` endi faqat tashqi varaqning to'liq konturini (maydon 65–98%, bbox ≥75% W/H, aspect 1.2–1.6) tekislaydi; ichki javob jadvali konturiga kesilmaydi.
  - `classify_closed_questions`: `UNCERTAIN_THRESHOLD = 0.25` qo'shildi — `blank (0.18)` va `filled (0.45)` orasidagi chegaraviy belgilar `"uncertain"` deb belgilanadi.
  - `crop_uncertain_rows()` (`omr_engine.py`): faqat `uncertain` savollar uchun butun javob qatori (barcha variant pufakchalari) bitta crop sifatida Vision OCR ga yuboriladi; `scan.py` va `api/main.py` da ishlatiladi.
  - `ocr_service.py`: `_has_ink()` ink tekshiruvi, `_prepare_crop_batches()` mayda region crop'lar va 4 talik batch, `extract_open_answers_batched()` (bo'sh kataklar Vision'ga yuborilmaydi), `_vision_json_multi()` (bir so'rovda bir nechta rasm), `max_tokens=4096` va ishonchli `_parse_json_safe()` (markdown fence, LaTeX backslash, tashqi `{...}` ajratish, trailing comma).
  - `annotate_and_save`: yuqori ixcham banner (`Ism | Ball/Jami (%)`), to'g'ri javob — yashil halqa + ✓, xato — qizil halqa + ✕, `uncertain`/`blank`/`double_mark` — sariq halqa; haqiqiy javob uchun yashil nuqta.
  - `tests/test_omr_engine.py`: `_parse_json_safe`, `_has_ink`, crop batch (bo'sh katak `""`), verdict ranglari va banner uchun 4 ta yangi test. Jami 92 test PASS.

- **Phase 11 — Teacher Review UX (ixcham kartalar, 1-tap tuzatish, albom xulosasi)**:
  - `app/bot/result_format.py`: yangi `compress_ranges()` (`1–15, 22 (16 ta)`), `build_result_caption()` (`✅/❌/⚠️` badge, `❌ Xato`, `⚠️ Bo'sh`, `⚠️ Shubhali` ixcham qatorlar, 1024 belgi limiti, HTML escape), `build_batch_summary()` (soni, o'rtacha %, top-3, tekshirish kerak soni) va `build_question_detail()`.
  - `keyboards.py`: `submission_actions_keyboard` endi `✏️ Ism`, `🛠 Tuzatish (N)`, `🗑 O'chirish`; `rename_suggestions_keyboard` top-3 fuzzy ism + `✍️ Qo'lda yozish`; yangi `fix_questions_keyboard` (sahifalangan savol gridi: ❌ xato -> ⚠️ shubhali -> 📝 ochiq -> ✅ to'g'ri), `question_actions_keyboard` (`✅/❌` toggle, `✍️ Javob kiritish`), `delete_confirm_keyboard`, `batch_summary_keyboard`, `review_nav_keyboard`; `exam_dashboard_keyboard(..., review_count=...)` da `⚠️ Tekshirish kerak` tugmasi.
  - `repository.py`: `get_review_queue()` (`Noma'lum` yoki anomaliyali ishlar, eng eskisidan), `update_submission_question()` (bitta savolni `✅/❌` yoki yangi javob bilan qayta baholash, `answers_json`/`wrong`/`score`/`percentage`/`renamed_filename` va annotatsiyani yangilash).
  - `scan.py`: albom uchun `⏳ Tekshirilmoqda: N/M...` jonli status (bot orqali `edit_message_text`), yakunda Batch Summary Card + `review:start`; `sub:fixmenu:`/`sub:q:`/`sub:toggle:`/`sub:ans:` oqimi, `sub:delask:` -> `sub:delok:` tasdiqlash, `review:start:`/`review:go:`/`review:done:` navbati; barcha tahrir oqimlarida `active_exam_id`/`scan_exam_id` saqlanadi.
  - `tests/test_bot_handlers.py`: 4 ta yangi test (ixcham caption/range, keyboard layout, toggle + qo'lda javob + delete, albom progress/summary/review navbati). Jami 96 test PASS.

- **Phase 12 — Class Analytics, Smart Export & Teacher Productivity**:
  - `rasch_service.py`: `list_exam_questions()` (tabiiy tartib), `build_correctness_matrix()` (har bir ish uchun savol bo'yicha 1/0), `compute_item_analysis()` (savol bo'yicha aniqlik %, eng ko'p uchragan xato javob, xato taqsimoti, Top-3 eng qiyin savol) va `compute_class_statistics()` (qatnashchilar soni, o'rtacha/mediana/maks/min, 5 oraliqli ball taqsimoti).
  - `export_service.py`: yangi `format_exam_analytics()` — `📊 Tahlil (Statistika)` kartasi (qatnashchilar, o'rtacha/mediana/maks/min, ball taqsimoti barlari, eng qiyin savollar va xato foizi) va `format_regrade_summary()` — ommaviy qayta hisoblash yakuni (varaqlar soni, o'rtacha %, eng yuqori/past o'quvchi).
  - Excel eksporti 2 varaqga kengaytirildi: `Natijalar` (o'rin, ism, xom ball/foiz, vaznli ball/jami/%, daraja, savol bo'yicha 1/0 yashil/qizil kataklar, `AVERAGE`/`MAX`/`MIN` formulalari, muzlatilgan sarlavha `C2`, avtomatik ustun kengligi) va `Savollar tahlili` (yechish %, 1/2/3 vazn, to'g'ri javoblar soni, xatolik %, eng ko'p uchragan xato).
  - ZIP eksporti: `{ball}_{jami} - {ism}.jpg` kanonik nomlar (`build_renamed_filename`) va bir xil nomlar uchun xavfsiz ` (2)`, ` (3)` deduplikatsiyasi.
  - `keyboards.py`: Exam Dashboard'da `📊 Tahlil (Statistika)` tugmasi, `exam_analytics_keyboard()` (Excel/ZIP/natijalar) va `regrade_offer_keyboard()` (`🔄 Barchasini qayta hisoblash (N ta)`).
  - `exam.py`: `dashboard:analytics:` kartasi; javob kaliti saqlangach avtomatik qayta hisoblash o'rniga 1-tap taklif (`regrade:run:`) va `format_regrade_summary()` xulosasi; ro'yxat importi `.txt`/`.csv`/`.xlsx` (Excel `openpyxl` bilan o'qiladi, sarlavha qatorlari filtrlanadi), imtihon ro'yxati `StudentGroup` bilan sinxronlanadi.
  - `tests`: item analysis/statistika, analytics kartasi, Excel 2-varaq/formulalar/fill/freeze, ZIP dedup va bot analytics/regrade oqimi uchun yangi testlar. Jami 100 test PASS.

- **Phase 4 — End-to-End Verification & Hardening (production-readiness audit)**:
  - To'liq test korpusi: `python -m pytest -v` → **110 passed, 0 failed, 0 warnings** (23s). Qo'shimcha tekshiruv: `python -W error::DeprecationWarning -W error::UserWarning -m pytest -q` → 110 passed (yashirin `asyncio_default_fixture_loop_scope` deprecation'i `pytest.ini` da aniq `function` deb belgilangach bartaraf etildi).
  - Vision OCR fallback (`ocr_service.py`): birlamchi endpoint HTTP 401/403/429/5xx, timeout yoki tarmoq xatosi bersa, sozlangan fallback endpointga **bitta** retry qilinadi (yagona suratli `_vision_json` va ko'p suratli `_vision_json_multi` ikkalasi ham); ikkalasi ham yiqilsa foydalanuvchiga aniq `RuntimeError("Vision OCR xatosi (HTTP ...)")` qaytadi. Buzilgan JSON, kod-fence, trailing comma, LaTeX backslash va **JSON-object bo'lmagan** javoblar (`[1,2]`, `"matn"`) hammasida `_parse_json_safe` fallback dictni qaytaradi (crash yo'q); `confidence` qiymatlari `_safe_float` bilan xavfsiz o'qiladi (`"high"` → 0.0). Timeout endi `OCR_TIMEOUT_SECONDS` (default 90s) sozlamasidan olinadi.
  - Buzuq/blur/qorong'u/aylantirilgan fotolar (`scan.py`, `omr_engine.py`, `api/main.py`): `_process_single_photo` atrofiga hardening wrapper qo'shildi — `SheetDetectionError`/`cv2.error`/OCR `RuntimeError` polling loopni to'xtatmaydi, foydalanuvchiga o'zbekcha "yorug'lik yaxshi joyda, tekis va to'liq kadrda qayta oling" maslahati yuboriladi. `_decode_image_bytes_sync` buzilgan baytlarni `None` ga aylantiradi; albomdagi har bir rasm ham alohida himoyalangan. API tomonda o'qib bo'lmagan varaq 422, OCR xatosi 502 qaytadi.
  - Xotira/temp fayllar: master-key oqimidagi `tempfile.mkdtemp()` PDF papkasi endi `finally`da `shutil.rmtree` bilan tozalanadi. `cv2.imread`/`imwrite` Windowsda Unicode yo'llarda yiqiladi va handle ushlab qolishi mumkin edi — `omr_engine.read_image()` (`np.fromfile` + `imdecode`) va annotatsiya yozuvi (`Path.write_bytes`) bilan almashtirildi; saqlangan JPG darhol qayta o'qilishi/gitib yozilishi test bilan tasdiqlandi. `cleanup_service` bot va API startida `CLEANUP_MAX_AGE_DAYS` (default 30) muddati bilan `uploads/`+`exports/`ni tozalaydi.
  - Ma'lumotlar bazasi Neon tayyorligi (`app/db/`): barcha so'rovlar SQLAlchemy 2.0 async `select/update` (dialektga xos raw SQL faqat SQLite migratsiya ustunlarida), sessiyalar har doim `async with async_session_factory()` + caller-managed commit; `expire_on_commit=False`. `_engine_kwargs()` dialektga qarab sozlanadi: SQLite'da 30s busy timeout, PostgreSQL/Neonda `pool_size/max_overflow/pool_recycle` + `pool_pre_ping` (Neon idle-connectionlarni yangilash uchun). Neon'ga o'tish uchun faqat `DATABASE_URL=postgresql+asyncpg://...?ssl=require` kerak (`asyncpg` requirements'ga qo'shildi); sxema `init_db()`/`create_all` bilan yaratiladi.
  - `.env.example` yangilandi: Neon DSN misoli, fallback OCR va timeout, DB pool, cleanup muddati, ishga tushirish/test buyruqlari. Yangi testlar: `tests/test_production_hardening.py` (9 ta: 401/timeout/500-multi fallback, malformed JSON, corrupt/dark/rotated helperlar, Unicode read_image, cleanup, engine kwargs, fayl-lock) va `test_bot_handlers.py`da corrupt+qorong'u foto dispatcherni yiqitmasligi. Jami **110 test PASS**.

## Jarayonda
- Hozircha ochiq texnik vazifa yo'q; Phase 0–12 + Phase 4 audit to'liq yakunlangan.

## Keyingi qadamlar
- Real muhitda `.env` faylga `TELEGRAM_BOT_TOKEN`, `WEBAPP_URL` (HTTPS) va ixtiyoriy `OCR_MODE=real` sozlamalarini kiritib ishga tushirish.
- Zarurat bo'lsa Docker Compose (`docker compose up -d --build`) orqali serverga joylashtirish.

## Muhim qarorlar
- Hybrid pipeline: MCQ javoblar deterministik CV bilan tasniflanadi, faqat `uncertain` qatorlar Vision OCR ga yuboriladi; ochiq javoblar `has_ink` bilan filtrlanib, 4 talik region crop batch'larda o'qiladi (to'liq sahifa OCR ishlatilmaydi).
- `Exam.answer_key_json` uchun yagona kanonik format `{"closed": {...}, "open": {...}}` sifatida belgilandi (`grade_submission` esa eski flat kalitlar bilan ham mos ishlaydi).
- `annotate_and_save` `grade_submission` dan kelgan `score`/`total`/`percentage` qiymatlarini to'g'ridan-to'g'ri ishlatadi, shu bilan Phase 2 `answers` formati bilan ham moslik saqlab qolindi.
- Rear kamera (`facingMode: "environment"`) tasviri gorizontal akslantirilmasligi shart, aks holda ArUco va QR kodlar teskari bo'lib qoladi.
- Natija kartasi va tuzatish oqimi `Submission.answers_json` (`closed`/`open`/`wrong`) ni yagona manba sifatida ishlatadi; har bir `✅/❌` yoki qo'lda kiritilgan javobdan so'ng ball, foiz va `renamed_filename` qayta hisoblanadi.
- Telegram `Message.answer()` qaytargan obyekt botga bog'lanmaganligi sababli albom statusi `bot.edit_message_text(chat_id=..., message_id=...)` orqali yangilanadi (loyihada `Aiogram 3.34`).
- Savol darajasidagi tahlil `Submission.answers_json` (`closed`/`open`) asosida hisoblanadi; ochiq javoblar `are_math_equivalent` bilan solishtiriladi, shuning uchun `0,5` va `1/2` bir xil to'g'ri deb olinadi.
- Excel'dagi `1/0` savol kataklari va tahlil varag'i `Natijalar` varag'idagi ma'lumotlarga mos bo'lishi shart; savollar tartibi har doim `list_exam_questions()` (tabiiy raqamli tartib) bilan belgilanadi.
- Javob kaliti o'zgargach ommaviy qayta hisoblash endi majburiy emas: o'qituvchiga `🔄 Barchasini qayta hisoblash (N ta)` 1-tap taklifi ko'rsatiladi (kalitni saqlash tez bo'lishi uchun).
- Ro'yxat importida `.xlsx` `openpyxl` orqali faqat o'qish rejimida ochiladi, sarlavha qatorlari (`Ism-familiya`, `FIO`, `№`) va sof raqamli qatorlar e'tiborsiz qoldiriladi.
- Vision OCR har doim primary → fallback (1 retry) zanjiri bilan ishlaydi; malformed JSON hech qachon pipeline'ni yiqitmaydi — `_parse_json_safe` fallback dict qaytaradi, ikkala endpoint ham yiqilsa aniq HTTP diagnostikasi foydalanuvchiga yetkaziladi.
- Skanerlash pipeline'idagi har qanday `cv2.error`/`SheetDetectionError`/OCR xatosi polling loopga chiqmaydi: foydalanuvchi o'zbekcha qayta rasmga olish maslahatini oladi (bot hardening wrapperi, API'da 422/502).
- Windowsda rasm fayllari faqat `read_image()` (`np.fromfile`+`imdecode`) orqali o'qiladi va `Path.write_bytes` bilan yoziladi — Unicode (o'zbekcha) yo'llar xavfsiz, ochiq handle sizmaydi.
- SQLite → PostgreSQL/Neon migratsiyasi faqat `DATABASE_URL` almashtirish bilan amalga oshiriladi (`asyncpg` + pool sozlamalari); kodda dialektga xos so'rovlar yo'q, SQLite-specific migratsiya faqat `init_db()` ichida dialect tekshiruvi bilan ajratilgan.
