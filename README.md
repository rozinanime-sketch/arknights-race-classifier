# Arknights Race Classifier — ML-продукт (PyTorch + FastAPI + PyQt6)

Сервис классификации биологических рас персонажей игры *Arknights* по изображению (портрет, полный арт или скин) по **17 расам** с выделением **216 морфологических триггеров** (`MarkerMax3`), трёхракурсным анализом (`Full + UpperHead + LowerTail`) и **`6 144D`** визуально-пространственным вектором `ConvNeXt` (`halo`, `horns`, `goat_horns`, `cow_horns`, `antlers`, `rabbit_ears`, `horse_ears`, `bear_ears`, `cat_ears`, `wolf_ears`, `crocodilian_tail`, `slit_pupils`, `coral` и др.):
- `canine` — псовые (`Lupo`, `Perro`, `Vulpo`)
- `caprinae` — козлиные / овечьи (`Caprinae` — `goat_horns`, `sheep_horns`, `curled_horns`)
- `cautus` — кроличьи (`Cautus`, включая `Cautus/Chimera` Амии — `rabbit_ears` 🥕)
- `elafia` — оленьи (`Elafia` — ветвистые рога `antlers`)
- `feline` — кошачьи (`Feline`)
- `forte` — бычьи / буйволы (`Forte` — `cow_horns`, `cow_ears`)
- `kuranta` — лошадиные (`Kuranta` — `horse_ears`, `horse_tail`)
- `liberi` — птичьи (`Liberi` — `feathers`, `bird_ears`, `head_wings`)
- `sankta` — санкта / ангелы (`Sankta` — светящийся `halo` и `angel_wings`)
- `sarkaz` — сарказ (`Sarkaz`: `horns`, `demon_wings`, `demon_tail`, `pointy_ears`; подвиды Royal Court: *Vampire, Banshee, Gargoyle, Cyclops, Djall, Diablo, Wendigo, Lich*)
- `ursus` — медвежьи (`Ursus` — `bear_ears`, `panda_ears`)
- `vouivre` — драконьи / виверны (`Vouivre` — `dragon_horns`, `dragon_tail`, `dragon_wings`)
- `savra` — ящероподобные (`Savra` — `scales`, `lizard_tail`)
- `phidia` — змеиные (`Phidia` — `snake_tail`, змеиные черты)
- `aegir` — морские (`Ægir` — `fins`, `gills`, `shark_tail`, `tentacles`, `whale`, `jellyfish`)
- `durin` — дурины (`Durin` — `petite`, миниатюрное телосложение)
- `zalak` — грызуны (`Zalak` — `mouse_ears`, `mouse_tail`, `squirrel_ears`, `squirrel_tail`)

Проект состоит из трёх частей:
1. **Обучение модели** ([`notebooks/arknights_race_classifier.ipynb`](notebooks/arknights_race_classifier.ipynb)) — трёхракурсная гибридная PyTorch-нейросеть `TriViewHybridMarkerMLP` поверх WD14 `ConvNeXt` (`Full + UpperHead + LowerTail`, **216 триггеров** с `MarkerMax3` + **`6 144D`** визуально-пространственный эмбеддинг `ConvNeXt`, бленд `0.4*full + 0.4*head + 0.2*tail`), сравнение моделей, кластеризация `KMeans`/`t-SNE` и экспорт в ONNX.
2. **HTTP API** ([`app/`](app/)) — FastAPI-сервис с разовой загрузкой модели при старте, единой предобработкой, JWT-авторизацией (SQLite + Argon2 + refresh-токены + отзыв `jti`), rate-лимитом, единым форматом ошибок и метриками Prometheus.
3. **Desktop-приложение** ([`ui/app.py`](ui/app.py)) — нативный клиент на **PyQt6**, общающийся с моделью строго по HTTP API.

---

## Данные и предметная область

- **Источники данных:** официальные игровые аватары из [`ArknightsGameData`](https://github.com/Kengxxiao/ArknightsGameData) и официальные арты/скины с [`arknights.wiki.gg`](https://arknights.wiki.gg) (манифест [`data/arknights_manifest.csv`](data/arknights_manifest.csv)).
- **Сколько рас в Arknights и почему 17 в модели?** В игровой таблице [`ArknightsGameData`](https://github.com/Kengxxiao/ArknightsGameData) (`handbook_info_table.json`) среди 415 записей операторов указаны **35 чистых биологических рас** (43 уникальных строки `[Race]` с учётом гибрида `Cautus/Chimera` и `Undisclosed`/`Unknown`/коллабов; около 40+ названий с учётом лора). Редкие расы с 1–4 оперативниками не проходят 5-fold групповую валидацию. Итоговый набор — **17 рас** (`>= 5` канонических персонажей в каждой). На тех же фолдах ядро из **11 морфологически чётких рас** даёт **`79.86%` Accuracy / `80.13%` Macro-F1**, а на полных **17 расах** — **`70.98%` Accuracy / `65.09%` Macro-F1** (`72.34% / 66.87%` в режиме `Head60`; `art`: **`78.6%`**).
- **Проверка канона:** соответствие рас и объединение альтернативных форм операторов (альтеров) проверено по игровым досье (`spCharGroups`) и базе знаний `arknights-lore` (`Mostima` с `[Race] Undisclosed` / *Fallen Sankta* оставлена вне чистой обучающей выборки как гибридный пограничный кейс).
- **Объём датасета:** **1 394 изображения**, **333 оператора**, **307 уникальных канонических персонажей** (`split="train"`: **1 251 изображение / 277 персонажей** для обучения и 5-fold CV; `split="test"`: **143 изображения / 30 совершенно новых персонажей** по 1–2 из каждой из 17 рас в [`examples/holdout/`](examples/holdout/) для честной отложенной проверки). Примечание: [`examples/holdout/`](examples/holdout/) содержит исключительно не участвовавшие в обучении кадры (`split="test"`), а 17 быстрых примеров [`examples/arknights_*.png`](examples/) — это эталонные портреты (`art`) всех 17 рас для UI-демонстрации (`arknights_sankta.png` также входит в holdout).

| Класс | Подрасы (`gamedata`) | Операторов | Уник. персонажей | Train / Holdout | Всего |
|---|---|---:|---:|---:|---:|
| `aegir` | `Ægir` (75) | 17 | 16 | 66 / 9 | **75** |
| `canine` | `Lupo` (77), `Perro` (70), `Vulpo` (76) | 53 | 49 | 209 / 14 | **223** |
| `caprinae` | `Caprinae` (56) | 14 | 13 | 41 / 15 | **56** |
| `cautus` | `Cautus` (55), `Cautus/Chimera` (6 — Амия) | 13 | 12 | 51 / 10 | **61** |
| `durin` | `Durin` (19) | 5 | 5 | 15 / 4 | **19** |
| `elafia` | `Elafia` (39) | 9 | 9 | 35 / 4 | **39** |
| `feline` | `Feline` (223) | 51 | 44 | 216 / 7 | **223** |
| `forte` | `Forte` (46) | 11 | 11 | 38 / 8 | **46** |
| `kuranta` | `Kuranta` (71) | 18 | 15 | 64 / 7 | **71** |
| `liberi` | `Liberi` (177) | 44 | 41 | 168 / 9 | **177** |
| `phidia` | `Phidia` (45) | 12 | 12 | 39 / 6 | **45** |
| `sankta` | `Sankta` (57) | 13 | 11 | 50 / 7 | **57** |
| `sarkaz` | `Sarkaz` (128) | 30 | 27 | 114 / 14 | **128** |
| `savra` | `Savra` (23) | 7 | 7 | 18 / 5 | **23** |
| `ursus` | `Ursus` (56) | 14 | 13 | 47 / 9 | **56** |
| `vouivre` | `Vouivre` (37) | 8 | 8 | 31 / 6 | **37** |
| `zalak` | `Zalak` (58) | 14 | 14 | 49 / 9 | **58** |
| **Всего** | | **333** | **307** | **1 251 / 143** | **1 394** |

Распределение по типам изображений: `icon` — 329, `art` — 332, `elite2` — 308, `skin` — 425.

---

## Модель, маркировки и кластеризация

Обучение, кластеризация (`PCA`, `t-SNE`, `KMeans`), матрицы ошибок `17×17` и экспорт оформлены в [`notebooks/arknights_race_classifier.ipynb`](notebooks/arknights_race_classifier.ipynb) (предвычисленные признаки тегов, кропов и визуально-пространственные векторы `ConvNeXt` сохранены в [`data/wd14_features.npz`](data/wd14_features.npz)).

- **Предобработка и трёхракурсные кропы (`Full + Head + Tail`):** [`app/preprocessing.py`](app/preprocessing.py) (`preprocess_image`, `make_upper_head_crop`, `make_lower_tail_crop`) — EXIF-ориентация, альфа-композитинг на белый фон, letterbox `448×448` `BGR float32 [0, 255]`. Для изображений крупнее иконок (`min(w, h) > 256`) вырезаются `upper_head_crop` (уши, рога, нимб) и `lower_tail_crop` (обрезанные от белых полей нижние 70% силуэта — боковые хвосты `Savra`, `Phidia`, `Forte`, `Zalak`, `Kuranta`, плавники `Ægir`).
- **Архитектура:**
  - Feature extractor (`~370 МБ`, **Git LFS**): `model/wd14_model.onnx` ([`SmilingWolf/wd-v1-4-convnext-tagger-v2`](https://huggingface.co/SmilingWolf/wd-v1-4-convnext-tagger-v2)). Без изменения файла на диске и без лишних зависимостей в Docker сервис в памяти открывает промежуточные узлы графа (`add_35/add:0` `14×14×1024` и `predictions_norm/add:0` `1024D`) и вычисляет вероятности тегов + **`6 144D`** визуально-пространственный вектор (`[emb_full, top_pool, bot_pool, max_pool, side_bot_full, emb_tail]`).
  - Классификатор (`4 094.2 KiB` / `~4.0 МиБ`): трёхветвевая модель `TriViewHybridMarkerMLP`: ветвь **216 триггеров** (`MarkerMax3 = max(full, head, tail)`, `Linear(216, 104)`), контекстная ветвь **2 178** тегов (`Linear(2178, 192)`) и визуально-пространственная ветвь (`Linear(6144, 96)` с весом `0.5`) -> **17 рас**; логиты объединяются как **`0.40 * full + 0.40 * upper_head_crop + 0.20 * lower_tail_crop`**.
  - Артефакты: [`model/race_head.pt`](model/race_head.pt) (PyTorch), [`model/race_head.onnx`](model/race_head.onnx) (ONNX, 3 входа `features + markers + vis_features`, макс. расхождение с PyTorch `5.36e-07`), [`model/race_head_meta.json`](model/race_head_meta.json), [`model/classes.json`](model/classes.json).

**Честная оценка (5-fold CV на `train` = 1 251 фото / 277 персонажей + независимый Holdout = 143 фото / 30 новых персонажей):**

| Модель / проверка (17 рас, случайный уровень = 5.9%) | Accuracy | Macro-F1 | Детали |
|---|---:|---:|---|
| `LogisticRegression` (5-fold CV на train) | 61.87% | 53.77% | линейный baseline по WD14 тегам |
| `RaceMLP` (5-fold CV на train) | 64.51% | 55.16% | однопоточная MLP без ветви маркировок |
| `MarkerGuided (79 + Head60)` | 69.46% | 62.21% | чисто теговый бейзлайн |
| `Hybrid (180 + 4096D + Head60)` | 70.18% | 64.07% | 180 триггеров + базовый 14×14 пул |
| `TriView (216 + 4096D + Max3 + Head60)` | 72.34% | 66.87% | максимум 5-fold CV по 17 расам |
| `TriViewHybrid (full only)` | 70.34% | 64.44% | без кропов головы/хвоста |
| **PyTorch `TriViewHybridMarkerMLP` (`40/40/20`, 5-fold CV)** | **70.98%** | **65.09%** | 95% CI `[67.1%, 74.8%]`; `art` **78.6%**, `elite2` **70.6%**, `skin` **67.6%**; при увер. `>=80%`: **91.8%** |
| *Референс: ядро 11 чётких рас (тот же `TriView`)* | *79.86%* | *80.13%* | *впервые выше 80% Macro-F1 без утечек* |
| **Независимый Holdout (PNG, 143 фото, 30 новых перс.)** | **67.83%** | **64.60%** | при увер. `>=80%` (`62/143` фото): **91.94%**; ср. увер. верных **77.2%** vs ошибок **51.8%** |
| *Holdout через API/CLI (`examples/holdout/*.jpg`)* | *66.43%* | *63.45%* | при увер. `>=80%` (`60/143` фото): **91.67%**; `cautus` 10/10, `vouivre` 6/6 recall |

Экспортированный [`model/race_head.onnx`](model/race_head.onnx) (`2 178` тега + `216` триггеров `MarkerMax3` + `6 144D` визуально-пространственный вектор -> `17` классов, паритет `5.36e-07`) обучен **строго на `train` (1 251 фото)** и не видел ни одного персонажа из `examples/holdout/`. На 143 отложенных кадрах: `sankta` **7/7 (100%)**, `elafia` **4/4 (100%)**, `caprinae` **F1 = 0.966**, `cautus` **F1 = 0.947**, `vouivre` **F1 = 0.909**, `sarkaz` **14/14 recall (`F1 = 0.824`)**, `ursus` **F1 = 0.800**, `liberi` **F1 = 0.700**.

**Эксперимент с кластеризацией без учителя (`KMeans`, 17 кластеров):**
- В общем пространстве тегов (`Full WD14 PCA32`): `ARI = 0.0195`, `NMI = 0.1154`, `Silhouette = 0.0849`.
- В общем эмбеддинге `ConvNeXt 1024D PCA32`: `ARI = 0.0125`, `NMI = 0.0891`, `Silhouette = 0.0799`.
- В пространстве **216 биологических триггеров (`MarkerMax3`)**: `ARI = 0.2889`, `NMI = 0.5332`, `Silhouette = 0.1501`.

Полный отчёт сохранён в [`data/model_metrics.json`](data/model_metrics.json) и отдаётся через `GET /model/metrics`. Независимый пакетный прогон всех 143 отложенных изображений доступен в PyQt6 (вкладка «Проверка на Holdout (143 фото)») и в CLI:
```bash
.venv/bin/python scripts/evaluate_model.py --data examples/holdout --show-samples
```

---

## Структура проекта

```text
model-api/
├── app/
│   ├── main.py              # FastAPI factory, lifespan (разовая загрузка и warmup)
│   ├── routes.py            # /health, /ready, /info, /classes, /version, /predict, /model/metrics, /metrics
│   ├── auth.py              # /auth/token, /auth/refresh, /auth/logout, /auth/me
│   ├── auth_store.py        # SQLite + Argon2 + отзыв токенов по jti
│   ├── model_service.py     # загрузка wd14_model.onnx + race_head.onnx и потокобезопасный инференс
│   ├── preprocessing.py     # единая функция preprocess_image
│   ├── rate_limit.py        # sliding-window rate limiter (memory / опционально Redis)
│   ├── metrics.py           # Prometheus-метрики
│   ├── errors.py            # единый JSON-формат ошибок без трассировок
│   ├── config.py            # конфигурация из env / .env
│   ├── schemas.py           # Pydantic-схемы ответов
│   └── http_utils.py        # чтение тела/файлов с проверкой лимитов
├── ui/
│   ├── app.py               # PyQt6 desktop-приложение (drag-and-drop, загрузка, ошибки, метрики)
│   └── client.py            # HTTP-клиент к FastAPI (без прямого импорта модели)
├── notebooks/
│   └── arknights_race_classifier.ipynb  # обучение PyTorch-модели, графики, экспорт ONNX
├── model/                   # чекпоинты (Git LFS; в Docker монтируются как volume)
├── data/                    # манифест, предвычисленные признаки (Git LFS), офлайн-метрики, auth.db
├── examples/                # эталонные примеры 17 рас (arknights_*.png) и 143 holdout-фото
├── scripts/                 # smoke_test.py, evaluate_model.py, validate_dataset.py, manage_users.py
├── tests/                   # unit, contract, integration и PyQt6 desktop тесты
├── Dockerfile               # образ API (без весов внутри)
├── docker-compose.yml       # запуск api с монтированием ./model:/app/model:ro
├── .gitattributes           # правила Git LFS для *.onnx, *.pt, *.npz
├── run.py                   # CLI для запуска API, Desktop UI и тестов
└── .env.example             # пример конфигурации
```

---

## Быстрый старт

### Вариант 1: Локальный запуск одной командой (API + Desktop PyQt6)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env

# Поднимает HTTP API в фоне, открывает окно PyQt6 и корректно гасит сервер при закрытии окна:
python run.py
```

При необходимости компоненты можно запустить раздельно (`python run.py --api` и `python run.py --ui`).

### Вариант 2: API в Docker Compose + Desktop-приложение на хосте

Чекпоинты `./model` не копируются в Docker-образ — они монтируются только для чтения через `volumes` в [`docker-compose.yml`](docker-compose.yml):

```bash
cp .env.example .env
docker compose up -d --build
python run.py --ui
```

Учётные данные по умолчанию из `.env.example`: `student` / `change-me`. Swagger API: `http://127.0.0.1:8000/docs`.

---

## Git LFS (большие файлы моделей)

В [`model/wd14_model.onnx`](model/wd14_model.onnx) (~370 МБ) хранится предобученный бэкбон WD14 ConvNeXt, а в [`.gitattributes`](.gitattributes) настроено отслеживание `*.onnx`, `*.pt` и `*.npz` через Git LFS:

```bash
# На Arch Linux / Manjaro:
sudo pacman -S git-lfs
git lfs install
git add .
git commit -m "Arknights Race Classifier: PyTorch + FastAPI + PyQt6"
```

---

## Конфигурация (env)

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `HOST` / `PORT` | `0.0.0.0` / `8000` | адрес и порт API |
| `MODEL_PATH` | `model/race_head.onnx` | путь к экспортированной PyTorch-голове |
| `BACKBONE_MODEL_PATH` | `model/wd14_model.onnx` | путь к ONNX-бэкбону WD14 |
| `HEAD_META_PATH` | `model/race_head_meta.json` | маппинг выбранных тегов и классов |
| `CLASSES_PATH` | `model/classes.json` | список классов и параметры входа |
| `JWT_SECRET` | dev-значение | секрет подписи JWT (`HS256/384/512`) |
| `AUTH_USERNAME` / `AUTH_PASSWORD` | `student` / `student` | bootstrap-пользователь при пустой БД |
| `MAX_FILE_SIZE_MB` | `5` | максимальный размер загружаемого файла |
| `MAX_IMAGE_PIXELS` | `40000000` | защита от decompression bomb |
| `RATE_LIMIT_PER_MINUTE` | `240` | лимит `/predict` на пользователя |
| `AUTH_RATE_LIMIT_PER_MINUTE` | `10` | лимит `/auth/token` и `/auth/refresh` на IP |
| `API_BASE_URL` | `http://127.0.0.1:8000` | адрес API для desktop-приложения |

---

## Эндпоинты API и примеры `curl`

| Метод | Путь | Авторизация | Назначение |
|---|---|---|---|
| `GET` | `/health` | нет | liveness + `model_loaded` |
| `GET` | `/ready` | нет | readiness (`image_model`, `auth_store`) |
| `GET` | `/info` | нет | классы, `num_classes`, `input_size`, `preprocessing` |
| `GET` | `/version` | нет | версии API и модели |
| `POST` | `/auth/token` | нет | получение `access_token` и `refresh_token` |
| `POST` | `/auth/refresh` | refresh token | ротация refresh-токена |
| `POST` | `/auth/logout` | Bearer | отзыв access (`jti`) и refresh |
| `GET` | `/auth/me` | Bearer | профиль текущего пользователя |
| `GET` | `/classes` | Bearer | список классов |
| `POST` | `/predict` | Bearer | предсказание расы (`predicted_label`, `confidence`, `top_k`, `detected_tags`) |
| `GET` | `/model/metrics` | Bearer | офлайн-отчёт 5-fold CV |
| `GET` | `/metrics` | нет / `METRICS_TOKEN` | Prometheus-метрики |
| `GET` | `/docs` | нет | Swagger UI (OpenAPI) |

Коды ошибок возвращаются в едином JSON-формате (`{"error": {"code", "message", "status", "request_id", "details"}}`) без трассировок: `400` (битый/пустой вход), `401` (нет или неверный токен), `413` (превышен размер), `422` (неверный `top_k` или валидация), `429` (rate limit), `503` (модель не загружена), `500` (внутренняя ошибка).

```bash
# 1. Метаданные модели (GET /info)
curl -s http://127.0.0.1:8000/info | python -m json.tool

# 2. Получение JWT-токена
TOKEN=$(curl -s -X POST http://127.0.0.1:8000/auth/token \
  -H 'Content-Type: application/x-www-form-urlencoded' \
  -d 'username=student&password=change-me' \
  | python -c 'import sys, json; print(json.load(sys.stdin)["access_token"])')

# 3. Предсказание по изображению
curl -s -X POST "http://127.0.0.1:8000/predict?top_k=4" \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@examples/arknights_sankta.png" | python -m json.tool
```

---

## Тесты и проверки качества

```bash
# Линтер
ruff check app ui tests scripts run.py

# Контрактные, unit и PyQt6 (offscreen) тесты
QT_QPA_PLATFORM=offscreen pytest -q

# Полный интеграционный тест с реальными ONNX-моделями
QT_QPA_PLATFORM=offscreen RUN_MODEL_INTEGRATION=1 pytest -q

# Smoke-тест запущенного сервера
python scripts/smoke_test.py --username student --password change-me
```
