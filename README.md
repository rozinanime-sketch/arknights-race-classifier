# Arknights Race Classifier — ML-продукт (PyTorch + FastAPI + PyQt6)

Сервис классификации биологических рас персонажей игры *Arknights* по изображению (портрет, полный арт или скин) по **11 визуально различимым расам** с выделением **57 морфологических маркировок** (`halo`, `horns`, `goat_horns`, `cow_horns`, `antlers`, `rabbit_ears`, `horse_ears`, `bear_ears`, `cat_ears`, `wolf_ears`, `feathers` и др.):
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

Проект состоит из трёх частей:
1. **Обучение модели** ([`notebooks/arknights_race_classifier.ipynb`](notebooks/arknights_race_classifier.ipynb)) — двухветвевая PyTorch-нейросеть `MarkerGuidedRaceMLP` поверх замороженного аниме-бэкбона WD14 ConvNeXt, сравнение с `LogisticRegression`, однопоточной `RaceMLP` и `MarkerWideMLP`, кластеризация `KMeans`/`t-SNE` по маркировкам и экспорт в ONNX.
2. **HTTP API** ([`app/`](app/)) — FastAPI-сервис с разовой загрузкой модели при старте, единой предобработкой, JWT-авторизацией (SQLite + Argon2 + refresh-токены + отзыв `jti`), rate-лимитом, единым форматом ошибок и метриками Prometheus.
3. **Desktop-приложение** ([`ui/app.py`](ui/app.py)) — нативный клиент на **PyQt6**, общающийся с моделью строго по HTTP API.

---

## Данные и предметная область

- **Источники данных:** официальные игровые аватары из [`ArknightsGameData`](https://github.com/Kengxxiao/ArknightsGameData) и официальные арты/скины с [`arknights.wiki.gg`](https://arknights.wiki.gg) (манифест [`data/arknights_manifest.csv`](data/arknights_manifest.csv)).
- **Сколько рас в Arknights и почему 11 в модели?** В игровой таблице [`ArknightsGameData`](https://github.com/Kengxxiao/ArknightsGameData) (`handbook_info_table.json`) среди 415 записей операторов указаны **35 чистых биологических рас** (43 уникальных строки `[Race]` с учётом гибрида `Cautus/Chimera` и `Undisclosed`/`Unknown`/коллабов; около 40+ названий с учётом лора). Редкие расы с 1–5 оперативниками не проходят 5-fold групповую валидацию. В эксперименте на **15 расах** (`1 053` изображения) 4 класса без устойчивых морфологических тегов (`phidia` F1 `0.364`, `zalak` `0.453`, `aegir` `0.579`, `vouivre` `0.613`) тянули качество вниз (`70.2%`). Поэтому отобраны **11 визуально чётких рас** (`>= 9` канонических персонажей в каждой), где у каждого класса уверенный `F1 = 0.70–0.91`.
- **Проверка канона:** соответствие рас и объединение альтернативных форм операторов (альтеров) проверено по игровым досье (`spCharGroups`) и базе знаний `arknights-lore` (`Mostima` с `[Race] Undisclosed` / *Fallen Sankta* оставлена вне чистой обучающей выборки как гибридный пограничный кейс).
- **Объём датасета:** **885 изображений**, **269 операторов**, **245 уникальных канонических персонажей** (группировка по `character` исключает утечку между train и val/test).

| Класс | Подрасы (`gamedata`) | Операторов | Уник. персонажей | Изображений |
|---|---|---:|---:|---:|
| `canine` | `Lupo` (59), `Perro` (55), `Vulpo` (59) | 53 | 49 | **173** |
| `caprinae` | `Caprinae` (43) | 14 | 13 | **43** |
| `cautus` | `Cautus` (46), `Cautus/Chimera` (5 — Амия) | 13 | 12 | **51** |
| `elafia` | `Elafia` (30) | 9 | 9 | **30** |
| `feline` | `Feline` (173) | 51 | 44 | **173** |
| `forte` | `Forte` (35) | 11 | 11 | **35** |
| `kuranta` | `Kuranta` (55) | 18 | 15 | **55** |
| `liberi` | `Liberi` (136) | 43 | 41 | **136** |
| `sankta` | `Sankta` (45) | 13 | 11 | **45** |
| `sarkaz` | `Sarkaz` (102) | 30 | 27 | **102** |
| `ursus` | `Ursus` (42) | 14 | 13 | **42** |
| **Всего** | | **269** | **245** | **885** |

Распределение по типам изображений: `icon` — 268, `art` — 269, `skin` — 348.

---

## Модель, маркировки и кластеризация

Обучение, кластеризация (`PCA`, `t-SNE`, `KMeans`), матрица ошибок `11×11` и экспорт оформлены в [`notebooks/arknights_race_classifier.ipynb`](notebooks/arknights_race_classifier.ipynb) (предвычисленные признаки сохранены в [`data/wd14_features.npz`](data/wd14_features.npz)).

- **Предобработка:** [`app/preprocessing.py`](app/preprocessing.py) (`preprocess_image`) — EXIF-ориентация, композитинг альфа-канала на белый фон, квадратный letterbox-паддинг, bicubic resize `448×448`, `RGB -> BGR`, `float32 [0, 255]`.
- **Архитектура:**
  - Feature extractor (`~370 МБ`, **Git LFS**): `model/wd14_model.onnx` ([`SmilingWolf/wd-v1-4-convnext-tagger-v2`](https://huggingface.co/SmilingWolf/wd-v1-4-convnext-tagger-v2)) — извлекает вероятности аниме-тегов; отбираются 1 613 активных тегов с гарантированным сохранением **57 биологических маркировок**.
  - Классификатор (`1061.0 KiB`): двухветвевая PyTorch-модель `MarkerGuidedRaceMLP` (`sqrt` внутри `forward()`: ветвь **57 морфологических маркировок** `Linear(57, 64) -> LayerNorm -> GELU` + контекстная ветвь `Linear(1613, 160) -> LayerNorm -> GELU` -> классификатор на 11 рас), обучена с умеренным балансом весов классов (`power=0.35`), label smoothing `0.03`, `AdamW` и `CosineAnnealingLR`.
  - Артефакты: [`model/race_head.pt`](model/race_head.pt) (PyTorch), [`model/race_head.onnx`](model/race_head.onnx) (ONNX, макс. расхождение с PyTorch `2.38e-07`), [`model/race_head_meta.json`](model/race_head_meta.json), [`model/classes.json`](model/classes.json).

**Честная оценка (5-fold `StratifiedGroupKFold` по 245 каноническим персонажам):**

| Модель (11 рас, случайный уровень = 9.1%) | Accuracy | Macro-F1 | 95% CI Accuracy |
|---|---:|---:|---|
| Расширенный тест (15 рас с `phidia`/`zalak`/`aegir`/`vouivre`) | 70.2% | 68.3% | — |
| `LogisticRegression` (WD14 + 57 маркировок) | 74.6% | 73.5% | — |
| `RaceMLP` (без отдельной ветви маркировок) | 74.6% | 74.9% | — |
| `MarkerWideMLP` (Wide + Dual-Branch) | 75.0% | 76.2% | — |
| **PyTorch `MarkerGuidedRaceMLP` (11 рас)** | **75.3%** | **76.3%** | **71.3% – 79.2%** |

По типам кадров: `icon` — 77.6% (`79.9%` F1), **`art` — 80.7% (`81.0%` F1)**, `skin` — 69.3%. По классам лидируют `sankta` (**F1 = 91.1%**, тег `halo` даёт 88.9% recall и лишь 2 ложных срабатывания на 840 не-Санкта кадров), `sarkaz` (**F1 = 82.0%**), `ursus` (**F1 = 80.5%**), `cautus` (**F1 = 77.6%**), `liberi` (**F1 = 77.1%**), `forte` (**F1 = 75.4%**), `caprinae` (**F1 = 72.7%**), `elafia` (**F1 = 71.0%**). Главная оставшаяся сложность — граница `feline <-> canine` (`38 + 31` путаница на скинах/обрезанных ушах). При пороге уверенности `>= 0.80` точность на покрытой выборке (60.2%) достигает **91.6%**.

**Эксперимент с кластеризацией без учителя (`KMeans`, 11 кластеров):**
- В общем пространстве всех тегов (`Full WD14 PCA32`): `ARI = 0.0012`, `NMI = 0.0360`, `Silhouette = 0.0919`.
- В пространстве **57 морфологических маркировок**: `ARI = 0.3201`, `NMI = 0.5061`, `Silhouette = 0.2708`.

Полный отчёт сохранён в [`data/model_metrics.json`](data/model_metrics.json) и отдаётся через `GET /model/metrics`, а `/predict` возвращает как `top_k` вероятности рас, так и отдельные морфологические маркеры `markers`.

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
├── examples/                # примеры для проверки всех 11 рас (arknights_*.png)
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
| `RATE_LIMIT_PER_MINUTE` | `60` | лимит `/predict` на пользователя |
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
