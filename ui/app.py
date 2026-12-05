"""PyQt6 desktop application for Arknights Race Classifier.

Communicates strictly with the FastAPI service over HTTP (ui/client.py).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QDragEnterEvent, QDropEvent, QFont, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

UI_DIR = Path(__file__).resolve().parent
ROOT_DIR = UI_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ui.client import APIClientError, ArknightsAPIClient  # noqa: E402

EXAMPLES_DIR = ROOT_DIR / "examples"

RACE_META: dict[str, dict[str, str]] = {
    "canine": {
        "title": "Canine (Псовые)",
        "subraces": "Lupo, Perro, Vulpo",
        "traits": "волчьи / лисьи / собачьи уши, пушистый хвост",
    },
    "caprinae": {
        "title": "Caprinae (Козлиные / Овечьи)",
        "subraces": "Caprinae",
        "traits": "витые и загнутые рога (goat_horns / sheep_horns), овечьи уши",
    },
    "cautus": {
        "title": "Cautus (Кроличьи)",
        "subraces": "Cautus (+ Chimera у Амии)",
        "traits": "длинные стоячие или висячие заячьи уши (маркер rabbit_ears)",
    },
    "elafia": {
        "title": "Elafia (Оленьи)",
        "subraces": "Elafia",
        "traits": "ветвистые оленьи рога (antlers), изящные уши",
    },
    "feline": {
        "title": "Feline (Кошачьи)",
        "subraces": "Feline",
        "traits": "кошачьи уши, тонкий длинный хвост, кошачий зрачок",
    },
    "forte": {
        "title": "Forte (Бычьи / Буйволы)",
        "subraces": "Forte",
        "traits": "крупные бычьи рога (cow_horns), коровьи уши и хвост",
    },
    "kuranta": {
        "title": "Kuranta (Лошадиные)",
        "subraces": "Kuranta",
        "traits": "высокие лошадиные уши (horse_ears), длинный лошадиный хвост",
    },
    "liberi": {
        "title": "Liberi (Птичьи)",
        "subraces": "Liberi",
        "traits": "перья у висков и в волосах, крылья, отсутствие хвоста",
    },
    "sankta": {
        "title": "Sankta (Ангелы / Санкта)",
        "subraces": "Sankta (Латерано)",
        "traits": "светящийся нимб над головой (halo) и ангельские крылья",
    },
    "sarkaz": {
        "title": "Sarkaz (Сарказ)",
        "subraces": "Vampire, Banshee, Gargoyle, Cyclops, Djall, Diablo, Wendigo, Lich",
        "traits": "рога, заострённые уши, демонические крылья и/или хвост",
    },
    "ursus": {
        "title": "Ursus (Медвежьи)",
        "subraces": "Ursus",
        "traits": "круглые медвежьи уши (bear_ears / panda_ears)",
    },
    "vouivre": {
        "title": "Vouivre (Драконьи / Виверны)",
        "subraces": "Vouivre",
        "traits": "драконьи рога (dragon_horns), чешуйчатый хвост, иногда крылья",
    },
    "savra": {
        "title": "Savra (Ящероподобные)",
        "subraces": "Savra",
        "traits": "чешуя (scales), ящеричный хвост (lizard_tail), невысокий рост",
    },
    "phidia": {
        "title": "Phidia (Змеиные)",
        "subraces": "Phidia",
        "traits": "змеиный хвост (snake_tail), длинное гибкое тело, редкие глаза",
    },
    "aegir": {
        "title": "Ægir (Морские)",
        "subraces": "Ægir",
        "traits": "плавники (fins), жабры (gills), акульи или китовые черты",
    },
    "durin": {
        "title": "Durin (Дурины)",
        "subraces": "Durin",
        "traits": "миниатюрное телосложение (petite), острые уши, детские пропорции",
    },
    "zalak": {
        "title": "Zalak (Грызуны)",
        "subraces": "Zalak",
        "traits": "круглые мышиные уши (mouse_ears), тонкий хвост (mouse_tail)",
    },
}

MARKER_LABELS_RU: dict[str, str] = {
    "halo": "⭕ Нимб",
    "mechanical_halo": "⭕ Мех. нимб",
    "star_halo": "⭕ Звёздный нимб",
    "angel_wings": "🪽 Крылья ангела",
    "wings": "🪽 Крылья",
    "feathered_wings": "🪽 Перьевые крылья",
    "white_wings": "🪽 Белые крылья",
    "black_wings": "🦇 Чёрные крылья",
    "mini_wings": "🪽 Мини-крылья",
    "head_wings": "🪶 Крылышки у головы",
    "feathers": "🪶 Перья",
    "bird_ears": "🪶 Перьевые уши",
    "bird_wings": "🪶 Птичьи крылья",
    "horns": "😈 Рога",
    "demon_horns": "😈 Демон. рога",
    "single_horn": "😈 Одиночный рог",
    "red_horns": "😈 Красные рога",
    "black_horns": "😈 Чёрные рога",
    "white_horns": "😈 Белые рога",
    "broken_horn": "😈 Сломанный рог",
    "curled_horns": "🐐 Витые рога",
    "horn_ornament": "🎀 Украшение на рогах",
    "goat_horns": "🐐 Козьи рога",
    "sheep_horns": "🐑 Бараньи рога",
    "cow_horns": "🐂 Бычьи рога",
    "cow_ears": "🐮 Коровьи уши",
    "cow_tail": "🐮 Коровий хвост",
    "antlers": "🦌 Оленьи рога",
    "demon_wings": "🦇 Демон. крылья",
    "bat_wings": "🦇 Крылья летучей мыши",
    "demon_tail": "😈 Демон. хвост",
    "pointy_ears": "🧝 Острые уши",
    "long_pointy_ears": "🧝 Длинные острые уши",
    "fang": "🩸 Клык",
    "fangs": "🩸 Клыки",
    "rabbit_ears": "🥕 Заячьи уши",
    "floppy_ears": "🐰 Висячие уши",
    "horse_ears": "🐴 Лошадиные уши",
    "horse_tail": "🐴 Лошадиный хвост",
    "horse_girl": "🐴 Признаки Куранта",
    "bear_ears": "🐻 Медвежьи уши",
    "panda_ears": "🐼 Уши панды",
    "cat_ears": "🐱 Кошачьи уши",
    "cat_tail": "🐱 Кошачий хвост",
    "tiger_ears": "🐯 Тигриные уши",
    "lion_ears": "🦁 Львиные уши",
    "fox_ears": "🦊 Лисьи уши",
    "fox_tail": "🦊 Лисий хвост",
    "wolf_ears": "🐺 Волчьи уши",
    "wolf_tail": "🐺 Волчий хвост",
    "dog_ears": "🐶 Собачьи уши",
    "dog_tail": "🐶 Собачий хвост",
    "multiple_tails": "🦊 Много хвостов",
    "animal_ears": "🐾 Звериные уши",
    "animal_ear_fluff": "🐾 Пушистые уши",
    "extra_ears": "🐾 Доп. уши",
    "tail": "🐾 Хвост",
    "dragon_horns": "🐉 Драконьи рога",
    "dragon_tail": "🐉 Драконьи хвост",
    "dragon_wings": "🐉 Драконьи крылья",
    "dragon_girl": "🐉 Признаки Vouivre",
    "lizard_tail": "🦎 Ящеричный хвост",
    "scales": "🦎 Чешуя",
    "snake": "🐍 Змеиные черты",
    "snake_tail": "🐍 Змеиный хвост",
    "shark_tail": "🦈 Акулий хвост",
    "tentacles": "🐙 Щупальца",
    "fins": "🐟 Плавники",
    "gills": "🐟 Жабры",
    "fish": "🐟 Рыбьи черты",
    "whale": "🐋 Китовые черты",
    "jellyfish": "🪼 Медузьи черты",
    "petite": "📏 Миниатюрность",
    "loli": "📏 Детские пропорции",
    "child": "📏 Ребёнок",
    "mouse_ears": "🐭 Мышиные уши",
    "mouse_tail": "🐭 Мышиный хвост",
    "squirrel_ears": "🐿 Беличьи уши",
    "squirrel_tail": "🐿 Беличий хвост",
    "deer_ears": "🦌 Оленьи уши",
    "reindeer_antlers": "🦌 Ветвистые рога",
    "goat_ears": "🐐 Козьи уши",
    "leopard_ears": "🐆 Уши леопарда",
    "leopard_tail": "🐆 Хвост леопарда",
    "tiger_tail": "🐯 Тигриный хвост",
    "tiger_girl": "🐯 Тигриные черты",
    "lion_tail": "🦁 Львиный хвост",
    "cat_girl": "🐱 Кошачьи черты",
    "fox_girl": "🦊 Лисьи черты",
    "wolf_girl": "🐺 Волчьи черты",
    "dog_girl": "🐶 Собачьи черты",
    "bear_girl": "🐻 Медвежьи черты",
    "rabbit_girl": "🥕 Заячьи черты",
    "mouse_girl": "🐭 Мышиные черты",
    "squirrel_girl": "🐿 Беличьи черты",
    "dragon": "🐉 Признаки дракона",
    "eastern_dragon": "🐉 Восточный дракон",
    "bird": "🪶 Птичьи детали",
    "bird_tail": "🪶 Птичий хвост",
    "crow": "🐦 Ворон",
    "owl_ears": "🦉 Совиные уши",
    "feather_hair": "🪶 Перья в волосах",
    "tentacle_hair": "🐙 Волосы-щупальца",
    "octopus": "🐙 Осьминог",
    "shark": "🦈 Акульи черты",
    "crab": "🦀 Морской панцирь",
    "starfish": "⭐ Морская звезда",
    "seashell": "🐚 Ракушка",
    "angel": "⭕ Ангельские черты",
    "demon_girl": "😈 Демонические черты",
    "elf": "🧝 Эльфийские черты",
    "claws": "🐾 Когти",
    "two_tails": "🦊 Двойной хвост",
    "large_tail": "🐾 Крупный хвост",
    "furry": "🐾 Пушистые черты",
    "crocodilian_tail": "🐊 Крокодилий хвост",
    "slit_pupils": "🐍 Вертикальный зрачок",
    "sharp_teeth": "🦷 Острые зубы",
    "upper_teeth_only": "🦷 Клычки",
    "sheep_ears": "🐑 Овечьи уши",
    "coral": "🪸 Кораллы",
    "water": "🌊 Водная стихия",
    "waves": "🌊 Волны",
    "underwater": "🌊 Под водой",
    "bubble": "🫧 Пузыри",
    "shell": "🐚 Ракушка",
    "penguin": "🐧 Пингвиньи черты",
    "pegasus": "🪽 Пегас / крылья",
    "bat_(animal)": "🦇 Летучая мышь",
    "white_fur": "🐾 Белый мех",
    "two-tone_fur": "🐾 Двухцветный мех",
    "multicolored_fur": "🐾 Пёстрый мех",
    "fur_trim": "🐾 Меховая отделка",
    "whisker_markings": "🐱 Кошачьи усы",
    "tail_ring": "💍 Кольцо на хвосте",
    "tail_ribbon": "🎀 Лента на хвосте",
    "talons": "🦅 Когти птицы",
}

APP_STYLESHEET = """
/* Original industrial sci-fi command-terminal palette. */
QMainWindow, QWidget {
    background-color: #090c10;
    color: #d7dde3;
    font-size: 13px;
}
QMainWindow {
    border: 1px solid #39434a;
}
QGroupBox {
    border: 1px solid #354047;
    border-radius: 2px;
    margin-top: 12px;
    padding: 14px 11px 11px 11px;
    font-weight: 700;
    color: #f0a94b;
    background-color: #10151a;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 8px;
    color: #f0a94b;
    background-color: #090c10;
}
QLineEdit, QSpinBox, QTextEdit {
    background-color: #0c1115;
    border: 1px solid #3b474e;
    border-radius: 2px;
    padding: 7px 8px;
    color: #e7ecef;
    selection-background-color: #bd6b27;
}
QLineEdit:focus, QSpinBox:focus, QTextEdit:focus {
    border-color: #e28a35;
}
QPushButton {
    background-color: #182026;
    border: 1px solid #4a565d;
    border-radius: 2px;
    padding: 7px 12px;
    color: #dce2e5;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #263139;
    border-color: #e28a35;
    color: #fff1dc;
}
QPushButton:pressed {
    background-color: #8b4c20;
}
QPushButton:disabled {
    background-color: #11161a;
    color: #68737a;
    border-color: #293238;
}
QPushButton#primaryBtn {
    background-color: #b85e20;
    border: 1px solid #f0a94b;
    color: #fff7ea;
    font-weight: 800;
    padding: 10px 14px;
}
QPushButton#primaryBtn:hover {
    background-color: #d7772b;
    border-color: #ffd18a;
}
QPushButton#primaryBtn:disabled {
    background-color: #633b25;
    color: #bfa18a;
}
QTabWidget::pane {
    border: 1px solid #354047;
    border-radius: 2px;
    background-color: #0d1216;
}
QTabBar::tab {
    background-color: #12191e;
    border: 1px solid #354047;
    padding: 8px 15px;
    border-top-left-radius: 2px;
    border-top-right-radius: 2px;
    margin-right: 3px;
    color: #9da8ae;
}
QTabBar::tab:hover {
    color: #f0a94b;
}
QTabBar::tab:selected {
    background-color: #252f35;
    border-bottom-color: #e28a35;
    color: #fff1dc;
    font-weight: 700;
}
QProgressBar {
    background-color: #0b1014;
    border: 1px solid #3b474e;
    border-radius: 2px;
    text-align: center;
    height: 18px;
    color: #dce2e5;
}
QProgressBar::chunk {
    background-color: #c56d25;
    border-radius: 1px;
}
QScrollBar:vertical {
    background: #0b1014;
    width: 10px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #465158;
    min-height: 24px;
    border-radius: 2px;
}
QToolTip {
    background-color: #1b2429;
    color: #fff1dc;
    border: 1px solid #e28a35;
    padding: 5px;
}
"""


def format_api_error(exc: APIClientError) -> str:
    hints = {
        "invalid_credentials": "Неверный логин или пароль.",
        "missing_token": "Требуется авторизация (войдите в панели слева).",
        "token_expired": "Срок действия токена истёк — выполните вход заново.",
        "token_revoked": "Токен был отозван — выполните вход заново.",
        "file_too_large": "Файл превышает допустимый размер на сервере.",
        "invalid_image": "Файл повреждён или не является корректным изображением.",
        "invalid_top_k": "Некорректное значение top_k.",
        "rate_limited": "Превышен лимит запросов, подождите немного.",
        "model_not_loaded": "Модель на сервере не загружена (503).",
    }
    hint = hints.get(exc.code)
    if hint and hint != exc.message:
        return f"{hint} ({exc})"
    return str(exc)


class _ApiWorker(QThread):
    """Run an HTTP API call off the Qt GUI thread."""

    succeeded = pyqtSignal(object)
    failed = pyqtSignal(object)

    def __init__(self, fn: Callable[[], Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:
        try:
            result = self._fn()
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(exc)
        else:
            self.succeeded.emit(result)


class _BatchEvalWorker(QThread):
    """Sequentially verify a labeled folder through HTTP POST /predict."""

    progressed = pyqtSignal(int, int, str)
    completed = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(
        self,
        client: ArknightsAPIClient,
        token: str,
        items: list[tuple[str, Path]],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._client = client
        self._token = token
        self._items = items
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        right = 0
        confs_right: list[float] = []
        confs_wrong: list[float] = []
        high_80_total = 0
        high_80_ok = 0
        per_class: dict[str, list[int]] = {}
        total = len(self._items)
        try:
            for idx, (true_label, path) in enumerate(self._items, start=1):
                if self._stop_requested:
                    break
                res = self._client.predict_image(
                    self._token,
                    image_bytes=path.read_bytes(),
                    filename=path.name,
                    top_k=3,
                )
                pred = str(res["predicted_label"])
                conf = float(res["confidence"])
                ok = pred == true_label
                stats = per_class.setdefault(true_label, [0, 0])
                stats[1] += 1
                if ok:
                    right += 1
                    stats[0] += 1
                    confs_right.append(conf)
                else:
                    confs_wrong.append(conf)
                if conf >= 0.80:
                    high_80_total += 1
                    if ok:
                        high_80_ok += 1
                marker_names = ", ".join(m["tag"] for m in (res.get("markers") or [])[:3])
                tag = "OK " if ok else "ERR"
                line = (
                    f"[{tag}] {true_label:8s}/{path.name:28s} -> "
                    f"{pred:8s} ({conf * 100:5.1f}%)"
                    + (f" [{marker_names}]" if marker_names else "")
                )
                self.progressed.emit(idx, total, line)
            done_n = right + len(confs_wrong)
            self.completed.emit(
                {
                    "done": done_n,
                    "right": right,
                    "accuracy": right / done_n if done_n else 0.0,
                    "mean_conf_right": sum(confs_right) / max(len(confs_right), 1),
                    "mean_conf_wrong": sum(confs_wrong) / max(len(confs_wrong), 1),
                    "high_80_total": high_80_total,
                    "high_80_ok": high_80_ok,
                    "per_class": per_class,
                    "stopped": self._stop_requested,
                }
            )
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(format_api_error(exc) if isinstance(exc, APIClientError) else str(exc))


class _ImageDropPreview(QLabel):
    """Preview box supporting drag-and-drop of image files."""

    file_dropped = pyqtSignal(Path)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(250)
        self.setObjectName("dropZone")
        self.setStyleSheet(
            "background-color: #0b1014; border: 1px dashed #9b5b28; "
            "border-radius: 2px; color: #8d999f; padding: 12px;"
        )
        self.setText("NO VISUAL PAYLOAD\nПеретащите изображение сюда или выберите файл.")
        self.setWordWrap(True)

    def dragEnterEvent(self, event: QDragEnterEvent | None) -> None:  # noqa: N802
        if event is not None and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent | None) -> None:  # noqa: N802
        if event is None or not event.mimeData().hasUrls():
            return
        for url in event.mimeData().urls():
            local = url.toLocalFile()
            if local:
                self.file_dropped.emit(Path(local))
                break


class MainWindow(QMainWindow):
    """Desktop client window communicating with FastAPI over HTTP."""

    def __init__(self, base_url: str | None = None, *, auto_connect: bool = True) -> None:
        super().__init__()
        self.setWindowTitle("RACE//SCAN — Visual Classification Terminal")
        self.resize(1060, 740)

        default_url = (
            base_url or os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")
        ).rstrip("/")
        self._client = ArknightsAPIClient(default_url)
        self._access_token: str | None = None
        self._refresh_token: str | None = None
        self._username: str | None = None
        self._selected_bytes: bytes | None = None
        self._selected_name: str = ""
        self._selected_content_type: str = "image/png"
        self._workers: list[_ApiWorker] = []
        self._topk_bars: list[tuple[QLabel, QProgressBar]] = []

        self._build_ui(default_url)
        if auto_connect:
            self.refresh_connection()

    def closeEvent(self, event) -> None:  # noqa: N802
        if getattr(self, "_batch_worker", None) is not None and self._batch_worker.isRunning():
            self._batch_worker.request_stop()
            self._batch_worker.wait(3000)
        for worker in list(self._workers):
            if worker.isRunning():
                worker.wait(3000)
        super().closeEvent(event)

    def _build_ui(self, default_url: str) -> None:
        root = QWidget(self)
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(14, 14, 14, 14)
        outer.setSpacing(14)

        # Left control column
        left_widget = QWidget()
        left_widget.setFixedWidth(350)
        left = QVBoxLayout(left_widget)
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(10)

        # 1) API connection + /info
        conn_box = QGroupBox("01 // СВЯЗЬ С API")
        conn_layout = QVBoxLayout(conn_box)
        url_row = QHBoxLayout()
        self.url_input = QLineEdit(default_url)
        self.check_btn = QPushButton("Проверить")
        self.check_btn.clicked.connect(self.refresh_connection)
        url_row.addWidget(self.url_input, 1)
        url_row.addWidget(self.check_btn)
        conn_layout.addLayout(url_row)

        self.api_status_label = QLabel("Проверка подключения...")
        self.api_status_label.setWordWrap(True)
        conn_layout.addWidget(self.api_status_label)

        self.info_label = QLabel("GET /info: —")
        self.info_label.setWordWrap(True)
        self.info_label.setStyleSheet("color: #9bb0cf; font-size: 12px;")
        conn_layout.addWidget(self.info_label)
        left.addWidget(conn_box)

        # 2) Auth
        auth_box = QGroupBox("02 // ДОСТУП JWT")
        auth_layout = QFormLayout(auth_box)
        self.username_input = QLineEdit(os.environ.get("AUTH_USERNAME", "student"))
        self.password_input = QLineEdit(os.environ.get("AUTH_PASSWORD", "change-me"))
        self.password_input.setEchoMode(QLineEdit.EchoMode.Password)
        auth_layout.addRow("Логин:", self.username_input)
        auth_layout.addRow("Пароль:", self.password_input)

        auth_btns = QHBoxLayout()
        self.login_btn = QPushButton("Войти")
        self.login_btn.clicked.connect(self.on_login)
        self.logout_btn = QPushButton("Выйти")
        self.logout_btn.setEnabled(False)
        self.logout_btn.clicked.connect(self.on_logout)
        auth_btns.addWidget(self.login_btn)
        auth_btns.addWidget(self.logout_btn)
        auth_layout.addRow(auth_btns)

        self.auth_status_label = QLabel("Не авторизован")
        self.auth_status_label.setWordWrap(True)
        self.auth_status_label.setStyleSheet("color: #eab308; font-size: 12px;")
        auth_layout.addRow(self.auth_status_label)
        left.addWidget(auth_box)

        # 3) Input selection
        input_box = QGroupBox("03 // ВХОДНОЙ ПАКЕТ")
        input_layout = QVBoxLayout(input_box)

        file_row = QHBoxLayout()
        self.pick_btn = QPushButton("Выбрать файл…")
        self.pick_btn.clicked.connect(self.on_choose_file)
        self.clear_btn = QPushButton("Очистить")
        self.clear_btn.clicked.connect(self.on_clear_file)
        file_row.addWidget(self.pick_btn, 1)
        file_row.addWidget(self.clear_btn)
        input_layout.addLayout(file_row)

        ex_label = QLabel("Быстрые примеры:")
        ex_label.setStyleSheet("color: #9bb0cf; font-size: 12px;")
        input_layout.addWidget(ex_label)

        ex_grid = QGridLayout()
        for idx, (title, filename) in enumerate(
            [
                ("Canine", "arknights_canine.png"),
                ("Caprinae", "arknights_caprinae.png"),
                ("Cautus", "arknights_cautus.png"),
                ("Elafia", "arknights_elafia.png"),
                ("Feline", "arknights_feline.png"),
                ("Forte", "arknights_forte.png"),
                ("Kuranta", "arknights_kuranta.png"),
                ("Liberi", "arknights_liberi.png"),
                ("Sankta", "arknights_sankta.png"),
                ("Sarkaz", "arknights_sarkaz.png"),
                ("Ursus", "arknights_ursus.png"),
                ("Vouivre", "arknights_vouivre.png"),
                ("Savra", "arknights_savra.png"),
                ("Phidia", "arknights_phidia.png"),
                ("Ægir", "arknights_aegir.png"),
                ("Durin", "arknights_durin.png"),
                ("Zalak", "arknights_zalak.png"),
            ]
        ):
            btn = QPushButton(title)
            path = EXAMPLES_DIR / filename
            btn.setEnabled(path.is_file())
            btn.clicked.connect(lambda _checked=False, p=path: self.load_image_file(p))
            ex_grid.addWidget(btn, idx // 4, idx % 4)
        input_layout.addLayout(ex_grid)

        topk_row = QHBoxLayout()
        topk_row.addWidget(QLabel("top_k:"))
        self.topk_spin = QSpinBox()
        self.topk_spin.setRange(1, 17)
        self.topk_spin.setValue(4)
        topk_row.addWidget(self.topk_spin)
        topk_row.addStretch(1)
        input_layout.addLayout(topk_row)

        self.predict_btn = QPushButton("Определить расу (POST /predict)")
        self.predict_btn.setObjectName("primaryBtn")
        self.predict_btn.clicked.connect(self.on_predict)
        input_layout.addWidget(self.predict_btn)
        left.addWidget(input_box)
        left.addStretch(1)
        outer.addWidget(left_widget)

        # Right tabs
        self.tabs = QTabWidget()
        outer.addWidget(self.tabs, 1)

        # Tab 1: Classification
        tab_cls = QWidget()
        cls_layout = QVBoxLayout(tab_cls)
        cls_layout.setContentsMargins(12, 12, 12, 12)
        cls_layout.setSpacing(10)

        self.preview_label = _ImageDropPreview()
        self.preview_label.file_dropped.connect(self.load_image_file)
        cls_layout.addWidget(self.preview_label)

        self.file_caption = QLabel("Файл не выбран")
        self.file_caption.setStyleSheet("color: #9bb0cf; font-size: 12px;")
        cls_layout.addWidget(self.file_caption)

        self.loading_bar = QProgressBar()
        self.loading_bar.setRange(0, 0)
        self.loading_bar.setVisible(False)
        cls_layout.addWidget(self.loading_bar)

        self.banner_label = QLabel()
        self.banner_label.setWordWrap(True)
        self.banner_label.setVisible(False)
        cls_layout.addWidget(self.banner_label)

        res_box = QGroupBox("РЕЗУЛЬТАТ СКАНИРОВАНИЯ // CLASSIFICATION")
        res_layout = QVBoxLayout(res_box)

        self.pred_title = QLabel("—")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        self.pred_title.setFont(title_font)
        res_layout.addWidget(self.pred_title)

        self.pred_subtitle = QLabel("Загрузите изображение и нажмите «Определить расу».")
        self.pred_subtitle.setWordWrap(True)
        self.pred_subtitle.setStyleSheet("color: #9bb0cf;")
        res_layout.addWidget(self.pred_subtitle)

        self.topk_container = QVBoxLayout()
        res_layout.addLayout(self.topk_container)

        self.markers_label = QLabel("")
        self.markers_label.setWordWrap(True)
        self.markers_label.setStyleSheet("color: #ffd57e; margin-top: 6px; font-weight: 500;")
        res_layout.addWidget(self.markers_label)

        self.pheno_hint_label = QLabel("")
        self.pheno_hint_label.setWordWrap(True)
        self.pheno_hint_label.setStyleSheet("color: #8ee6b4; font-size: 12px;")
        res_layout.addWidget(self.pheno_hint_label)

        self.tags_label = QLabel("")
        self.tags_label.setWordWrap(True)
        self.tags_label.setStyleSheet("color: #b7c9e2; margin-top: 4px;")
        res_layout.addWidget(self.tags_label)

        self.meta_footer = QLabel("")
        self.meta_footer.setStyleSheet("color: #7e8da4; font-size: 11px;")
        res_layout.addWidget(self.meta_footer)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(res_box)
        cls_layout.addWidget(scroll, 1)
        self.tabs.addTab(tab_cls, "СКАНИРОВАНИЕ")

        # Tab 2: Offline model metrics
        tab_metrics = QWidget()
        m_layout = QVBoxLayout(tab_metrics)
        m_layout.setContentsMargins(12, 12, 12, 12)
        m_layout.setSpacing(10)

        self.load_metrics_btn = QPushButton("Загрузить офлайн-метрики (GET /model/metrics)")
        self.load_metrics_btn.clicked.connect(self.on_load_metrics)
        m_layout.addWidget(self.load_metrics_btn)

        self.metrics_text = QTextEdit()
        self.metrics_text.setReadOnly(True)
        self.metrics_text.setPlainText(
            "Войдите в систему (JWT) и нажмите кнопку выше для загрузки отчёта."
        )
        m_layout.addWidget(self.metrics_text, 1)
        self.tabs.addTab(tab_metrics, "ТЕЛЕМЕТРИЯ МОДЕЛИ")

        # Tab 3: Batch verification on unseen characters
        self._batch_worker: _BatchEvalWorker | None = None
        tab_batch = QWidget()
        b_layout = QVBoxLayout(tab_batch)
        b_layout.setContentsMargins(12, 12, 12, 12)
        b_layout.setSpacing(10)

        b_btns = QHBoxLayout()
        holdout_dir = EXAMPLES_DIR / "holdout"
        suffixes = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        n_holdout = (
            sum(
                1
                for p in holdout_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in suffixes
            )
            if holdout_dir.is_dir()
            else 0
        )
        self.batch_holdout_btn = QPushButton(
            f"Проверить {n_holdout} новых персонажей (HTTP /predict)"
            if n_holdout
            else "Проверить Holdout (HTTP /predict)"
        )
        self.batch_holdout_btn.setEnabled(n_holdout > 0)
        self.batch_holdout_btn.clicked.connect(lambda: self.start_batch_eval(holdout_dir))
        self.batch_dir_btn = QPushButton("Выбрать свою папку…")
        self.batch_dir_btn.clicked.connect(self.on_choose_batch_dir)
        self.batch_stop_btn = QPushButton("Стоп")
        self.batch_stop_btn.setEnabled(False)
        self.batch_stop_btn.clicked.connect(self.on_stop_batch)
        b_btns.addWidget(self.batch_holdout_btn, 1)
        b_btns.addWidget(self.batch_dir_btn)
        b_btns.addWidget(self.batch_stop_btn)
        b_layout.addLayout(b_btns)

        self.batch_progress = QProgressBar()
        self.batch_progress.setValue(0)
        b_layout.addWidget(self.batch_progress)

        self.batch_summary_label = QLabel(
            "Войдите в систему (JWT) слева и запустите пакетную проверку по HTTP API."
        )
        self.batch_summary_label.setWordWrap(True)
        self.batch_summary_label.setStyleSheet("color: #ffd57e; font-weight: 600;")
        b_layout.addWidget(self.batch_summary_label)

        self.batch_text = QTextEdit()
        self.batch_text.setReadOnly(True)
        b_layout.addWidget(self.batch_text, 1)
        self.tabs.addTab(
            tab_batch,
            f"Проверка на Holdout ({n_holdout} фото)" if n_holdout else "Проверка на Holdout",
        )

    def _run_async(
        self,
        fn: Callable[[], Any],
        *,
        on_success: Callable[[Any], None],
        on_error: Callable[[Exception], None],
        busy_text: str | None = None,
    ) -> None:
        if busy_text:
            self._set_loading(True, busy_text)
        worker = _ApiWorker(fn, self)
        self._workers.append(worker)

        def _cleanup() -> None:
            if worker in self._workers:
                self._workers.remove(worker)
            worker.deleteLater()

        def _ok(res: Any) -> None:
            if busy_text:
                self._set_loading(False)
            on_success(res)
            _cleanup()

        def _err(exc: Exception) -> None:
            if busy_text:
                self._set_loading(False)
            on_error(exc)
            _cleanup()

        worker.succeeded.connect(_ok)
        worker.failed.connect(_err)
        worker.start()

    def _set_loading(self, active: bool, text: str = "") -> None:
        self.loading_bar.setVisible(active)
        self.predict_btn.setEnabled(not active)
        self.login_btn.setEnabled(not active)
        self.check_btn.setEnabled(not active)
        if active and text:
            self._show_banner(text, kind="info")

    def _show_banner(self, text: str, *, kind: str = "info") -> None:
        palettes = {
            "info": ("#16243a", "#3b82f6", "#cfe2ff"),
            "warn": ("#2b2210", "#eab308", "#fde68a"),
            "error": ("#33151a", "#ef4444", "#fecaca"),
            "ok": ("#10291e", "#22c55e", "#bbf7d0"),
        }
        bg, border, fg = palettes.get(kind, palettes["info"])
        self.banner_label.setStyleSheet(
            f"background-color: {bg}; border: 1px solid {border}; "
            f"border-radius: 6px; padding: 8px 10px; color: {fg};"
        )
        self.banner_label.setText(text)
        self.banner_label.setVisible(True)

    def _clear_banner(self) -> None:
        self.banner_label.setVisible(False)
        self.banner_label.clear()

    def _sync_client_url(self) -> ArknightsAPIClient:
        url = self.url_input.text().strip().rstrip("/")
        if url and url != self._client.base_url:
            self._client = ArknightsAPIClient(url)
        return self._client

    def refresh_connection(self) -> None:
        client = self._sync_client_url()

        def _fetch() -> tuple[dict[str, Any], dict[str, Any]]:
            return client.health(), client.info()

        def _ok(res: tuple[dict[str, Any], dict[str, Any]]) -> None:
            health, info = res
            loaded = bool(health.get("model_loaded"))
            if loaded:
                self.api_status_label.setText("API онлайн · модель загружена")
                self.api_status_label.setStyleSheet("color: #22c55e; font-size: 12px;")
            else:
                self.api_status_label.setText("API онлайн · модель не загружена (503)")
                self.api_status_label.setStyleSheet("color: #eab308; font-size: 12px;")

            w_in, h_in = info["input_size"][:2]
            ch_in = info.get("input_channels", 3)
            cls_str = ", ".join(info.get("classes", []))
            self.info_label.setText(
                f"Модель: {info['model_name']} ({info['model_version']})\n"
                f"Бэкенд: {info['inference_backend']}\n"
                f"Вход: {w_in}×{h_in}×{ch_in}\n"
                f"Классы ({info['num_classes']}): {cls_str}"
            )
            num_cls = max(1, int(info.get("num_classes", 17)))
            self.topk_spin.setRange(1, num_cls)
            if self.topk_spin.value() > num_cls:
                self.topk_spin.setValue(num_cls)

        def _err(exc: Exception) -> None:
            msg = format_api_error(exc) if isinstance(exc, APIClientError) else str(exc)
            self.api_status_label.setText(f"API недоступен: {msg}")
            self.api_status_label.setStyleSheet("color: #ef4444; font-size: 12px;")
            self.info_label.setText("GET /info: недоступен")

        self._run_async(_fetch, on_success=_ok, on_error=_err)

    def on_login(self) -> None:
        client = self._sync_client_url()
        username = self.username_input.text()
        password = self.password_input.text()
        self._clear_banner()

        def _do() -> tuple[dict[str, Any], dict[str, Any]]:
            tokens = client.login(username, password)
            me = client.me(tokens["access_token"])
            return tokens, me

        def _ok(res: tuple[dict[str, Any], dict[str, Any]]) -> None:
            tokens, me = res
            self._access_token = tokens["access_token"]
            self._refresh_token = tokens["refresh_token"]
            self._username = str(me.get("username", username))
            self.auth_status_label.setText(f"Вошли как {self._username}")
            self.auth_status_label.setStyleSheet("color: #22c55e; font-size: 12px;")
            self.logout_btn.setEnabled(True)
            self._show_banner(f"Авторизация успешна ({self._username}).", kind="ok")

        def _err(exc: Exception) -> None:
            msg = format_api_error(exc) if isinstance(exc, APIClientError) else str(exc)
            self.auth_status_label.setText(f"Ошибка входа: {msg}")
            self.auth_status_label.setStyleSheet("color: #ef4444; font-size: 12px;")
            self._show_banner(msg, kind="error")

        self._run_async(_do, on_success=_ok, on_error=_err, busy_text="Выполняется вход (JWT)...")

    def on_logout(self) -> None:
        client = self._sync_client_url()
        access = self._access_token
        refresh = self._refresh_token
        self._access_token = None
        self._refresh_token = None
        self._username = None
        self.logout_btn.setEnabled(False)
        self.auth_status_label.setText("Не авторизован")
        self.auth_status_label.setStyleSheet("color: #eab308; font-size: 12px;")

        if access:
            self._run_async(
                lambda: client.logout(access, refresh),
                on_success=lambda _r: self._show_banner("Сессия завершена.", kind="info"),
                on_error=lambda _e: None,
            )

    def on_choose_file(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите изображение персонажа",
            str(EXAMPLES_DIR if EXAMPLES_DIR.is_dir() else ROOT_DIR),
            "Images (*.png *.jpg *.jpeg *.webp);;All files (*)",
        )
        if path_str:
            self.load_image_file(Path(path_str))

    def load_image_file(self, path: Path) -> None:
        if not path.is_file():
            self._show_banner(f"Файл не найден: {path}", kind="error")
            return
        data = path.read_bytes()
        suffix = path.suffix.lower()
        ctype = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
        }.get(suffix, "image/png")

        self._selected_bytes = data
        self._selected_name = path.name
        self._selected_content_type = ctype
        self._clear_banner()

        pix = QPixmap()
        if data and pix.loadFromData(data):
            scaled = pix.scaled(
                520,
                260,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.preview_label.setPixmap(scaled)
        else:
            self.preview_label.setPixmap(QPixmap())
            self.preview_label.setText(
                "Предпросмотр не удался (возможно, файл битый — "
                "его можно отправить в API для теста 400)."
            )
        self.file_caption.setText(f"Выбран файл: {path.name} ({len(data) / 1024:.1f} КБ)")

    def on_clear_file(self) -> None:
        self._selected_bytes = None
        self._selected_name = ""
        self.preview_label.setPixmap(QPixmap())
        self.preview_label.setText(
            "Изображение не выбрано.\nПеретащите файл сюда или нажмите «Выбрать файл…»."
        )
        self.file_caption.setText("Файл не выбран")
        self._clear_banner()

    def on_predict(self) -> None:
        if self._selected_bytes is None or len(self._selected_bytes) == 0:
            self._show_banner(
                "Пустой ввод: выберите файл изображения или пример слева.",
                kind="warn",
            )
            return
        if not self._access_token:
            self._show_banner(
                "Нет активного JWT-токена: нажмите «Войти» в блоке авторизации.",
                kind="error",
            )
            return

        client = self._sync_client_url()
        img_bytes = self._selected_bytes
        fname = self._selected_name or "image.png"
        ctype = self._selected_content_type
        top_k = self.topk_spin.value()

        def _do() -> dict[str, Any]:
            assert self._access_token is not None
            try:
                return client.predict_image(
                    self._access_token,
                    image_bytes=img_bytes,
                    filename=fname,
                    content_type=ctype,
                    top_k=top_k,
                )
            except APIClientError as exc:
                if exc.status_code == 401 and exc.code == "token_expired" and self._refresh_token:
                    tokens = client.refresh(self._refresh_token)
                    self._access_token = tokens["access_token"]
                    self._refresh_token = tokens["refresh_token"]
                    return client.predict_image(
                        tokens["access_token"],
                        image_bytes=img_bytes,
                        filename=fname,
                        content_type=ctype,
                        top_k=top_k,
                    )
                raise

        def _ok(result: dict[str, Any]) -> None:
            self._render_prediction(result)

        def _err(exc: Exception) -> None:
            msg = format_api_error(exc) if isinstance(exc, APIClientError) else str(exc)
            self._show_banner(msg, kind="error")

        self._run_async(
            _do,
            on_success=_ok,
            on_error=_err,
            busy_text="Отправка изображения в HTTP API и инференс...",
        )

    def _render_prediction(self, result: dict[str, Any]) -> None:
        pred = str(result["predicted_label"])
        conf = float(result["confidence"])
        meta = RACE_META.get(pred, {"title": pred, "subraces": "—", "traits": "—"})

        self.pred_title.setText(f"{meta['title']} — {conf * 100:.1f}%")
        if conf < 0.60:
            self._show_banner(
                "Низкая уверенность (< 60%): возможен скин или скрытые уши/перья.",
                kind="warn",
            )
        else:
            self._show_banner("Предсказание получено по HTTP API.", kind="ok")
        self.pred_subtitle.setText(
            f"Подрасы: {meta['subraces']} · ориентиры: {meta['traits']}"
        )

        # Clear old top-k rows
        while self.topk_container.count():
            item = self.topk_container.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._topk_bars.clear()

        for entry in result.get("top_k", []):
            row_w = QWidget()
            row_l = QHBoxLayout(row_w)
            row_l.setContentsMargins(0, 2, 0, 2)
            lbl = QLabel(str(entry["label"]))
            lbl.setFixedWidth(72)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            val = float(entry["confidence"])
            bar.setValue(round(val * 1000))
            bar.setFormat(f"{val * 100:.1f}%")
            row_l.addWidget(lbl)
            row_l.addWidget(bar, 1)
            self.topk_container.addWidget(row_w)
            self._topk_bars.append((lbl, bar))

        markers = result.get("markers") or []
        marker_map = {m["tag"]: float(m["score"]) for m in markers}
        if markers:
            marker_parts = [
                f"{MARKER_LABELS_RU.get(m['tag'], m['tag'])} ({m['score'] * 100:.0f}%)"
                for m in markers[:7]
            ]
            self.markers_label.setText("Маркировки признаков: " + " · ".join(marker_parts))
        else:
            self.markers_label.setText(
                "Маркировки признаков: явные морфологические теги не выделены"
            )

        self.pheno_hint_label.setText(self._phenotype_hint(pred, marker_map))

        tags = result.get("detected_tags") or []
        if tags:
            tag_str = ", ".join(f"{t['tag']} ({t['score']:.2f})" for t in tags)
            self.tags_label.setText(f"Общие теги WD14: {tag_str}")
        else:
            self.tags_label.setText("")

        self.meta_footer.setText(
            f"Время API: {result['elapsed_ms']:.1f} мс · "
            f"Модель: {result['model_version']} · "
            f"Backend: {result['inference_backend']}"
        )

    def on_load_metrics(self) -> None:
        if not self._access_token:
            self.metrics_text.setPlainText("Сначала войдите в систему (JWT) слева.")
            return
        client = self._sync_client_url()
        token = self._access_token

        def _ok(report: dict[str, Any]) -> None:
            ci = report.get("bootstrap_95ci", {}).get("accuracy_95ci", [])
            lines = [
                f"Модель: {report.get('model_version')} ({report.get('architecture')})",
                f"Датасет: {report.get('samples')} изображений, "
                f"{report.get('operators')} операторов, {report.get('characters')} персонажей",
                f"Валидация: {report.get('evaluation')}",
                "",
                f"5-fold OOF Accuracy: {report['accuracy'] * 100:.2f}% "
                f"(95% CI: [{ci[0]*100:.1f}%, {ci[1]*100:.1f}%])"
                if len(ci) == 2
                else f"5-fold OOF Accuracy: {report['accuracy'] * 100:.2f}%",
                f"5-fold Macro-F1:     {report['macro_f1'] * 100:.2f}%",
            ]
            ablation = report.get("ablation", {})
            if ablation:
                lines.append("\nСравнение на 5-fold CV:")
                for mname, mvals in ablation.items():
                    if "accuracy" in mvals and "macro_f1" in mvals:
                        lines.append(
                            f"  {mname:28s} -> acc={mvals['accuracy']*100:.1f}%, "
                            f"F1={mvals['macro_f1']*100:.1f}%"
                        )
            lines.append("\nПо классам:")
            for cls, vals in report.get("per_class", {}).items():
                p_val = vals.get("precision")
                r_val = vals.get("recall")
                p_str = f"{p_val:.3f}" if p_val is not None else "—"
                r_str = f"{r_val:.3f}" if r_val is not None else "—"
                lines.append(
                    f"  {cls:8s} -> P={p_str}, R={r_str}, "
                    f"F1={vals['f1']:.3f} (n={vals['support']})"
                )
            lines.append("\nПо типу кадра:")
            for view, vals in report.get("per_view", {}).items():
                lines.append(
                    f"  {view:6s} -> accuracy={vals['accuracy']*100:.1f}%, "
                    f"macro_f1={vals['macro_f1']*100:.1f}% (n={vals['samples']})"
                )
            cl = report.get("clustering", {})
            if cl:
                lines.append("\nКластеризация KMeans (без учителя):")
                for name, vals in cl.items():
                    lines.append(
                        f"  {name:24s} -> ARI={vals['ari']:.4f}, "
                        f"NMI={vals['nmi']:.4f}, Sil={vals['silhouette']:.4f}"
                    )
            hold = report.get("unseen_holdout", {})
            if hold:
                lines.extend(
                    [
                        "",
                        f"Отложенный Holdout ({hold['samples']} фото, "
                        f"{hold['characters']} новых персонажей):",
                        f"  Accuracy={hold['accuracy'] * 100:.2f}%, "
                        f"Macro-F1={hold['macro_f1'] * 100:.2f}%",
                        f"  Средняя уверенность: верные={hold['mean_conf_correct']*100:.1f}%, "
                        f"ошибочные={hold['mean_conf_wrong']*100:.1f}%",
                        f"  При уверенности >= 80% ({hold['high_conf_80_samples']} фото): "
                        f"точность={hold['high_conf_80_accuracy'] * 100:.1f}%",
                    ]
                )
            self.metrics_text.setPlainText("\n".join(lines))

        def _err(exc: Exception) -> None:
            msg = format_api_error(exc) if isinstance(exc, APIClientError) else str(exc)
            self.metrics_text.setPlainText(f"Ошибка загрузки метрик: {msg}")

        self._run_async(lambda: client.model_metrics(token), on_success=_ok, on_error=_err)

    def on_choose_batch_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Выберите папку с подпапками рас (например canine/, sankta/...)",
            str(EXAMPLES_DIR),
        )
        if chosen:
            self.start_batch_eval(Path(chosen))

    def on_stop_batch(self) -> None:
        if self._batch_worker is not None and self._batch_worker.isRunning():
            self._batch_worker.request_stop()
            self.batch_stop_btn.setEnabled(False)

    def start_batch_eval(self, folder: Path) -> None:
        if not self._access_token:
            self.batch_summary_label.setText("Сначала войдите в систему (JWT) слева.")
            return
        if self._batch_worker is not None and self._batch_worker.isRunning():
            return
        suffixes = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        items: list[tuple[str, Path]] = []
        if folder.is_dir():
            for sub in sorted(folder.iterdir()):
                if not sub.is_dir():
                    continue
                for img_path in sorted(sub.iterdir()):
                    if img_path.is_file() and img_path.suffix.lower() in suffixes:
                        items.append((sub.name, img_path))
        if not items:
            self.batch_summary_label.setText(
                f"В папке {folder} не найдены подпапки с изображениями."
            )
            return

        client = self._sync_client_url()
        self.batch_text.clear()
        self.batch_progress.setRange(0, len(items))
        self.batch_progress.setValue(0)
        self.batch_holdout_btn.setEnabled(False)
        self.batch_dir_btn.setEnabled(False)
        self.batch_stop_btn.setEnabled(True)
        self.batch_summary_label.setText(f"Идёт проверка {len(items)} изображений по HTTP API...")

        worker = _BatchEvalWorker(client, self._access_token, items, self)
        self._batch_worker = worker

        def _on_progress(idx: int, total: int, line: str) -> None:
            self.batch_progress.setValue(idx)
            self.batch_text.append(line)
            self.batch_summary_label.setText(f"Обработано {idx} / {total}...")

        def _on_done(stats: dict[str, Any]) -> None:
            self.batch_holdout_btn.setEnabled((EXAMPLES_DIR / "holdout").is_dir())
            self.batch_dir_btn.setEnabled(True)
            self.batch_stop_btn.setEnabled(False)
            done_n = stats["done"]
            h_tot = stats["high_80_total"]
            h_pct = (stats["high_80_ok"] / h_tot * 100.0) if h_tot else 0.0
            status = "Остановлено" if stats["stopped"] else "Готово"
            self.batch_summary_label.setText(
                f"{status}: {stats['right']}/{done_n} верно "
                f"({stats['accuracy'] * 100:.1f}%) · увер. верных "
                f"{stats['mean_conf_right'] * 100:.1f}% vs ошибок "
                f"{stats['mean_conf_wrong'] * 100:.1f}% · при >=80%: "
                f"{stats['high_80_ok']}/{h_tot} ({h_pct:.1f}%)"
            )
            self.batch_text.append("\nПо классам:")
            for cls, (ok_c, tot_c) in sorted(stats["per_class"].items()):
                self.batch_text.append(f"  {cls:9s}: {ok_c}/{tot_c} ({ok_c / tot_c * 100:.1f}%)")

        def _on_err(msg: str) -> None:
            self.batch_holdout_btn.setEnabled((EXAMPLES_DIR / "holdout").is_dir())
            self.batch_dir_btn.setEnabled(True)
            self.batch_stop_btn.setEnabled(False)
            self.batch_summary_label.setText(f"Ошибка пакетной проверки: {msg}")

        worker.progressed.connect(_on_progress)
        worker.completed.connect(_on_done)
        worker.failed.connect(_on_err)
        worker.start()

    @staticmethod
    def _phenotype_hint(pred: str, marker_map: dict[str, float]) -> str:
        halo = max(
            marker_map.get("halo", 0.0),
            marker_map.get("mechanical_halo", 0.0),
            marker_map.get("star_halo", 0.0),
        )
        demon_score = max(
            marker_map.get("horns", 0.0),
            marker_map.get("demon_horns", 0.0),
            marker_map.get("demon_wings", 0.0),
            marker_map.get("demon_tail", 0.0),
        )
        if halo >= 0.25 and demon_score >= 0.25:
            return (
                "Гибридный паттерн: обнаружены и нимб Санкты, и демонические черты Сарказ "
                "(похоже на Падшего Санкту / Fallen Sankta, напр. Мостима)."
            )
        if pred == "sankta" and halo >= 0.10:
            return (
                "⭕ Над головой уверенно зафиксирован нимб — "
                "главный отличительный маркер Санкты."
            )
        if pred == "cautus" and marker_map.get("rabbit_ears", 0.0) >= 0.10:
            return "🥕 Зафиксирован маркер rabbit_ears (длинные заячьи уши Cautus)."
        if pred == "caprinae":
            return "🐐 Ключевой ориентир Caprinae: витые/козьи рога (goat_horns, sheep_horns)."
        if pred == "elafia":
            return "🦌 Ключевой ориентир Elafia: ветвистые оленьи рога (antlers)."
        if pred == "forte":
            return "🐂 Ключевой ориентир Forte: мощные бычьи рога (cow_horns) и уши."
        if pred == "sarkaz":
            if max(marker_map.get("bat_wings", 0.0), marker_map.get("fangs", 0.0)) >= 0.15:
                return (
                    "Подвид Сарказ (ориентир): заметны черты Вампира "
                    "(bat_wings / fangs) из Royal Court."
                )
            if marker_map.get("pointy_ears", 0.0) >= 0.25 and demon_score < 0.15:
                return (
                    "Подвид Сарказ (ориентир): заострённые уши без крупных рогов "
                    "(возможны Banshee / кастеры)."
                )
            return (
                "Подвиды Сарказ (Royal Court): Vampire, Banshee, Gargoyle, "
                "Cyclops, Djall, Diablo, Wendigo, Lich."
            )
        return ""


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyleSheet(APP_STYLESHEET)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
