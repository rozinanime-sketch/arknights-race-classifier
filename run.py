#!/usr/bin/env python3
"""Единая точка входа: создаёт venv, ставит зависимости и запускает продукт.

Использование:
    python run.py               # запуск всего вместе: HTTP API + PyQt6 Desktop
    python run.py --api         # только HTTP API-сервер
    python run.py --ui          # только Desktop-приложение PyQt6
    python run.py --dev         # только API с hot-reload
    python run.py --install     # установить зависимости и выйти
    python run.py --test        # запустить тесты и выйти
    python run.py --smoke       # проверить работающий сервер (логин + /info + /predict)
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
REQUIREMENTS = ROOT / "requirements.txt"
REQUIREMENTS_UI = ROOT / "requirements-ui.txt"
REQUIREMENTS_DEV = ROOT / "requirements-dev.txt"
ENV_EXAMPLE = ROOT / ".env.example"
ENV_FILE = ROOT / ".env"
MODEL_DIR = ROOT / "model"
REQUIRED_MODEL_FILES = [
    MODEL_DIR / "wd14_model.onnx",
    MODEL_DIR / "race_head.onnx",
    MODEL_DIR / "race_head_meta.json",
    MODEL_DIR / "classes.json",
]


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if sys.stdout.isatty() else text


def ok(t: str) -> None:
    print(_c("32", f"  ✓ {t}"))


def warn(t: str) -> None:
    print(_c("33", f"  ⚠ {t}"))


def err(t: str) -> None:
    print(_c("31", f"  ✗ {t}"), file=sys.stderr)


def info(t: str) -> None:
    print(_c("36", f"  → {t}"))


def head(t: str) -> None:
    print(_c("1", f"\n{t}"))


def _in_venv() -> bool:
    return sys.prefix != sys.base_prefix or os.environ.get("VIRTUAL_ENV") is not None


def _venv_python() -> Path:
    if sys.platform == "win32":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def _bootstrap_venv() -> None:
    if _in_venv():
        return

    venv_py = _venv_python()
    if not venv_py.exists():
        head("Создание виртуального окружения (.venv)")
        result = subprocess.run([sys.executable, "-m", "venv", str(VENV_DIR)], check=False)
        if result.returncode != 0:
            err("Не удалось создать venv")
            sys.exit(1)
        ok(f"Создан {VENV_DIR}")
    else:
        head("Виртуальное окружение")
        ok(f"Найден {VENV_DIR}")

    info(f"Перезапуск в venv: {venv_py}")
    os.execv(str(venv_py), [str(venv_py), __file__, *sys.argv[1:]])


def _python() -> str:
    return sys.executable


def _run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    info(" ".join(str(c) for c in cmd))
    return subprocess.run(cmd, **kwargs)


def _check_python_version() -> None:
    head("Проверка Python")
    major, minor = sys.version_info[:2]
    if (major, minor) < (3, 10):
        err(f"Требуется Python 3.10+, найден {major}.{minor}")
        sys.exit(1)
    ok(f"Python {major}.{minor} ({sys.executable})")


def _check_model_files() -> None:
    head("Проверка файлов моделей")
    missing = [f for f in REQUIRED_MODEL_FILES if not f.is_file()]
    if missing:
        for f in missing:
            err(f"Не найден: {f.relative_to(ROOT)}")
        print()
        warn("Выполните ноутбук notebooks/arknights_race_classifier.ipynb и проверьте model/.")
        sys.exit(1)
    for f in REQUIRED_MODEL_FILES:
        ok(f.relative_to(ROOT))


def _check_env() -> None:
    head("Проверка .env")
    if not ENV_FILE.exists():
        warn(".env не найден — создаём из .env.example")
        shutil.copy(ENV_EXAMPLE, ENV_FILE)
        ok(f"Создан {ENV_FILE}")
    else:
        ok(".env существует")

    text = ENV_FILE.read_text(encoding="utf-8")
    if "replace-with-a-long-random-secret" in text:
        warn("JWT_SECRET не изменён — замените перед публикацией!")
    if "change-me" in text or "AUTH_PASSWORD=student" in text:
        warn("AUTH_PASSWORD используется учебный по умолчанию")


def _install(*, dev: bool = False, with_ui: bool = True) -> None:
    if dev:
        files = [REQUIREMENTS_DEV]
    elif with_ui:
        files = [REQUIREMENTS, REQUIREMENTS_UI]
    else:
        files = [REQUIREMENTS]
    names = ", ".join(p.name for p in files)
    head(f"Установка зависимостей ({names})")
    subprocess.run(
        [_python(), "-m", "pip", "install", "--upgrade", "pip"],
        check=False,
        capture_output=True,
    )
    cmd = [_python(), "-m", "pip", "install"]
    for req in files:
        cmd.extend(["-r", str(req)])
    result = _run(cmd, check=False)
    if result.returncode != 0:
        err("pip install завершился с ошибкой.")
        sys.exit(result.returncode)
    ok("Зависимости установлены")


def _check_imports(*, include_ui: bool = True) -> bool:
    head("Проверка импортов")
    packages = {
        "fastapi": "fastapi",
        "uvicorn": "uvicorn",
        "pydantic": "pydantic",
        "PIL": "Pillow",
        "numpy": "numpy",
        "onnxruntime": "onnxruntime",
        "aiosqlite": "aiosqlite",
        "argon2": "argon2-cffi",
        "httpx": "httpx",
    }
    if include_ui:
        packages["PyQt6"] = "PyQt6"
    missing = []
    for module, pkg in packages.items():
        try:
            __import__(module)
            ok(pkg)
        except ImportError:
            err(f"{pkg} — не установлен")
            missing.append(pkg)
    return len(missing) == 0


def _run_tests() -> None:
    head("Запуск тестов")
    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    result = _run([_python(), "-m", "pytest", "-ra", "--tb=short"], cwd=ROOT, env=env, check=False)
    sys.exit(result.returncode)


def _is_server_up(url: str = "http://127.0.0.1:8000/ready") -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=1.0) as resp:
            return resp.status == 200
    except Exception:
        return False


def _stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def _run_smoke() -> None:
    head("Проверка сервера (smoke test)")
    username = "student"
    password = "change-me"
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            if line.startswith("AUTH_USERNAME="):
                username = line.split("=", 1)[1].strip()
            elif line.startswith("AUTH_PASSWORD="):
                password = line.split("=", 1)[1].strip()

    server_proc: subprocess.Popen | None = None
    if not _is_server_up("http://127.0.0.1:8000/health"):
        warn("Сервер не запущен — поднимаю временно на время проверки...")
        server_proc = subprocess.Popen(
            [_python(), "-m", "app"],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(30):
            if _is_server_up("http://127.0.0.1:8000/health"):
                break
            if server_proc.poll() is not None:
                err("Не удалось запустить временный сервер")
                sys.exit(1)
            time.sleep(0.5)
        else:
            _stop_proc(server_proc)
            err("Сервер не ответил за 15 секунд")
            sys.exit(1)
        ok("Временный сервер готов")

    try:
        result = _run(
            [
                _python(),
                str(ROOT / "scripts" / "smoke_test.py"),
                "--username",
                username,
                "--password",
                password,
            ],
            cwd=ROOT,
            check=False,
        )
    finally:
        if server_proc is not None:
            _stop_proc(server_proc)
            ok("Временный сервер остановлен")

    sys.exit(result.returncode)


def _start_server(*, dev: bool = False) -> None:
    head("Запуск API-сервера")
    if dev:
        ok("Режим разработки (--reload)")
        cmd = [
            _python(),
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--reload",
            "--no-access-log",
        ]
    else:
        ok("Продакшн-режим")
        cmd = [_python(), "-m", "app"]

    print()
    print(_c("1;32", "  API запущен    →") + "  http://localhost:8000")
    print(_c("1;32", "  Документация   →") + "  http://localhost:8000/docs")
    print(_c("1;32", "  Информация     →") + "  http://localhost:8000/info")
    print()

    result = _run(cmd, cwd=ROOT, check=False)
    sys.exit(result.returncode)


def _start_ui() -> None:
    head("Запуск desktop-приложения PyQt6")
    cmd = [_python(), str(ROOT / "ui" / "app.py")]
    print()
    print(_c("1;32", "  Desktop GUI    →") + "  PyQt6 (подключение к API http://127.0.0.1:8000)")
    print()
    result = _run(cmd, cwd=ROOT, check=False)
    sys.exit(result.returncode)


def _start_all() -> None:
    """Start the FastAPI backend in background and open the PyQt6 desktop window."""
    head("Запуск API + PyQt6 Desktop (одним файлом)")
    server_proc: subprocess.Popen | None = None

    if _is_server_up("http://127.0.0.1:8000/health"):
        ok("API уже запущен на http://127.0.0.1:8000 — подключаю Desktop-окно")
    else:
        info("Запуск FastAPI в фоне (http://127.0.0.1:8000)...")
        server_proc = subprocess.Popen(
            [_python(), "-m", "app"],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(40):
            if _is_server_up("http://127.0.0.1:8000/ready"):
                break
            if server_proc.poll() is not None:
                err("API-сервер завершился с ошибкой при старте")
                sys.exit(1)
            time.sleep(0.5)
        else:
            _stop_proc(server_proc)
            err("API-сервер не стал готов за 20 секунд")
            sys.exit(1)
        ok("API готов (http://127.0.0.1:8000 · Swagger: /docs)")

    try:
        info("Открываю окно PyQt6...")
        ui_result = subprocess.run([_python(), str(ROOT / "ui" / "app.py")], cwd=ROOT, check=False)
        exit_code = ui_result.returncode
    except KeyboardInterrupt:
        exit_code = 0
    finally:
        if server_proc is not None:
            _stop_proc(server_proc)
            ok("Фоновый API-сервер остановлен")

    sys.exit(exit_code)


def main() -> None:
    _bootstrap_venv()

    parser = argparse.ArgumentParser(
        description="Единый запуск Arknights Race Classifier (API + Desktop PyQt6)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--api", action="store_true", help="запустить только HTTP API")
    parser.add_argument("--dev", action="store_true", help="только API с hot-reload")
    parser.add_argument("--ui", action="store_true", help="запустить только PyQt6 desktop")
    parser.add_argument("--install", action="store_true", help="установить зависимости и выйти")
    parser.add_argument("--test", action="store_true", help="запустить тесты и выйти")
    parser.add_argument("--smoke", action="store_true", help="smoke-тест API")
    parser.add_argument("--skip-checks", action="store_true", help="пропустить проверки")
    args = parser.parse_args()

    print(_c("1;34", "\n╔══════════════════════════════════════════╗"))
    print(_c("1;34", "║  Arknights Race Classifier — run.py      ║"))
    print(_c("1;34", "╚══════════════════════════════════════════╝"))

    _check_python_version()

    if args.install:
        _install(dev=True)
        ok("Готово! Теперь запустите: python run.py")
        sys.exit(0)

    if args.test:
        if not _check_imports(include_ui=True):
            _install(dev=True)
        _run_tests()

    if args.smoke:
        _run_smoke()

    if args.ui:
        if not args.skip_checks and not _check_imports(include_ui=True):
            _install(with_ui=True)
        _start_ui()

    need_ui = not (args.api or args.dev)
    if not args.skip_checks:
        _check_env()
        if not _check_imports(include_ui=need_ui):
            _install(with_ui=need_ui)
        _check_model_files()

    if args.api or args.dev:
        _start_server(dev=args.dev)
    else:
        _start_all()


if __name__ == "__main__":
    main()
