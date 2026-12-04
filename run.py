#!/usr/bin/env python3
"""Единая точка входа: создаёт venv, ставит зависимости и запускает API или UI.

Использование:
    python run.py               # запуск FastAPI-сервера
    python run.py --ui          # запуск desktop-приложения PyQt6
    python run.py --dev         # API с hot-reload
    python run.py --install     # установить зависимости
    python run.py --test        # запустить тесты
    python run.py --smoke       # проверить работающий сервер (логин + /info + /predict)
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
REQUIREMENTS = ROOT / "requirements.txt"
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


def _install(dev: bool = False) -> None:
    req = REQUIREMENTS_DEV if dev else REQUIREMENTS
    head(f"Установка зависимостей ({req.name})")
    subprocess.run(
        [_python(), "-m", "pip", "install", "--upgrade", "pip"],
        check=False,
        capture_output=True,
    )
    result = _run([_python(), "-m", "pip", "install", "-r", str(req)], check=False)
    if result.returncode != 0:
        err("pip install завершился с ошибкой.")
        sys.exit(result.returncode)
    ok("Зависимости установлены")


def _check_imports() -> bool:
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
    }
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
    result = _run([_python(), "-m", "pytest", "-ra", "--tb=short"], cwd=ROOT, check=False)
    sys.exit(result.returncode)


def _is_server_up(url: str = "http://127.0.0.1:8000/health") -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=1.0) as resp:
            return resp.status == 200
    except Exception:
        return False


def _run_smoke() -> None:
    import time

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
    if not _is_server_up():
        warn("Сервер не запущен — поднимаю временно на время проверки...")
        server_proc = subprocess.Popen(
            [_python(), "-m", "app"],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(30):
            if _is_server_up():
                break
            if server_proc.poll() is not None:
                err("Не удалось запустить временный сервер")
                sys.exit(1)
            time.sleep(0.5)
        else:
            server_proc.terminate()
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
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server_proc.kill()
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


def main() -> None:
    _bootstrap_venv()

    parser = argparse.ArgumentParser(
        description="Запуск Arknights Race Classifier API и UI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dev", action="store_true", help="API с hot-reload")
    parser.add_argument("--ui", action="store_true", help="запустить PyQt6 desktop-приложение")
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
        if not _check_imports():
            _install(dev=True)
        _run_tests()

    if args.smoke:
        _run_smoke()

    if args.ui:
        _start_ui()

    if not args.skip_checks:
        _check_env()
        if not _check_imports():
            _install()
        _check_model_files()

    _start_server(dev=args.dev)


if __name__ == "__main__":
    main()
