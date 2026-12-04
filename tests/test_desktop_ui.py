"""Offscreen GUI tests for the PyQt6 desktop application."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import httpx
import pytest
from fastapi.testclient import TestClient
from PyQt6.QtWidgets import QApplication

from app.main import create_app
from tests.helpers import CLASSES, FakeModelService, make_image
from ui.app import MainWindow
from ui.client import ArknightsAPIClient


class _TestClientTransport(httpx.BaseTransport):
    def __init__(self, client: TestClient) -> None:
        self._client = client

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        body = request.read()
        resp = self._client.request(
            method=request.method,
            url=str(request.url.raw_path.decode("ascii")),
            headers=dict(request.headers),
            content=body,
        )
        return httpx.Response(
            status_code=resp.status_code,
            headers=resp.headers,
            content=resp.content,
        )


_QT_APP: QApplication | None = None


def _qt_app() -> QApplication:
    global _QT_APP
    if _QT_APP is None:
        inst = QApplication.instance()
        _QT_APP = inst if isinstance(inst, QApplication) else QApplication([])
    return _QT_APP


def test_desktop_window_empty_and_missing_auth_states(tmp_path) -> None:
    _qt_app()
    win = MainWindow("http://127.0.0.1:9", auto_connect=False)
    win.on_predict()
    assert not win.banner_label.isHidden()
    assert "Пустой ввод" in win.banner_label.text()

    img = tmp_path / "op.png"
    img.write_bytes(make_image())
    win.load_image_file(img)
    win.on_predict()
    assert not win.banner_label.isHidden()
    assert "JWT-токена" in win.banner_label.text()
    win.close()


def test_desktop_window_end_to_end_via_api(settings, tmp_path) -> None:
    qt_app = _qt_app()
    app = create_app(settings, model_service=FakeModelService())
    with TestClient(app) as test_client:
        api = ArknightsAPIClient("http://testserver", transport=_TestClientTransport(test_client))
        win = MainWindow("http://testserver", auto_connect=False)
        win._client = api

        win.refresh_connection()
        for _ in range(50):
            qt_app.processEvents()
            if "API онлайн" in win.api_status_label.text():
                break
        assert "API онлайн" in win.api_status_label.text()
        assert f"Классы ({len(CLASSES)}):" in win.info_label.text()
        assert "caprinae" in win.info_label.text()
        assert "sankta" in win.info_label.text()

        tokens = api.login("tester", "secret-password")
        win._access_token = tokens["access_token"]
        win._refresh_token = tokens["refresh_token"]

        img = Path(tmp_path / "sample.png")
        img.write_bytes(make_image())
        win.load_image_file(img)
        result = api.predict_image(
            tokens["access_token"],
            image_bytes=img.read_bytes(),
            filename="sample.png",
            top_k=3,
        )
        win._render_prediction(result)

        assert "Feline" in win.pred_title.text()
        assert len(win._topk_bars) == 3
        assert "Кошачьи уши" in win.markers_label.text()
        assert "cat_ears" in win.tags_label.text()
        assert "fake-arknights-1.0.0" in win.meta_footer.text()

        # Verify batch evaluation tab sends files over HTTP API
        batch_dir = tmp_path / "batch"
        (batch_dir / "feline").mkdir(parents=True)
        (batch_dir / "feline" / "op1.png").write_bytes(make_image())
        (batch_dir / "canine").mkdir(parents=True)
        (batch_dir / "canine" / "op2.png").write_bytes(make_image())
        win.start_batch_eval(batch_dir)
        assert win._batch_worker is not None
        win._batch_worker.wait(5000)
        for _ in range(50):
            qt_app.processEvents()
            if "Готово:" in win.batch_summary_label.text():
                break
        assert "1/2 верно" in win.batch_summary_label.text()
        assert "op1.png" in win.batch_text.toPlainText()
        win.close()


@pytest.mark.parametrize("bad_text", [b"broken-bytes"])
def test_desktop_window_allows_corrupt_file_for_api_error_demo(tmp_path, bad_text) -> None:
    _qt_app()
    win = MainWindow("http://127.0.0.1:9", auto_connect=False)
    bad = tmp_path / "corrupt.png"
    bad.write_bytes(bad_text)
    win.load_image_file(bad)
    assert win._selected_bytes == bad_text
    assert "Предпросмотр не удался" in win.preview_label.text()
    win.close()
