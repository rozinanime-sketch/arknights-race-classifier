"""Tests for the HTTP API client used by the Streamlit UI."""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.helpers import FakeModelService, make_image
from ui.client import APIClientError, ArknightsAPIClient


class _TestClientTransport(httpx.BaseTransport):
    """Route httpx requests from ArknightsAPIClient through FastAPI TestClient."""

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


def test_ui_client_end_to_end_against_api(settings) -> None:
    app = create_app(settings, model_service=FakeModelService())
    with TestClient(app) as test_client:
        api = ArknightsAPIClient(
            "http://testserver",
            transport=_TestClientTransport(test_client),
        )
        assert api.health()["model_loaded"] is True
        info = api.info()
        assert info["classes"] == [
            "canine",
            "caprinae",
            "cautus",
            "elafia",
            "feline",
            "forte",
            "kuranta",
            "liberi",
            "sankta",
            "sarkaz",
            "ursus",
        ]
        assert info["input_size"] == [448, 448]

        tokens = api.login("tester", "secret-password")
        pred = api.predict_image(
            tokens["access_token"],
            image_bytes=make_image(),
            filename="op.png",
            top_k=3,
        )
        assert pred["predicted_label"] == "feline"
        assert len(pred["top_k"]) == 3
        assert pred["detected_tags"]
        assert pred["markers"]

        api.logout(tokens["access_token"], tokens["refresh_token"])
        with pytest.raises(APIClientError) as exc_info:
            api.me(tokens["access_token"])
        assert exc_info.value.status_code == 401
        assert exc_info.value.code == "token_revoked"


def test_ui_client_handles_empty_and_bad_inputs() -> None:
    api = ArknightsAPIClient("http://127.0.0.1:9")
    with pytest.raises(APIClientError) as exc_creds:
        api.login("   ", "")
    assert exc_creds.value.code == "empty_credentials"

    with pytest.raises(APIClientError) as exc_empty:
        api.predict_image("token", image_bytes=b"", filename="empty.png")
    assert exc_empty.value.code == "empty_input"
