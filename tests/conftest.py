"""Shared fixtures: a fake model backend so unit tests need no ONNX weights."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.helpers import FakeModelService, make_image


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        jwt_secret="unit-test-secret-that-is-long-enough",
        auth_username="tester",
        auth_password="secret-password",
        model_path=tmp_path / "missing-head.onnx",
        backbone_model_path=tmp_path / "missing-backbone.onnx",
        head_meta_path=tmp_path / "missing-meta.json",
        classes_path=tmp_path / "missing-classes.json",
        auth_db_path=tmp_path / "auth.db",
        model_metrics_path=tmp_path / "model_metrics.json",
        argon2_time_cost=1,
        argon2_memory_cost_kib=8_192,
        argon2_parallelism=1,
        max_file_size_mb=1,
        rate_limit_per_minute=100,
        auth_rate_limit_per_minute=100,
        log_level="WARNING",
    )


@pytest.fixture
def app(settings):
    return create_app(
        settings,
        model_service=FakeModelService(),
    )


@pytest.fixture
def client(app):
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def token(client) -> str:
    response = client.post(
        "/auth/token",
        data={"username": "tester", "password": "secret-password"},
    )
    assert response.status_code == 200, response.text
    return response.json()["access_token"]


@pytest.fixture
def auth_headers(token) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def image_bytes() -> bytes:
    return make_image()
