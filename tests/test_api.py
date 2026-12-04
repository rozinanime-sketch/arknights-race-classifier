"""Contract tests for every endpoint and error class."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.helpers import CLASSES, FakeModelService, assert_error, make_image


def test_health_is_open_and_reports_loaded(client) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_ready_reports_components(client) -> None:
    response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["components"]["image_model"]["ok"] is True
    assert body["components"]["auth_store"]["ok"] is True
    assert body["components"]["rate_limiter"]["backend"] == "memory"


def test_ready_is_503_when_image_model_is_down(settings) -> None:
    app = create_app(settings, model_service=FakeModelService(loaded=False))
    with TestClient(app) as client:
        response = client.get("/ready")
        assert response.status_code == 503
        body = response.json()
        assert body["status"] == "not_ready"
        assert body["components"]["image_model"]["ok"] is False


def test_info_is_open_and_reports_classes_and_input_size(client) -> None:
    response = client.get("/info")
    assert response.status_code == 200
    body = response.json()
    assert body["model_name"] == "arknights-race-classifier"
    assert body["classes"] == CLASSES
    assert body["num_classes"] == len(CLASSES)
    assert body["input_size"] == [448, 448]
    assert body["input_channels"] == 3
    assert body["model_loaded"] is True
    assert body["inference_backend"] == "fake-onnx"


def test_info_falls_back_to_classes_json_when_degraded(settings) -> None:
    settings.classes_path.write_text(
        json.dumps({"classes": CLASSES, "input_size": [448, 448], "preprocessing": "custom"}),
        encoding="utf-8",
    )
    app = create_app(settings, model_service=FakeModelService(loaded=False))
    with TestClient(app) as client:
        response = client.get("/info")
        assert response.status_code == 200
        body = response.json()
        assert body["model_loaded"] is False
        assert body["classes"] == CLASSES
        assert body["input_size"] == [448, 448]


def test_version_is_open(client) -> None:
    response = client.get("/version")
    assert response.status_code == 200
    body = response.json()
    assert body["api_version"] == "1.0.0"
    assert body["model_version"] == client.app.state.settings.model_version
    assert body["model_name"] == "arknights-race-classifier"
    assert body["inference_backend"] == "fake-onnx"
    assert body["framework"] == "PyTorch -> ONNX Runtime"


def test_token_can_be_obtained_as_json(client) -> None:
    response = client.post(
        "/auth/token",
        json={"username": "tester", "password": "secret-password"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == 3600
    assert body["refresh_token"]
    assert body["refresh_expires_in"] == 30 * 24 * 3600
    assert body["access_token"]
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    ("payload", "expected_code"),
    [
        ({"username": "tester", "password": "wrong"}, "invalid_credentials"),
        ({"username": "wrong", "password": "secret-password"}, "invalid_credentials"),
        ({"username": "tester"}, "invalid_credentials"),
        ({"username": 1, "password": "secret-password"}, "invalid_credentials"),
    ],
)
def test_bad_credentials_are_401(client, payload, expected_code) -> None:
    response = client.post(
        "/auth/token",
        data={key: str(value) for key, value in payload.items()},
    )
    error = assert_error(response, 401, expected_code)
    assert response.headers["www-authenticate"].startswith("Bearer")
    assert "secret-password" not in error["message"]


def _login(client) -> dict:
    response = client.post(
        "/auth/token",
        data={"username": "tester", "password": "secret-password"},
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_me_returns_current_user(client, auth_headers) -> None:
    response = client.get("/auth/me", headers=auth_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["username"] == "tester"
    assert body["id"] == 1
    assert body["token_expires_at"] > 0


def test_refresh_rotation_and_reuse_detection(client) -> None:
    tokens = _login(client)
    old_refresh = tokens["refresh_token"]
    response = client.post("/auth/refresh", json={"refresh_token": old_refresh})
    assert response.status_code == 200, response.text
    rotated = response.json()
    assert rotated["refresh_token"] != old_refresh
    assert rotated["access_token"] != tokens["access_token"]

    classes = client.get(
        "/classes",
        headers={"Authorization": f"Bearer {rotated['access_token']}"},
    )
    assert classes.status_code == 200

    reused = client.post("/auth/refresh", json={"refresh_token": old_refresh})
    assert_error(reused, 401, "invalid_refresh_token")


def test_logout_revokes_access_and_refresh(client) -> None:
    tokens = _login(client)
    access = tokens["access_token"]
    refresh = tokens["refresh_token"]
    headers = {"Authorization": f"Bearer {access}"}

    response = client.post("/auth/logout", headers=headers, json={"refresh_token": refresh})
    assert response.status_code == 204

    revoked = client.get("/classes", headers=headers)
    assert_error(revoked, 401, "token_revoked")

    reused = client.post("/auth/refresh", json={"refresh_token": refresh})
    assert_error(reused, 401, "invalid_refresh_token")


def test_refresh_requires_a_token(client) -> None:
    response = client.post("/auth/refresh", json={})
    assert_error(response, 401, "invalid_refresh_token")


def test_refresh_rejects_garbage(client) -> None:
    response = client.post("/auth/refresh", json={"refresh_token": "not-a-jwt"})
    assert_error(response, 401, "invalid_refresh_token")


def test_metrics_endpoint(client) -> None:
    client.get("/health")
    response = client.get("/metrics")
    assert response.status_code == 200
    text = response.text
    assert "http_requests_total" in text
    assert "model_loaded" in text
    assert "predictions_total" in text


def test_metrics_token_is_enforced(settings) -> None:
    protected = settings.model_copy(update={"metrics_token": "metrics-secret"})
    app = create_app(protected, model_service=FakeModelService())
    with TestClient(app) as client:
        denied = client.get("/metrics")
        assert_error(denied, 401, "invalid_metrics_token")
        allowed = client.get("/metrics", headers={"X-Metrics-Token": "metrics-secret"})
        assert allowed.status_code == 200


def test_offline_metrics_endpoint(client, auth_headers, settings) -> None:
    report = {"accuracy": 0.79, "macro_f1": 0.80, "samples": 482}
    settings.model_metrics_path.write_text(json.dumps(report), encoding="utf-8")
    response = client.get("/model/metrics", headers=auth_headers)
    assert response.status_code == 200
    assert response.json() == report


def test_offline_metrics_missing_is_404(client, auth_headers) -> None:
    response = client.get("/model/metrics", headers=auth_headers)
    assert_error(response, 404, "metrics_not_available")


def test_classes_requires_token(client) -> None:
    response = client.get("/classes")
    assert_error(response, 401, "missing_token")
    assert response.headers["www-authenticate"].startswith("Bearer")


def test_classes_rejects_invalid_token(client) -> None:
    response = client.get("/classes", headers={"Authorization": "Bearer not-a-jwt"})
    assert_error(response, 401, "invalid_token")


def test_classes_with_token(client, auth_headers) -> None:
    response = client.get("/classes", headers=auth_headers)
    assert response.status_code == 200
    assert response.json() == {
        "classes": CLASSES,
        "count": len(CLASSES),
        "model_version": "fake-arknights-1.0.0",
    }


def test_expired_token_is_401(client, settings) -> None:
    now = datetime.now(UTC)
    expired = jwt.encode(
        {
            "sub": settings.auth_username,
            "uid": 1,
            "iss": settings.jwt_issuer,
            "iat": now - timedelta(hours=2),
            "exp": now - timedelta(hours=1),
            "jti": "expired-test-token",
            "type": "access",
        },
        settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
    )
    response = client.get("/classes", headers={"Authorization": f"Bearer {expired}"})
    assert_error(response, 401, "token_expired")


def test_predict_multipart_default_top_k(client, auth_headers, image_bytes) -> None:
    response = client.post(
        "/predict",
        headers=auth_headers,
        files={"file": ("operator.png", image_bytes, "image/png")},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["predicted_label"] == "feline"
    assert body["confidence"] == pytest.approx(0.65)
    assert body["model_version"] == "fake-arknights-1.0.0"
    assert body["inference_backend"] == "fake-onnx"
    assert body["elapsed_ms"] >= 0
    assert len(body["top_k"]) == 3
    assert [item["label"] for item in body["top_k"]] == ["feline", "canine", "liberi"]
    assert body["detected_tags"][0]["tag"] == "cat_ears"
    assert body["markers"][0]["tag"] == "cat_ears"


def test_predict_top_k_from_query(client, auth_headers, image_bytes) -> None:
    response = client.post(
        "/predict?top_k=2",
        headers=auth_headers,
        files={"file": ("operator.png", image_bytes, "image/png")},
    )
    assert response.status_code == 200
    assert len(response.json()["top_k"]) == 2


def test_predict_top_k_from_form(client, auth_headers, image_bytes) -> None:
    response = client.post(
        "/predict",
        headers=auth_headers,
        data={"top_k": "3"},
        files={"file": ("operator.png", image_bytes, "image/png")},
    )
    assert response.status_code == 200
    assert len(response.json()["top_k"]) == 3


def test_predict_raw_image_body(client, auth_headers, image_bytes) -> None:
    response = client.post(
        "/predict?top_k=1",
        headers={**auth_headers, "Content-Type": "image/png"},
        content=image_bytes,
    )
    assert response.status_code == 200
    assert len(response.json()["top_k"]) == 1


@pytest.mark.parametrize("top_k", ["0", "18", "-1", "abc", "1.5", "  "])
def test_invalid_top_k_is_422(client, auth_headers, image_bytes, top_k) -> None:
    response = client.post(
        "/predict",
        headers=auth_headers,
        data={"top_k": top_k},
        files={"file": ("operator.png", image_bytes, "image/png")},
    )
    error = assert_error(response, 422, "invalid_top_k")
    assert error["details"]["min"] == 1
    assert error["details"]["max"] == len(CLASSES)


def test_empty_file_is_400(client, auth_headers) -> None:
    response = client.post(
        "/predict",
        headers=auth_headers,
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert_error(response, 400, "empty_file")


def test_corrupt_file_is_400(client, auth_headers) -> None:
    response = client.post(
        "/predict",
        headers=auth_headers,
        files={"file": ("broken.png", b"this is not an image", "image/png")},
    )
    assert_error(response, 400, "invalid_image")


def test_missing_file_is_400(client, auth_headers, image_bytes) -> None:
    response = client.post(
        "/predict",
        headers=auth_headers,
        files={"other": ("operator.png", image_bytes, "image/png")},
    )
    assert_error(response, 400, "missing_input")


def test_file_too_large_is_413(client, auth_headers, settings) -> None:
    too_large = b"x" * (settings.max_file_size_bytes + 1)
    response = client.post(
        "/predict",
        headers=auth_headers,
        files={"file": ("huge.png", too_large, "image/png")},
    )
    error = assert_error(response, 413, "file_too_large")
    assert error["details"]["max_bytes"] == settings.max_file_size_bytes


def test_file_above_parser_allowance_reports_real_limit(client, auth_headers, settings) -> None:
    too_large = b"x" * (settings.max_file_size_bytes + 1024 * 1024 + 1)
    response = client.post(
        "/predict",
        headers=auth_headers,
        files={"file": ("huge.png", too_large, "image/png")},
    )
    error = assert_error(response, 413, "file_too_large")
    assert error["details"]["max_bytes"] == settings.max_file_size_bytes


def test_unsupported_content_type_is_400(client, auth_headers) -> None:
    response = client.post(
        "/predict",
        headers={**auth_headers, "Content-Type": "text/plain"},
        content=b"hello",
    )
    assert_error(response, 400, "unsupported_content_type")


def test_predict_requires_token(client, image_bytes) -> None:
    response = client.post(
        "/predict",
        files={"file": ("operator.png", image_bytes, "image/png")},
    )
    assert_error(response, 401, "missing_token")


def test_model_not_loaded_is_503(settings) -> None:
    degraded_settings = settings.model_copy(update={"log_level": "WARNING"})
    app = create_app(degraded_settings, model_service=FakeModelService(loaded=False))
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "degraded", "model_loaded": False}

        token_response = client.post(
            "/auth/token",
            data={"username": "tester", "password": "secret-password"},
        )
        assert token_response.status_code == 200
        headers = {"Authorization": f"Bearer {token_response.json()['access_token']}"}

        assert_error(client.get("/classes", headers=headers), 503, "model_not_loaded")
        assert_error(
            client.post(
                "/predict",
                headers=headers,
                files={"file": ("operator.png", make_image(), "image/png")},
            ),
            503,
            "model_not_loaded",
        )


def test_predict_rate_limit_is_429(settings, image_bytes) -> None:
    limited = settings.model_copy(update={"rate_limit_per_minute": 1})
    app = create_app(limited, model_service=FakeModelService())
    with TestClient(app) as client:
        token_response = client.post(
            "/auth/token",
            data={"username": "tester", "password": "secret-password"},
        )
        headers = {"Authorization": f"Bearer {token_response.json()['access_token']}"}
        files = {"file": ("operator.png", image_bytes, "image/png")}

        first = client.post("/predict", headers=headers, files=files)
        assert first.status_code == 200
        second = client.post("/predict", headers=headers, files=files)
        error = assert_error(second, 429, "rate_limited")
        assert int(second.headers["retry-after"]) >= 1
        assert error["details"]["limit_per_minute"] == 1


def test_auth_rate_limit_is_429(settings) -> None:
    limited = settings.model_copy(update={"auth_rate_limit_per_minute": 1})
    app = create_app(limited, model_service=FakeModelService())
    with TestClient(app) as client:
        first = client.post(
            "/auth/token",
            data={"username": "tester", "password": "secret-password"},
        )
        assert first.status_code == 200
        second = client.post(
            "/auth/token",
            data={"username": "tester", "password": "secret-password"},
        )
        assert_error(second, 429, "rate_limited")
        assert int(second.headers["retry-after"]) >= 1


def test_request_id_is_echoed_and_used_in_errors(client) -> None:
    response = client.get("/health", headers={"X-Request-ID": "trace-42"})
    assert response.headers["x-request-id"] == "trace-42"

    response = client.get("/classes", headers={"X-Request-ID": "trace-43"})
    error = assert_error(response, 401, "missing_token")
    assert response.headers["x-request-id"] == "trace-43"
    assert error["request_id"] == "trace-43"


def test_unknown_endpoint_uses_same_error_envelope(client) -> None:
    response = client.get("/does-not-exist")
    assert_error(response, 404, "not_found")


def test_security_headers_are_present(client) -> None:
    response = client.get("/health")
    assert response.headers["x-content-type-options"] == "nosniff"
