"""End-to-end integration test against the real ONNX models and Arknights examples.

Run with::

    RUN_MODEL_INTEGRATION=1 pytest -m integration
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("RUN_MODEL_INTEGRATION") != "1",
        reason="set RUN_MODEL_INTEGRATION=1 to load the real ONNX models",
    ),
]

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_real_models_end_to_end(tmp_path) -> None:
    settings = Settings(
        jwt_secret="integration-test-secret-32-bytes-long",
        auth_username="tester",
        auth_password="secret-password",
        auth_db_path=tmp_path / "auth.db",
        argon2_time_cost=1,
        argon2_memory_cost_kib=8_192,
        argon2_parallelism=1,
        rate_limit_per_minute=0,
        auth_rate_limit_per_minute=0,
        log_level="WARNING",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "model_loaded": True}

        info = client.get("/info")
        assert info.status_code == 200
        info_body = info.json()
        assert info_body["classes"] == [
            "aegir",
            "canine",
            "caprinae",
            "cautus",
            "durin",
            "elafia",
            "feline",
            "forte",
            "kuranta",
            "liberi",
            "phidia",
            "sankta",
            "sarkaz",
            "savra",
            "ursus",
            "vouivre",
            "zalak",
        ]
        assert info_body["input_size"] == [448, 448]
        assert info_body["model_loaded"] is True

        token_response = client.post(
            "/auth/token",
            data={"username": "tester", "password": "secret-password"},
        )
        assert token_response.status_code == 200
        tokens = token_response.json()
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}

        for expected, filename, required_marker in [
            ("aegir", "arknights_aegir.png", None),
            ("canine", "arknights_canine.png", None),
            ("caprinae", "arknights_caprinae.png", None),
            ("cautus", "arknights_cautus.png", "rabbit_ears"),
            ("durin", "arknights_durin.png", None),
            ("elafia", "arknights_elafia.png", None),
            ("feline", "arknights_feline.png", None),
            ("forte", "arknights_forte.png", None),
            ("kuranta", "arknights_kuranta.png", None),
            ("liberi", "arknights_liberi.png", None),
            ("phidia", "arknights_phidia.png", None),
            ("sankta", "arknights_sankta.png", "halo"),
            ("sarkaz", "arknights_sarkaz.png", None),
            ("savra", "arknights_savra.png", None),
            ("ursus", "arknights_ursus.png", None),
            ("vouivre", "arknights_vouivre.png", None),
            ("zalak", "arknights_zalak.png", None),
        ]:
            image_response = client.post(
                "/predict?top_k=4",
                headers=headers,
                files={"file": (filename, (EXAMPLES / filename).read_bytes(), "image/png")},
            )
            assert image_response.status_code == 200, image_response.text
            body = image_response.json()
            assert body["predicted_label"] == expected
            assert 0.0 <= body["confidence"] <= 1.0
            assert len(body["top_k"]) == 4
            assert body["detected_tags"]
            if required_marker is not None:
                marker_names = [m["tag"] for m in body["markers"]]
                assert required_marker in marker_names

        metrics = client.get("/model/metrics", headers=headers)
        assert metrics.status_code == 200
        metrics_body = metrics.json()
        assert len(metrics_body["classes"]) == 17
        assert metrics_body["accuracy"] > 0.65
        assert metrics_body["unseen_holdout"]["samples"] == 143

        prometheus = client.get("/metrics")
        assert prometheus.status_code == 200
        assert "predictions_total" in prometheus.text

        refreshed = client.post(
            "/auth/refresh",
            json={"refresh_token": tokens["refresh_token"]},
        )
        assert refreshed.status_code == 200
        new_headers = {"Authorization": f"Bearer {refreshed.json()['access_token']}"}
        assert client.get("/auth/me", headers=new_headers).status_code == 200

        logged_out = client.post("/auth/logout", headers=new_headers)
        assert logged_out.status_code == 204
        denied = client.get("/classes", headers=new_headers)
        assert denied.status_code == 401
        assert denied.json()["error"]["code"] == "token_revoked"
