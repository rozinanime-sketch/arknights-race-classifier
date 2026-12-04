"""Test helpers and a fake model backend."""

from __future__ import annotations

from io import BytesIO
from typing import Any

from PIL import Image

from app.domain import ClassScore, PredictionResult, TagScore
from app.model_service import ModelNotLoadedError
from app.preprocessing import preprocess_image

CLASSES = [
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
SCORES = [
    0.02, 0.10, 0.03, 0.02, 0.02, 0.03, 0.65, 0.02, 0.02,
    0.07, 0.02, 0.03, 0.03, 0.02, 0.02, 0.02, 0.02,
]


class FakeModelService:
    def __init__(self, *, loaded: bool = True) -> None:
        self._loaded = loaded

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def classes(self) -> list[str]:
        return list(CLASSES)

    @property
    def input_size(self) -> tuple[int, int]:
        return (448, 448)

    @property
    def preprocessing_description(self) -> str:
        return "448x448 centered letterbox pad, BGR float32 [0, 255]"

    @property
    def model_version(self) -> str:
        return "fake-arknights-1.0.0"

    @property
    def backend(self) -> str:
        return "fake-onnx"

    def predict(self, image_bytes: bytes, top_k: int) -> PredictionResult:
        if not self._loaded:
            raise ModelNotLoadedError("not loaded")
        preprocess_image(image_bytes, target_size=(448, 448))
        scores = [
            ClassScore(label=label, confidence=confidence)
            for label, confidence in zip(CLASSES, SCORES, strict=True)
        ]
        scores.sort(key=lambda item: item.confidence, reverse=True)
        selected = scores[:top_k]
        return PredictionResult(
            predicted_label=selected[0].label,
            confidence=selected[0].confidence,
            top_k=selected,
            detected_tags=[
                TagScore(tag="cat_ears", score=0.92),
                TagScore(tag="tail", score=0.71),
            ],
            markers=[
                TagScore(tag="cat_ears", score=0.92),
                TagScore(tag="cat_tail", score=0.71),
            ],
        )


def make_image(
    *,
    size: tuple[int, int] = (64, 64),
    color: tuple[int, int, int] = (120, 80, 200),
    fmt: str = "PNG",
) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format=fmt)
    return buffer.getvalue()


def assert_error(response, status: int, code: str) -> dict[str, Any]:
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error"}
    error = body["error"]
    assert set(error) == {"code", "message", "status", "request_id", "details"}
    assert error["code"] == code
    assert error["status"] == status
    assert isinstance(error["message"], str) and error["message"]
    assert isinstance(error["request_id"], str) and error["request_id"]
    assert isinstance(error["details"], dict)
    return error
