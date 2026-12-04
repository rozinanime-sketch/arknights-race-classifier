"""Preprocessing must match the training pipeline exactly."""

from __future__ import annotations

import numpy as np
import pytest

from app.preprocessing import InvalidImageError, preprocess_image
from tests.helpers import make_image


def test_preprocess_returns_bgr_float32_in_255_range() -> None:
    result = preprocess_image(make_image(size=(300, 150), color=(255, 0, 0)))
    assert result.shape == (448, 448, 3)
    assert result.dtype == np.float32
    assert float(result.min()) >= 0.0
    assert float(result.max()) <= 255.0
    # Center pixel was red in RGB (255, 0, 0) -> blue-last in BGR (0, 0, 255)
    center = result[224, 224]
    assert center[2] > center[0]
    # Top letterbox padding must be white (255, 255, 255)
    assert np.allclose(result[0, 0], [255.0, 255.0, 255.0])


def test_empty_image_is_rejected() -> None:
    with pytest.raises(InvalidImageError):
        preprocess_image(b"")


def test_corrupt_image_is_rejected() -> None:
    with pytest.raises(InvalidImageError):
        preprocess_image(b"not an image")


def test_pixel_limit_is_enforced() -> None:
    with pytest.raises(InvalidImageError, match="too large"):
        preprocess_image(make_image(size=(100, 100)), max_pixels=1_000)
