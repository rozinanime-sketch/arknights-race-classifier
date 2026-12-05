"""Preprocessing must match the training pipeline exactly."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from app.preprocessing import (
    HEAD_CROP_MIN_SIDE,
    InvalidImageError,
    make_lower_tail_crop,
    make_upper_head_crop,
    preprocess_image,
)
from tests.helpers import make_image


def _decode(png: bytes) -> Image.Image:
    return Image.open(BytesIO(png)).convert("RGB")


def _tall_figure(size: tuple[int, int] = (400, 900)) -> bytes:
    """White canvas with a dark blob at the top and a coloured tail at the bottom."""
    image = Image.new("RGB", size, (255, 255, 255))
    draw_y0, draw_y1 = int(size[1] * 0.05), int(size[1] * 0.25)
    for y in range(draw_y0, draw_y1):
        for x in range(int(size[0] * 0.35), int(size[0] * 0.65)):
            image.putpixel((x, y), (20, 20, 20))
    for y in range(int(size[1] * 0.70), int(size[1] * 0.95)):
        for x in range(int(size[0] * 0.20), int(size[0] * 0.80)):
            image.putpixel((x, y), (200, 30, 30))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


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


# --- upper-head crop -------------------------------------------------------


def test_head_crop_returns_none_for_icon_sized_input() -> None:
    """Icons are already face crops; a further crop would only lose resolution."""
    assert make_upper_head_crop(make_image(size=(HEAD_CROP_MIN_SIDE, HEAD_CROP_MIN_SIDE))) is None


def test_head_crop_is_square_and_top_anchored_for_tall_art() -> None:
    width, height = 400, 900
    cropped = _decode(make_upper_head_crop(_tall_figure((width, height))) or b"")
    crop_w, crop_h = cropped.size
    assert crop_w == crop_h, "crop must be square"
    # Tall art uses the 58% rule measured from the shorter side (width).
    assert crop_w == int(min(width, height * 0.58))
    # Top-anchored: the first row of the crop is the first row of the source,
    # which here still holds the white margin above the figure.
    assert np.allclose(np.asarray(cropped)[0, 0], [255, 255, 255])


def test_head_crop_is_centered_horizontally_for_wide_art() -> None:
    width, height = 900, 700
    cropped = _decode(make_upper_head_crop(make_image(size=(width, height))) or b"")
    expected = int(min(width, height) * 0.78)
    assert cropped.size == (expected, expected)


def test_head_crop_rejects_corrupt_input() -> None:
    with pytest.raises(InvalidImageError):
        make_upper_head_crop(b"not an image")


# --- lower-tail crop -------------------------------------------------------


def test_tail_crop_returns_none_for_icon_sized_input() -> None:
    assert make_lower_tail_crop(make_image(size=(HEAD_CROP_MIN_SIDE, HEAD_CROP_MIN_SIDE))) is None


def test_tail_crop_drops_the_empty_top_and_keeps_the_tail() -> None:
    """The whole point of the tail view: trim white margins so the tail fills the frame."""
    cropped = _decode(make_lower_tail_crop(_tall_figure()) or b"")
    assert cropped.size[0] < 400, "lateral white margins must be trimmed"
    arr = np.asarray(cropped)
    # The red tail occupies the bottom of the source; it must dominate the crop.
    red = (arr[:, :, 0] > 150) & (arr[:, :, 1] < 90) & (arr[:, :, 2] < 90)
    assert red.mean() > 0.30, f"tail pixels cover only {red.mean():.2f} of the crop"
    # And no near-black head pixels should survive from the top of the figure.
    dark = (arr < 60).all(axis=2)
    assert dark.mean() < 0.05


def test_tail_crop_handles_fully_transparent_alpha() -> None:
    """No foreground pixels at all must fall back to a plain lower-band crop."""
    image = Image.new("RGBA", (500, 800), (0, 0, 0, 0))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    cropped = _decode(make_lower_tail_crop(buffer.getvalue()) or b"")
    assert cropped.size == (500, 800 - int(800 * 0.30))


def test_tail_crop_composites_alpha_onto_white() -> None:
    image = Image.new("RGBA", (500, 800), (0, 0, 0, 0))
    for y in range(600, 800):
        for x in range(100, 400):
            image.putpixel((x, y), (10, 120, 200, 255))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    arr = np.asarray(_decode(make_lower_tail_crop(buffer.getvalue()) or b""))
    # Transparent corners become white, not black.
    assert np.allclose(arr[0, 0], [255, 255, 255])


def test_tail_crop_rejects_corrupt_input() -> None:
    with pytest.raises(InvalidImageError):
        make_lower_tail_crop(b"not an image")
