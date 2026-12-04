"""Image preprocessing shared identically between training and inference."""

from __future__ import annotations

import io
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MIN_DIMENSION = 1


class InvalidImageError(ValueError):
    """The uploaded bytes are empty, corrupt or not a supported image."""


def _open_validated_image(image_bytes: bytes, *, max_pixels: int) -> Image.Image:
    if not image_bytes:
        raise InvalidImageError("Empty image")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)

            with Image.open(io.BytesIO(image_bytes)) as probe:
                probe.verify()

            image = Image.open(io.BytesIO(image_bytes))
            image.load()
            source_width, source_height = image.size
            if source_width < MIN_DIMENSION or source_height < MIN_DIMENSION:
                image.close()
                raise InvalidImageError("Image has zero dimensions")
            if source_width * source_height > max_pixels:
                image.close()
                raise InvalidImageError(
                    f"Image is too large: {source_width}x{source_height} "
                    f"(maximum {max_pixels} pixels)"
                )
            return image
    except InvalidImageError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise InvalidImageError("Image is too large to decode safely") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidImageError("File is not a valid image") from exc


def preprocess_image(
    image_bytes: bytes,
    *,
    target_size: tuple[int, int] = (448, 448),
    max_pixels: int = 40_000_000,
) -> np.ndarray:
    """Convert raw image bytes into a ``float32`` BGR tensor in ``[0, 255]``.

    Matches the WD14 ConvNeXt preprocessing used during feature extraction and
    training: EXIF orientation normalization, alpha compositing onto a white
    background, centered square letterbox padding, bicubic resize to
    ``target_size``, and RGB -> BGR channel conversion.
    """
    height, width = target_size
    if height < MIN_DIMENSION or width < MIN_DIMENSION:
        raise InvalidImageError("Invalid target image size")

    image = _open_validated_image(image_bytes, max_pixels=max_pixels)
    try:
        if image.getexif().get(274, 1) != 1:
            image = ImageOps.exif_transpose(image)
        rgba = image.convert("RGBA")
        src_w, src_h = rgba.size
        max_dim = max(src_w, src_h)
        canvas = Image.new("RGBA", (max_dim, max_dim), (255, 255, 255, 255))
        canvas.paste(rgba, ((max_dim - src_w) // 2, (max_dim - src_h) // 2), rgba)
        resized = canvas.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)
        array = np.asarray(resized, dtype=np.float32)[:, :, ::-1]
    finally:
        image.close()

    if array.shape != (height, width, 3):
        raise InvalidImageError("Unexpected image shape after preprocessing")
    if not np.isfinite(array).all():
        raise InvalidImageError("Image contains invalid pixel values")

    return np.ascontiguousarray(array, dtype=np.float32)

#: Minimum side length (px) for an image to be treated as a full artwork/skin
#: rather than a square avatar icon. Icons are already face crops, so the
#: upper-head crop is only meaningful for full-size pictures.
HEAD_CROP_MIN_SIDE = 256


def make_upper_head_crop(
    image_bytes: bytes,
    *,
    max_pixels: int = 40_000_000,
) -> bytes | None:
    """Return PNG bytes of the upper-head region, or ``None`` for icon-sized input.

    Mirrors the crop used while building the training features: portraits are
    cropped to 78% of the shorter side (58% for tall full-body art), anchored to
    the top edge and centered horizontally. Ear/horn/halo cues live there, and
    the crop measurably raises macro-F1 over the full frame.
    """
    image = _open_validated_image(image_bytes, max_pixels=max_pixels)
    try:
        if image.getexif().get(274, 1) != 1:
            image = ImageOps.exif_transpose(image)
        rgb = image.convert("RGB")
        width, height = rgb.size
        if min(width, height) <= HEAD_CROP_MIN_SIDE:
            return None
        if height > width * 1.10:
            crop_side = int(min(width, height * 0.58))
        else:
            crop_side = int(min(width, height) * 0.78)
        left = max(0, (width - crop_side) // 2)
        cropped = rgb.crop((left, 0, left + crop_side, min(height, crop_side)))
        buffer = io.BytesIO()
        cropped.save(buffer, format="PNG")
        return buffer.getvalue()
    finally:
        image.close()
