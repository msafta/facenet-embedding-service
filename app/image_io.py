from __future__ import annotations

from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError


class InvalidImageError(ValueError):
    """Image bytes could not be decoded."""


def decode_image(data: bytes) -> Image.Image:
    """Decode JPEG/PNG (and friends) and apply EXIF orientation."""
    if not data:
        raise InvalidImageError("Empty image payload")
    try:
        img = Image.open(BytesIO(data))
        img.load()
    except UnidentifiedImageError as exc:
        raise InvalidImageError("Unreadable or unsupported image format") from exc
    except OSError as exc:
        raise InvalidImageError("Unreadable or unsupported image format") from exc

    img = ImageOps.exif_transpose(img)
    if img is None:
        raise InvalidImageError("Unreadable or unsupported image format")
    return img.convert("RGB")
