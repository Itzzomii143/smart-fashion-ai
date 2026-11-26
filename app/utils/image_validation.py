"""Image validation that keeps user uploads in memory."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


SUPPORTED_IMAGE_FORMATS = {"JPEG", "PNG"}
MAX_IMAGE_PIXELS = 40_000_000


class ImageValidationError(ValueError):
    """Raised when an upload cannot be safely processed as a supported image."""


@dataclass(frozen=True, slots=True)
class ValidatedImage:
    """A decoded BGR image plus non-blocking quality notices."""

    bgr: np.ndarray
    image_format: str
    width: int
    height: int
    warnings: tuple[str, ...]


def validate_image_upload(
    content: bytes, filename: str | None, *, max_upload_bytes: int
) -> ValidatedImage:
    """Validate JPG/JPEG/PNG bytes and decode them to a BGR array.

    The function does not write the image to disk. File suffixes are only used to
    make error messages clearer; the decoded image format is authoritative.
    """
    if not content:
        raise ImageValidationError("Image file is empty.")
    if len(content) > max_upload_bytes:
        raise ImageValidationError(
            f"Image exceeds the maximum upload size of {max_upload_bytes // (1024 * 1024)} MB."
        )

    if filename and not filename.lower().endswith((".jpg", ".jpeg", ".png")):
        raise ImageValidationError("Unsupported file format. Upload a JPG, JPEG, or PNG image.")

    try:
        with Image.open(BytesIO(content)) as source:
            image_format = source.format or ""
            if image_format.upper() not in SUPPORTED_IMAGE_FORMATS:
                raise ImageValidationError(
                    "Unsupported image format. Upload a JPG, JPEG, or PNG image."
                )
            width, height = source.size
            if width * height > MAX_IMAGE_PIXELS:
                raise ImageValidationError("Image dimensions are too large to process safely.")
            source.verify()
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError("The uploaded file is not a valid image.") from exc

    encoded = np.frombuffer(content, dtype=np.uint8)
    bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ImageValidationError("The uploaded image could not be decoded.")
    # OpenCV applies the EXIF orientation tag (phone photos), Pillow's size does
    # not. Report the dimensions of the pixels actually processed.
    height, width = int(bgr.shape[0]), int(bgr.shape[1])

    warnings: list[str] = []
    if min(width, height) < 320:
        warnings.append("Low image resolution may reduce landmark detection reliability.")
    if width / height > 3 or height / width > 3:
        warnings.append("Extreme image aspect ratio may indicate incomplete body framing.")

    return ValidatedImage(
        bgr=bgr,
        image_format=image_format.upper(),
        width=width,
        height=height,
        warnings=tuple(warnings),
    )

