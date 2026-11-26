from __future__ import annotations

from io import BytesIO

import pytest
from PIL import Image

from app.utils.image_validation import ImageValidationError, validate_image_upload


def make_image_bytes(image_format: str = "PNG", size: tuple[int, int] = (640, 800)) -> bytes:
    image = Image.new("RGB", size, color="white")
    buffer = BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def test_valid_png_is_decoded_in_memory() -> None:
    result = validate_image_upload(
        make_image_bytes(), "person.png", max_upload_bytes=10 * 1024 * 1024
    )

    assert result.image_format == "PNG"
    assert result.bgr.shape == (800, 640, 3)
    assert result.warnings == ()


@pytest.mark.parametrize("filename", ["person.gif", "person.webp", "person.txt"])
def test_unsupported_filename_is_rejected(filename: str) -> None:
    with pytest.raises(ImageValidationError, match="Unsupported file format"):
        validate_image_upload(
            make_image_bytes(), filename, max_upload_bytes=10 * 1024 * 1024
        )


def test_invalid_image_bytes_are_rejected() -> None:
    with pytest.raises(ImageValidationError, match="not a valid image"):
        validate_image_upload(b"not an image", "person.jpg", max_upload_bytes=1024)


def test_phone_photo_rotation_reports_processed_dimensions() -> None:
    # Stored landscape 800x600 with EXIF "rotate 90" (Orientation=6), as phones do.
    image = Image.new("RGB", (800, 600), color="white")
    exif = Image.Exif()
    exif[0x0112] = 6
    buffer = BytesIO()
    image.save(buffer, format="JPEG", exif=exif.tobytes())

    result = validate_image_upload(buffer.getvalue(), "phone.jpg", max_upload_bytes=10 * 1024 * 1024)

    assert (result.height, result.width) == result.bgr.shape[:2]


def test_oversize_upload_is_rejected_before_decode() -> None:
    with pytest.raises(ImageValidationError, match="maximum upload size"):
        validate_image_upload(b"x" * 11, "person.jpg", max_upload_bytes=10)

