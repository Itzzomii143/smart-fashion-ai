from __future__ import annotations

import numpy as np
import pytest

from app.services.calibration import CalibrationError, LineSegment, Point, calibrate_from_reference
from app.services.garment_measurement import GarmentCategoryError, measure_garment


def line(x1: float, y1: float, x2: float, y2: float) -> LineSegment:
    return LineSegment(start=Point(x1, y1), end=Point(x2, y2))


def flat_lay_image() -> np.ndarray:
    image = np.full((500, 400, 3), 255, dtype=np.uint8)
    # High-contrast, simple flat garment surrogate on a uniform background.
    image[80:420, 120:280] = (30, 30, 30)
    return image


def calibration() -> object:
    return calibrate_from_reference(10.0, line(10, 10, 110, 10))


def test_calibration_calculates_cm_per_pixel() -> None:
    result = calibration()

    assert result.cm_per_pixel == 0.1


@pytest.mark.parametrize("length, reference", [(0, line(0, 0, 10, 0)), (10, line(0, 0, 1, 0))])
def test_invalid_calibration_is_rejected(length: float, reference: LineSegment) -> None:
    with pytest.raises(CalibrationError):
        calibrate_from_reference(length, reference)


def test_shirt_uses_flat_lay_contour_for_basic_dimensions() -> None:
    result = measure_garment(flat_lay_image(), "shirt", calibration())

    assert result.calibration_used is True
    assert result.measurements["length"].status == "estimated"
    assert result.measurements["length"].value is not None
    assert result.measurements["width"].value is not None
    assert result.measurements["shoulder_width"].status == "unavailable"


def test_guided_lines_override_automatic_contour_measurements() -> None:
    result = measure_garment(
        flat_lay_image(),
        "shirt",
        calibration(),
        guided_measurement_lines={"shoulder_width": line(100, 100, 300, 100)},
    )

    assert result.detection_method == "automatic_contour_with_guided_overrides"
    assert result.measurements["shoulder_width"].value == 20.0
    assert result.measurements["shoulder_width"].status == "guided_estimate"


def test_trouser_waist_requires_guided_points() -> None:
    result = measure_garment(flat_lay_image(), "trousers", calibration())

    assert result.garment_category == "trouser"
    assert result.measurements["length"].status == "estimated"
    assert result.measurements["waist_width"].status == "unavailable"


def test_blank_image_requests_guided_fallback() -> None:
    blank = np.full((500, 400, 3), 255, dtype=np.uint8)
    result = measure_garment(blank, "shirt", calibration())

    assert result.measurements["length"].value is None
    assert any("guided measurement points" in warning.lower() for warning in result.warnings)


def test_invalid_garment_image_shape_is_rejected() -> None:
    with pytest.raises(ValueError, match="three-channel"):
        measure_garment(np.zeros((100, 100), dtype=np.uint8), "shirt", calibration())


def test_invalid_garment_category_is_rejected() -> None:
    with pytest.raises(GarmentCategoryError):
        measure_garment(flat_lay_image(), "dress", calibration())
