"""Calibrated flat-garment measurement with a guided fallback."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from app.models.schemas import GarmentMeasurementResult, LinearMeasurement
from app.services.calibration import Calibration, LineSegment
from app.utils.image_processing import GarmentRegion, detect_flat_garment_region


class GarmentCategoryError(ValueError):
    """Raised for a garment category this prototype does not support."""


SUPPORTED_GARMENT_MEASUREMENTS = {
    "shirt": ("length", "width", "shoulder_width", "sleeve_length"),
    "trouser": ("length", "waist_width"),
}


def measure_garment(
    bgr_image: np.ndarray,
    garment_category: str,
    calibration: Calibration,
    *,
    guided_measurement_lines: Mapping[str, LineSegment] | None = None,
) -> GarmentMeasurementResult:
    """Measure flat garment dimensions after explicit pixel calibration.

    Guided lines take precedence because they let a user identify meaningful
    seams/boundaries that a generic contour cannot distinguish (for example,
    shoulder points, a sleeve seam, or a trouser waistband).
    """
    category = _normalize_category(garment_category)
    expected = SUPPORTED_GARMENT_MEASUREMENTS[category]
    guided_measurement_lines = guided_measurement_lines or {}
    invalid_names = set(guided_measurement_lines) - set(expected)
    if invalid_names:
        raise ValueError(
            f"Unsupported {category} measurement names: {', '.join(sorted(invalid_names))}."
        )

    warnings = [
        "Garment values describe the flat garment only; they are not human body measurements.",
        "Calibration must be on the same flat plane as the garment to reduce perspective error.",
    ]
    region = detect_flat_garment_region(bgr_image)
    measurements = {
        name: _unavailable_measurement("Provide guided boundary points for this dimension.")
        for name in expected
    }

    if region is not None:
        _add_conservative_auto_measurements(category, region, calibration, measurements, warnings)
    else:
        warnings.append(
            "Automatic garment boundary detection was not reliable. Use guided measurement points."
        )

    for name, line in guided_measurement_lines.items():
        if line.length_pixels < 2:
            measurements[name] = _unavailable_measurement(
                "Guided boundary points must be at least 2 pixels apart."
            )
            continue
        measurements[name] = LinearMeasurement(
            value=round(line.length_pixels * calibration.cm_per_pixel, 1),
            status="guided_estimate",
            note="Calculated from user-selected flat-garment boundary points.",
        )

    method = "guided" if guided_measurement_lines else "automatic_contour"
    if guided_measurement_lines and region is not None:
        method = "automatic_contour_with_guided_overrides"
    return GarmentMeasurementResult(
        garment_category=category,
        measurements=measurements,
        calibration_used=True,
        detection_method=method,
        warnings=warnings,
    )


def _normalize_category(category: str) -> str:
    normalized = category.strip().lower() if isinstance(category, str) else ""
    if normalized == "trousers":
        normalized = "trouser"
    if normalized not in SUPPORTED_GARMENT_MEASUREMENTS:
        raise GarmentCategoryError("Supported garment categories are: shirt and trouser.")
    return normalized


def _add_conservative_auto_measurements(
    category: str,
    region: GarmentRegion,
    calibration: Calibration,
    measurements: dict[str, LinearMeasurement],
    warnings: list[str],
) -> None:
    """Populate only dimensions defensible from an axis-aligned outer bounding box."""
    if category == "shirt":
        measurements["length"] = _automatic_measurement(region.height, calibration)
        measurements["width"] = _automatic_measurement(region.width, calibration)
        warnings.append(
            "Automatic shirt width uses the outer contour bounds and may include sleeves; guided points are preferred for tailoring use."
        )
    else:
        measurements["length"] = _automatic_measurement(region.height, calibration)
        warnings.append(
            "Automatic trouser length uses the outer contour bounds; provide guided waistband points for waist width."
        )


def _automatic_measurement(pixel_length: float, calibration: Calibration) -> LinearMeasurement:
    return LinearMeasurement(
        value=round(pixel_length * calibration.cm_per_pixel, 1),
        status="estimated",
        note="Estimated from an automatically detected outer garment contour.",
    )


def _unavailable_measurement(note: str) -> LinearMeasurement:
    return LinearMeasurement(value=None, status="unavailable", note=note)
