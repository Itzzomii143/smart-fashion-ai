"""Conservative, height-scaled 2D body linear-estimation utilities."""

from __future__ import annotations

import math

from app.models.schemas import (
    BodyMeasurementResult,
    LandmarkCoordinates,
    LandmarkDetectionResponse,
    LinearMeasurement,
)


MIN_HEIGHT_CM = 50.0
MAX_HEIGHT_CM = 300.0


class InvalidHeightError(ValueError):
    """Raised for a missing, non-finite, or implausible supplied height."""


def estimate_body_measurements(
    detection: LandmarkDetectionResponse, height_cm: float
) -> BodyMeasurementResult:
    """Estimate only supported 2D linear distances from detected landmarks.

    A single image cannot recover depth or body circumferences. The supplied
    height scales the image's full-pose span, so this function rejects cropped
    poses and returns unavailable values rather than inventing a scale.
    """
    _validate_height(height_cm)

    warnings = list(detection.warnings)
    warnings.extend(
        [
            "All populated values are experimental 2D linear estimates based on apparent image geometry and supplied height.",
            "Perspective, camera distance, pose, loose clothing, and partial occlusion can materially affect these estimates.",
            "Chest, waist, and hip circumferences cannot be reliably derived from a single 2D photograph.",
        ]
    )

    scale = _usable_scale(detection, height_cm)
    if scale is None:
        if not detection.landmarks_detected:
            warnings.append("No usable body landmarks were detected; no linear estimates were produced.")
        elif detection.pose_touches_frame_boundary:
            warnings.append("Full-body scale could not be established because the pose may be cropped.")
        else:
            warnings.append("Full-body scale could not be established from the detected pose.")
        return BodyMeasurementResult(
            measurements=_unavailable_measurements(), scale_cm_per_pixel=None, warnings=warnings
        )

    landmarks = detection.landmarks
    measurements = {
        "shoulder_width": _estimate("left_shoulder", "right_shoulder", landmarks, detection, scale),
        "hip_width": _estimate("left_hip", "right_hip", landmarks, detection, scale),
        "left_upper_arm_length": _estimate("left_shoulder", "left_elbow", landmarks, detection, scale),
        "right_upper_arm_length": _estimate("right_shoulder", "right_elbow", landmarks, detection, scale),
        "left_forearm_length": _estimate("left_elbow", "left_wrist", landmarks, detection, scale),
        "right_forearm_length": _estimate("right_elbow", "right_wrist", landmarks, detection, scale),
        "left_thigh_length": _estimate("left_hip", "left_knee", landmarks, detection, scale),
        "right_thigh_length": _estimate("right_hip", "right_knee", landmarks, detection, scale),
        "left_lower_leg_length": _estimate("left_knee", "left_ankle", landmarks, detection, scale),
        "right_lower_leg_length": _estimate("right_knee", "right_ankle", landmarks, detection, scale),
        "chest_circumference": _unsupported_circumference(),
        "waist_circumference": _unsupported_circumference(),
        "hip_circumference": _unsupported_circumference(),
    }
    return BodyMeasurementResult(
        measurements=measurements, scale_cm_per_pixel=round(scale, 5), warnings=warnings
    )


def _validate_height(height_cm: float) -> None:
    if not isinstance(height_cm, (int, float)) or isinstance(height_cm, bool):
        raise InvalidHeightError("Height must be a numeric value in centimetres.")
    if not math.isfinite(height_cm) or not MIN_HEIGHT_CM <= height_cm <= MAX_HEIGHT_CM:
        raise InvalidHeightError(
            f"Height must be between {MIN_HEIGHT_CM:g} and {MAX_HEIGHT_CM:g} cm."
        )


def _usable_scale(detection: LandmarkDetectionResponse, height_cm: float) -> float | None:
    pixel_height = detection.pose_height_pixels
    if (
        not detection.landmarks_detected
        or detection.pose_touches_frame_boundary
        or pixel_height is None
        or pixel_height <= 1
        or detection.frame_width_pixels is None
        or detection.frame_height_pixels is None
    ):
        return None
    return height_cm / pixel_height


def _estimate(
    first: str,
    second: str,
    landmarks: dict[str, LandmarkCoordinates],
    detection: LandmarkDetectionResponse,
    scale_cm_per_pixel: float,
) -> LinearMeasurement:
    first_point, second_point = landmarks.get(first), landmarks.get(second)
    if first_point is None or second_point is None:
        return LinearMeasurement(
            value=None,
            status="unavailable",
            note=f"Required landmarks '{first}' and/or '{second}' were not detected.",
        )
    pixel_distance = math.hypot(
        (first_point.x - second_point.x) * detection.frame_width_pixels,
        (first_point.y - second_point.y) * detection.frame_height_pixels,
    )
    return LinearMeasurement(value=round(pixel_distance * scale_cm_per_pixel, 1), status="estimated")


def _unsupported_circumference() -> LinearMeasurement:
    return LinearMeasurement(
        value=None,
        status="unsupported",
        note="A circumference cannot be reliably obtained from a single 2D photograph.",
    )


def _unavailable_measurements() -> dict[str, LinearMeasurement]:
    linear_names = (
        "shoulder_width",
        "hip_width",
        "left_upper_arm_length",
        "right_upper_arm_length",
        "left_forearm_length",
        "right_forearm_length",
        "left_thigh_length",
        "right_thigh_length",
        "left_lower_leg_length",
        "right_lower_leg_length",
    )
    measurements = {
        name: LinearMeasurement(
            value=None,
            status="unavailable",
            note="A reliable full-body scale was not available.",
        )
        for name in linear_names
    }
    measurements.update(
        {
            "chest_circumference": _unsupported_circumference(),
            "waist_circumference": _unsupported_circumference(),
            "hip_circumference": _unsupported_circumference(),
        }
    )
    return measurements
