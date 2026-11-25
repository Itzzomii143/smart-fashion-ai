from __future__ import annotations

import pytest

from app.models.schemas import LandmarkCoordinates, LandmarkDetectionResponse
from app.services.body_measurement import InvalidHeightError, estimate_body_measurements


def make_detection(*, cropped: bool = False, missing: bool = False) -> LandmarkDetectionResponse:
    points = {
        "left_shoulder": (0.35, 0.20),
        "right_shoulder": (0.65, 0.20),
        "left_elbow": (0.30, 0.35),
        "right_elbow": (0.70, 0.35),
        "left_wrist": (0.25, 0.50),
        "right_wrist": (0.75, 0.50),
        "left_hip": (0.40, 0.50),
        "right_hip": (0.60, 0.50),
        "left_knee": (0.42, 0.70),
        "right_knee": (0.58, 0.70),
        "left_ankle": (0.43, 0.90),
        "right_ankle": (0.57, 0.90),
    }
    if missing:
        points.pop("left_elbow")
    landmarks = {
        name: LandmarkCoordinates(x=x, y=y, z=0.0, visibility=0.9, presence=0.9)
        for name, (x, y) in points.items()
    }
    return LandmarkDetectionResponse(
        landmarks_detected=True,
        landmarks=landmarks,
        pose_height_pixels=800.0,
        frame_width_pixels=800,
        frame_height_pixels=800,
        pose_touches_frame_boundary=cropped,
    )


def test_estimates_supported_linear_distances_only() -> None:
    result = estimate_body_measurements(make_detection(), 180.0)

    # 0.30 image-width = 240 pixels, at a scale of 180 / 800 cm per pixel.
    assert result.measurements["shoulder_width"].value == 54.0
    assert result.measurements["shoulder_width"].status == "estimated"
    assert result.measurements["chest_circumference"].value is None
    assert result.measurements["chest_circumference"].status == "unsupported"
    assert result.measurements["shoulder_width"].confidence is None


def test_missing_individual_landmark_only_withholds_affected_measurement() -> None:
    result = estimate_body_measurements(make_detection(missing=True), 180.0)

    assert result.measurements["left_upper_arm_length"].status == "unavailable"
    assert result.measurements["right_upper_arm_length"].value is not None


def test_cropped_pose_withholds_all_linear_estimates() -> None:
    result = estimate_body_measurements(make_detection(cropped=True), 180.0)

    assert result.scale_cm_per_pixel is None
    assert result.measurements["shoulder_width"].value is None
    assert result.measurements["shoulder_width"].status == "unavailable"
    assert result.measurements["hip_circumference"].status == "unsupported"


@pytest.mark.parametrize("height", [0, 49.9, 300.1, float("nan"), "180"])
def test_invalid_height_is_rejected(height: object) -> None:
    with pytest.raises(InvalidHeightError):
        estimate_body_measurements(make_detection(), height)  # type: ignore[arg-type]
