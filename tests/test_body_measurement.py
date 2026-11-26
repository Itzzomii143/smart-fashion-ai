from __future__ import annotations

import pytest

from app.models.schemas import LandmarkCoordinates, LandmarkDetectionResponse
from app.services.body_measurement import InvalidHeightError, estimate_body_measurements


def make_detection(
    *,
    cropped: bool = False,
    missing: bool = False,
    stature_pixels: float | None = None,
    overrides: dict[str, tuple[float, float]] | None = None,
    hidden: tuple[str, ...] = (),
) -> LandmarkDetectionResponse:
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
    points.update(overrides or {})
    if missing:
        points.pop("left_elbow")
    landmarks = {
        name: LandmarkCoordinates(
            x=x, y=y, z=0.0, visibility=0.1 if name in hidden else 0.9, presence=0.9
        )
        for name, (x, y) in points.items()
    }
    return LandmarkDetectionResponse(
        landmarks_detected=True,
        landmarks=landmarks,
        pose_height_pixels=800.0,
        stature_pixels=stature_pixels,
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


def test_silhouette_stature_is_preferred_scale() -> None:
    # Silhouette (head top to feet) is taller than the landmark span, so the
    # scale per pixel is smaller and values are no longer inflated.
    result = estimate_body_measurements(make_detection(stature_pixels=900.0), 180.0)

    assert result.scale_method == "silhouette"
    assert result.scale_cm_per_pixel == pytest.approx(0.2)
    assert result.measurements["shoulder_width"].value == 48.0  # 240 px * 0.2


def test_landmark_span_fallback_is_labelled_and_warned() -> None:
    result = estimate_body_measurements(make_detection(), 180.0)

    assert result.scale_method == "landmark_span"
    assert any("likely overestimated" in warning for warning in result.warnings)


def test_hip_measurement_is_labelled_as_joint_width() -> None:
    result = estimate_body_measurements(make_detection(), 180.0)

    assert "hip_width" not in result.measurements
    assert result.measurements["hip_joint_width"].status == "estimated"
    assert "not hip breadth" in result.measurements["hip_joint_width"].note


def test_hidden_landmark_withholds_only_dependent_values() -> None:
    result = estimate_body_measurements(make_detection(hidden=("left_wrist",)), 180.0)

    assert result.measurements["left_forearm_length"].value is None
    assert result.measurements["left_forearm_length"].status == "unavailable"
    assert "left_wrist" in result.measurements["left_forearm_length"].note
    assert result.measurements["left_upper_arm_length"].value is not None


def test_side_on_pose_withholds_width_measurements() -> None:
    # Shoulders and hips nearly overlap horizontally: the person is turned sideways.
    turned = {
        "left_shoulder": (0.48, 0.20), "right_shoulder": (0.52, 0.20),
        "left_hip": (0.49, 0.50), "right_hip": (0.51, 0.50),
    }
    result = estimate_body_measurements(make_detection(overrides=turned), 180.0)

    assert "not_frontal" in result.pose_quality_issues
    assert result.measurements["shoulder_width"].value is None
    assert result.measurements["hip_joint_width"].value is None
    assert result.measurements["left_thigh_length"].value is not None


def test_bent_knee_is_flagged() -> None:
    bent = {"left_knee": (0.30, 0.70)}
    result = estimate_body_measurements(make_detection(overrides=bent), 180.0)

    assert "left_knee_bent" in result.pose_quality_issues
    assert "right_knee_bent" not in result.pose_quality_issues


def test_well_posed_frontal_photo_has_no_pose_issues() -> None:
    result = estimate_body_measurements(make_detection(), 180.0)

    assert result.pose_quality_issues == []


@pytest.mark.parametrize("height", [0, 49.9, 300.1, float("nan"), "180"])
def test_invalid_height_is_rejected(height: object) -> None:
    with pytest.raises(InvalidHeightError):
        estimate_body_measurements(make_detection(), height)  # type: ignore[arg-type]
