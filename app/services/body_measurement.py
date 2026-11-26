"""Conservative, height-scaled 2D body linear-estimation utilities."""

from __future__ import annotations

import math

from app.models.schemas import (
    BodyMeasurementResult,
    LandmarkCoordinates,
    LandmarkDetectionResponse,
    LinearMeasurement,
    ScaleMethod,
)


MIN_HEIGHT_CM = 50.0
MAX_HEIGHT_CM = 300.0
DEFAULT_MIN_VISIBILITY = 0.5

# Provisional pose-quality thresholds. They are geometric heuristics chosen to
# catch clearly unusable photos; they have NOT been validated against physical
# measurements and should be tuned with the evaluation harness.
MIN_FRONTAL_SHOULDER_TO_TORSO_RATIO = 0.5
MAX_TORSO_TILT_DEGREES = 10.0
MIN_STRAIGHT_KNEE_DEGREES = 160.0
MIN_STRAIGHT_ELBOW_DEGREES = 150.0

SHOULDER_NOTE = (
    "Distance between MediaPipe shoulder joint landmarks. It is narrower than "
    "shoulder breadth or a garment's shoulder seam width."
)
HIP_JOINT_NOTE = (
    "Distance between MediaPipe hip joint landmarks inside the pelvis. This is not "
    "hip breadth and must not be used as a hip size."
)

# name -> (first landmark, second landmark, note)
LINEAR_MEASUREMENTS: dict[str, tuple[str, str, str | None]] = {
    "shoulder_width": ("left_shoulder", "right_shoulder", SHOULDER_NOTE),
    "hip_joint_width": ("left_hip", "right_hip", HIP_JOINT_NOTE),
    "left_upper_arm_length": ("left_shoulder", "left_elbow", None),
    "right_upper_arm_length": ("right_shoulder", "right_elbow", None),
    "left_forearm_length": ("left_elbow", "left_wrist", None),
    "right_forearm_length": ("right_elbow", "right_wrist", None),
    "left_thigh_length": ("left_hip", "left_knee", None),
    "right_thigh_length": ("right_hip", "right_knee", None),
    "left_lower_leg_length": ("left_knee", "left_ankle", None),
    "right_lower_leg_length": ("right_knee", "right_ankle", None),
}
WIDTH_MEASUREMENTS = frozenset({"shoulder_width", "hip_joint_width"})
CIRCUMFERENCE_MEASUREMENTS = ("chest_circumference", "waist_circumference", "hip_circumference")

POSE_ISSUE_MESSAGES: dict[str, str] = {
    "not_frontal": "The body appears turned away from the camera; width estimates were withheld. Face the camera directly.",
    "torso_tilted": "The torso is tilted; stand upright with the phone held vertically.",
    "left_knee_bent": "The left knee appears bent; leg lengths may be foreshortened.",
    "right_knee_bent": "The right knee appears bent; leg lengths may be foreshortened.",
    "left_elbow_bent": "The left elbow appears bent; arm lengths may be foreshortened.",
    "right_elbow_bent": "The right elbow appears bent; arm lengths may be foreshortened.",
}


class InvalidHeightError(ValueError):
    """Raised for a missing, non-finite, or implausible supplied height."""


def estimate_body_measurements(
    detection: LandmarkDetectionResponse,
    height_cm: float,
    *,
    min_visibility: float = DEFAULT_MIN_VISIBILITY,
) -> BodyMeasurementResult:
    """Estimate only supported 2D linear distances from detected landmarks.

    A single image cannot recover depth or body circumferences. The supplied
    height is matched to the person's silhouette height (or, as a fallback, the
    landmark span). Cropped poses return unavailable values rather than an
    invented scale; hidden landmarks withhold only the values that use them.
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

    scale, scale_method, scale_warnings = _select_scale(detection, height_cm)
    warnings.extend(scale_warnings)
    if scale is None:
        return BodyMeasurementResult(
            measurements=_unavailable_measurements(), scale_cm_per_pixel=None, warnings=warnings
        )

    width = float(detection.frame_width_pixels)
    height = float(detection.frame_height_pixels)
    landmarks = detection.landmarks
    pose_issues = assess_pose(landmarks, width, height, min_visibility)
    warnings.extend(POSE_ISSUE_MESSAGES[issue] for issue in pose_issues)

    measurements: dict[str, LinearMeasurement] = {}
    for name, (first, second, note) in LINEAR_MEASUREMENTS.items():
        if name in WIDTH_MEASUREMENTS and "not_frontal" in pose_issues:
            measurements[name] = LinearMeasurement(
                value=None,
                status="unavailable",
                note="Withheld because the body does not appear to face the camera.",
            )
            continue
        measurements[name] = _estimate(
            first, second, note, landmarks, width, height, scale, min_visibility
        )
    measurements.update({name: _unsupported_circumference() for name in CIRCUMFERENCE_MEASUREMENTS})

    return BodyMeasurementResult(
        measurements=measurements,
        scale_cm_per_pixel=round(scale, 5),
        scale_method=scale_method,
        pose_quality_issues=pose_issues,
        warnings=warnings,
    )


def assess_pose(
    landmarks: dict[str, LandmarkCoordinates],
    frame_width: float,
    frame_height: float,
    min_visibility: float = DEFAULT_MIN_VISIBILITY,
) -> list[str]:
    """Return provisional pose-quality issue codes for a frontal measurement photo."""
    def visible(*names: str) -> bool:
        return all(_usable(landmarks.get(name), min_visibility) for name in names)

    def px(name: str) -> tuple[float, float]:
        point = landmarks[name]
        return point.x * frame_width, point.y * frame_height

    issues: list[str] = []
    if visible("left_shoulder", "right_shoulder", "left_hip", "right_hip"):
        ls, rs, lh, rh = px("left_shoulder"), px("right_shoulder"), px("left_hip"), px("right_hip")
        mid_shoulder = ((ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2)
        mid_hip = ((lh[0] + rh[0]) / 2, (lh[1] + rh[1]) / 2)
        torso_length = math.dist(mid_shoulder, mid_hip)
        if torso_length > 1:
            if math.dist(ls, rs) / torso_length < MIN_FRONTAL_SHOULDER_TO_TORSO_RATIO:
                issues.append("not_frontal")
            tilt = math.degrees(
                math.atan2(abs(mid_shoulder[0] - mid_hip[0]), abs(mid_hip[1] - mid_shoulder[1]))
            )
            if tilt > MAX_TORSO_TILT_DEGREES:
                issues.append("torso_tilted")

    for side in ("left", "right"):
        if visible(f"{side}_hip", f"{side}_knee", f"{side}_ankle"):
            angle = _joint_angle(px(f"{side}_hip"), px(f"{side}_knee"), px(f"{side}_ankle"))
            if angle is not None and angle < MIN_STRAIGHT_KNEE_DEGREES:
                issues.append(f"{side}_knee_bent")
        if visible(f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist"):
            angle = _joint_angle(px(f"{side}_shoulder"), px(f"{side}_elbow"), px(f"{side}_wrist"))
            if angle is not None and angle < MIN_STRAIGHT_ELBOW_DEGREES:
                issues.append(f"{side}_elbow_bent")
    return issues


def _validate_height(height_cm: float) -> None:
    if not isinstance(height_cm, (int, float)) or isinstance(height_cm, bool):
        raise InvalidHeightError("Height must be a numeric value in centimetres.")
    if not math.isfinite(height_cm) or not MIN_HEIGHT_CM <= height_cm <= MAX_HEIGHT_CM:
        raise InvalidHeightError(
            f"Height must be between {MIN_HEIGHT_CM:g} and {MAX_HEIGHT_CM:g} cm."
        )


def _select_scale(
    detection: LandmarkDetectionResponse, height_cm: float
) -> tuple[float | None, ScaleMethod | None, list[str]]:
    if not detection.landmarks_detected:
        return None, None, ["No usable body landmarks were detected; no linear estimates were produced."]
    if detection.frame_width_pixels is None or detection.frame_height_pixels is None:
        return None, None, ["Full-body scale could not be established from the detected pose."]
    if detection.pose_touches_frame_boundary or detection.silhouette_touches_frame_boundary:
        return None, None, ["Full-body scale could not be established because the person may be cropped."]

    if detection.stature_pixels is not None and detection.stature_pixels > 1:
        return height_cm / detection.stature_pixels, "silhouette", [
            "Scale matches your height to the silhouette from the top of the head to the feet. "
            "Shoes and voluminous hair add to that span; photograph barefoot for best results."
        ]
    if detection.pose_height_pixels is not None and detection.pose_height_pixels > 1:
        return height_cm / detection.pose_height_pixels, "landmark_span", [
            "No person silhouette was available, so the scale uses the landmark span from the "
            "eyes/nose to the feet. That span excludes the top of the head, so values are likely overestimated."
        ]
    return None, None, ["Full-body scale could not be established from the detected pose."]


def _usable(point: LandmarkCoordinates | None, min_visibility: float) -> bool:
    return point is not None and (point.visibility is None or point.visibility >= min_visibility)


def _estimate(
    first: str,
    second: str,
    note: str | None,
    landmarks: dict[str, LandmarkCoordinates],
    frame_width: float,
    frame_height: float,
    scale_cm_per_pixel: float,
    min_visibility: float,
) -> LinearMeasurement:
    first_point, second_point = landmarks.get(first), landmarks.get(second)
    if first_point is None or second_point is None:
        return LinearMeasurement(
            value=None,
            status="unavailable",
            note=f"Required landmarks '{first}' and/or '{second}' were not detected.",
        )
    hidden = [
        name for name, point in ((first, first_point), (second, second_point))
        if not _usable(point, min_visibility)
    ]
    if hidden:
        return LinearMeasurement(
            value=None,
            status="unavailable",
            note=f"Landmark(s) {', '.join(hidden)} were not clearly visible.",
        )
    pixel_distance = math.hypot(
        (first_point.x - second_point.x) * frame_width,
        (first_point.y - second_point.y) * frame_height,
    )
    return LinearMeasurement(
        value=round(pixel_distance * scale_cm_per_pixel, 1), status="estimated", note=note
    )


def _joint_angle(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
) -> float | None:
    """Angle ABC in degrees, or None when a segment has no length."""
    ab = (a[0] - b[0], a[1] - b[1])
    cb = (c[0] - b[0], c[1] - b[1])
    norm = math.hypot(*ab) * math.hypot(*cb)
    if norm == 0:
        return None
    cosine = max(-1.0, min(1.0, (ab[0] * cb[0] + ab[1] * cb[1]) / norm))
    return math.degrees(math.acos(cosine))


def _unsupported_circumference() -> LinearMeasurement:
    return LinearMeasurement(
        value=None,
        status="unsupported",
        note="A circumference cannot be reliably obtained from a single 2D photograph.",
    )


def _unavailable_measurements() -> dict[str, LinearMeasurement]:
    measurements = {
        name: LinearMeasurement(
            value=None,
            status="unavailable",
            note="A reliable full-body scale was not available.",
        )
        for name in LINEAR_MEASUREMENTS
    }
    measurements.update({name: _unsupported_circumference() for name in CIRCUMFERENCE_MEASUREMENTS})
    return measurements
