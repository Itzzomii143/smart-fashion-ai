from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from app.services.landmark_detection import PoseLandmarkDetector, REQUIRED_LANDMARKS


class FakeLandmarker:
    def __init__(self, result: object) -> None:
        self.result = result

    def detect(self, image: object) -> object:
        return self.result


def pose_with_required_landmarks() -> list[SimpleNamespace]:
    points = [SimpleNamespace(x=0.5, y=0.5, z=-0.1, visibility=0.9, presence=0.8) for _ in range(33)]
    points[11] = SimpleNamespace(x=0.25, y=0.20, z=-0.1, visibility=0.91, presence=0.82)
    return points


def test_extracts_requested_landmarks(monkeypatch: object) -> None:
    # The MediaPipe image wrapper is replaced because this is a unit test of extraction logic.
    fake_mp = SimpleNamespace(
        ImageFormat=SimpleNamespace(SRGB="srgb"), Image=lambda **kwargs: kwargs
    )
    import sys

    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)
    result = SimpleNamespace(pose_landmarks=[pose_with_required_landmarks()])
    detector = PoseLandmarkDetector(
        model_path=__import__("pathlib").Path("unused.task"), landmarker=FakeLandmarker(result)
    )

    detection = detector.detect(np.zeros((480, 640, 3), dtype=np.uint8))

    assert detection.landmarks_detected is True
    assert set(detection.landmarks) == set(REQUIRED_LANDMARKS)
    assert detection.landmarks["left_shoulder"].x == 0.25
    assert detection.landmarks["left_shoulder"].visibility == 0.91


def test_returns_clear_warning_when_no_pose_is_found(monkeypatch: object) -> None:
    fake_mp = SimpleNamespace(
        ImageFormat=SimpleNamespace(SRGB="srgb"), Image=lambda **kwargs: kwargs
    )
    import sys

    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)
    detector = PoseLandmarkDetector(
        model_path=__import__("pathlib").Path("unused.task"),
        landmarker=FakeLandmarker(SimpleNamespace(pose_landmarks=[])),
    )

    detection = detector.detect(np.zeros((480, 640, 3), dtype=np.uint8))

    assert detection.landmarks_detected is False
    assert detection.landmarks == {}
    assert "No full-body pose" in detection.warnings[0]


def standing_pose_with_raised_arms() -> list[SimpleNamespace]:
    """A plausible upright pose (normalised coords) with both arms raised overhead."""
    def p(x: float, y: float, visibility: float = 0.95) -> SimpleNamespace:
        return SimpleNamespace(x=x, y=y, z=0.0, visibility=visibility, presence=0.95)

    points = [p(0.5, 0.15) for _ in range(33)]          # face 0-10 near y=0.15
    points[11], points[12] = p(0.42, 0.25), p(0.58, 0.25)  # shoulders
    for i in range(13, 23):                              # elbows, wrists, hands raised
        points[i] = p(0.45 if i % 2 else 0.55, 0.03)
    points[23], points[24] = p(0.45, 0.50), p(0.55, 0.50)  # hips
    points[25], points[26] = p(0.45, 0.70), p(0.55, 0.70)  # knees
    points[27], points[28] = p(0.45, 0.88), p(0.55, 0.88)  # ankles
    for i in range(29, 33):                              # heels and toes
        points[i] = p(0.45 if i % 2 else 0.55, 0.90)
    return points


def person_mask(height: int = 500, width: int = 400) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.float32)
    mask[50:461, 150:251] = 0.95   # the person: rows 50..460 inclusive
    mask[5:40, 0:30] = 0.95        # an unrelated object that must be ignored
    return mask


def detector_for(result: object, monkeypatch: object) -> PoseLandmarkDetector:
    fake_mp = SimpleNamespace(
        ImageFormat=SimpleNamespace(SRGB="srgb"), Image=lambda **kwargs: kwargs
    )
    import sys

    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)
    return PoseLandmarkDetector(
        model_path=__import__("pathlib").Path("unused.task"), landmarker=FakeLandmarker(result)
    )


def test_silhouette_gives_head_to_feet_stature(monkeypatch: object) -> None:
    result = SimpleNamespace(
        pose_landmarks=[standing_pose_with_raised_arms()], segmentation_masks=[person_mask()]
    )
    detection = detector_for(result, monkeypatch).detect(np.zeros((500, 400, 3), dtype=np.uint8))

    assert detection.stature_pixels == 411.0
    assert detection.silhouette_touches_frame_boundary is False
    # Landmark span covers face to feet only (0.15 -> 0.90), so it is shorter.
    assert detection.pose_height_pixels == pytest.approx(0.75 * 500)
    assert detection.stature_pixels > detection.pose_height_pixels


def test_raised_arms_do_not_stretch_span_or_count_as_cropped(monkeypatch: object) -> None:
    result = SimpleNamespace(pose_landmarks=[standing_pose_with_raised_arms()])
    detection = detector_for(result, monkeypatch).detect(np.zeros((500, 400, 3), dtype=np.uint8))

    assert detection.pose_touches_frame_boundary is False
    assert detection.pose_height_pixels == pytest.approx(0.75 * 500)
    assert detection.stature_pixels is None


def test_mask_not_matching_pose_is_rejected(monkeypatch: object) -> None:
    mask = np.zeros((500, 400), dtype=np.float32)
    mask[300:461, 150:251] = 0.95  # only the legs: the nose lies outside it
    result = SimpleNamespace(
        pose_landmarks=[standing_pose_with_raised_arms()], segmentation_masks=[mask]
    )
    detection = detector_for(result, monkeypatch).detect(np.zeros((500, 400, 3), dtype=np.uint8))

    assert detection.stature_pixels is None
    assert any("silhouette could not be matched" in w for w in detection.warnings)


def test_silhouette_touching_frame_edge_is_flagged(monkeypatch: object) -> None:
    mask = np.zeros((500, 400), dtype=np.float32)
    mask[0:461, 150:251] = 0.95  # head cut off by the top edge
    result = SimpleNamespace(
        pose_landmarks=[standing_pose_with_raised_arms()], segmentation_masks=[mask]
    )
    detection = detector_for(result, monkeypatch).detect(np.zeros((500, 400, 3), dtype=np.uint8))

    assert detection.silhouette_touches_frame_boundary is True


def test_hidden_landmarks_are_excluded_from_span(monkeypatch: object) -> None:
    pose = standing_pose_with_raised_arms()
    for i in range(27, 33):  # feet guessed with low visibility
        pose[i] = SimpleNamespace(x=0.5, y=0.97, z=0.0, visibility=0.1, presence=0.5)
    detection = detector_for(SimpleNamespace(pose_landmarks=[pose]), monkeypatch).detect(
        np.zeros((500, 400, 3), dtype=np.uint8)
    )

    # Span now ends at the visible knees (0.70), not the guessed feet.
    assert detection.pose_height_pixels == pytest.approx(0.55 * 500)


def test_debug_visualization_is_in_memory() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    landmarks = {
        "left_shoulder": SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=None, presence=None)
    }

    visualized = PoseLandmarkDetector.draw_landmarks(image, landmarks)

    assert visualized.shape == image.shape
    assert np.any(visualized != image)
