from __future__ import annotations

from types import SimpleNamespace

import numpy as np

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


def test_debug_visualization_is_in_memory() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    landmarks = {
        "left_shoulder": SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=None, presence=None)
    }

    visualized = PoseLandmarkDetector.draw_landmarks(image, landmarks)

    assert visualized.shape == image.shape
    assert np.any(visualized != image)
