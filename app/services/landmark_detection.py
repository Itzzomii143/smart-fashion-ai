"""MediaPipe Pose Landmarker integration for full-body landmark detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.models.schemas import LandmarkCoordinates, LandmarkDetectionResponse


REQUIRED_LANDMARKS: dict[str, int] = {
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}


class PoseLandmarkerUnavailableError(RuntimeError):
    """Raised when the optional runtime/model needed for inference is unavailable."""


@dataclass(slots=True)
class PoseLandmarkDetector:
    """Thin, reusable wrapper around MediaPipe's Pose Landmarker image mode.

    The model is loaded once per detector instance. Injecting ``landmarker`` is
    supported for deterministic unit tests without MediaPipe or model assets.
    """

    model_path: Path
    min_detection_confidence: float = 0.5
    landmarker: Any | None = None

    def __post_init__(self) -> None:
        if self.landmarker is None:
            self.landmarker = self._create_landmarker()

    def _create_landmarker(self) -> Any:
        if not self.model_path.is_file():
            raise PoseLandmarkerUnavailableError(
                "MediaPipe pose model is missing. Set POSE_LANDMARKER_MODEL_PATH to a "
                "local Pose Landmarker .task file before enabling body measurement."
            )
        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise PoseLandmarkerUnavailableError(
                "MediaPipe is not installed. Install the service requirements with Python 3.13."
            ) from exc

        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=self.min_detection_confidence,
            min_pose_presence_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_detection_confidence,
            output_segmentation_masks=False,
        )
        return vision.PoseLandmarker.create_from_options(options)

    def detect(self, bgr_image: np.ndarray) -> LandmarkDetectionResponse:
        """Detect the required landmarks from one OpenCV BGR image."""
        if bgr_image.ndim != 3 or bgr_image.shape[2] != 3:
            raise ValueError("Expected a three-channel BGR image.")
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise PoseLandmarkerUnavailableError("MediaPipe is not installed.") from exc

        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        result = self.landmarker.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        )
        poses = getattr(result, "pose_landmarks", [])
        if not poses:
            return LandmarkDetectionResponse(
                landmarks_detected=False,
                landmarks={},
                pose_height_pixels=None,
                frame_width_pixels=int(bgr_image.shape[1]),
                frame_height_pixels=int(bgr_image.shape[0]),
                warnings=[
                    "No full-body pose was detected. Use a well-lit image with the person fully visible."
                ],
            )

        landmarks = poses[0]
        pose_height_pixels, touches_frame_boundary = _pose_height_metadata(
            landmarks, bgr_image.shape[0]
        )
        extracted: dict[str, LandmarkCoordinates] = {}
        missing: list[str] = []
        for name, index in REQUIRED_LANDMARKS.items():
            if index >= len(landmarks):
                missing.append(name)
                continue
            point = landmarks[index]
            extracted[name] = LandmarkCoordinates(
                x=float(point.x),
                y=float(point.y),
                z=float(point.z),
                visibility=_optional_float(point, "visibility"),
                presence=_optional_float(point, "presence"),
            )

        warnings: list[str] = []
        if missing:
            warnings.append(f"Some required landmarks were unavailable: {', '.join(missing)}.")
        if touches_frame_boundary:
            warnings.append(
                "The detected pose reaches the image boundary; full-body scaling may be unreliable."
            )
        return LandmarkDetectionResponse(
            landmarks_detected=bool(extracted),
            landmarks=extracted,
            pose_height_pixels=pose_height_pixels,
            frame_width_pixels=int(bgr_image.shape[1]),
            frame_height_pixels=int(bgr_image.shape[0]),
            pose_touches_frame_boundary=touches_frame_boundary,
            warnings=warnings,
        )

    @staticmethod
    def draw_landmarks(
        bgr_image: np.ndarray, landmarks: dict[str, LandmarkCoordinates]
    ) -> np.ndarray:
        """Return an in-memory debug visualization; it does not save personal images."""
        visualization = bgr_image.copy()
        height, width = visualization.shape[:2]
        for name, point in landmarks.items():
            center = (round(point.x * width), round(point.y * height))
            cv2.circle(visualization, center, 5, (0, 255, 0), -1)
            cv2.putText(
                visualization,
                name.replace("_", " "),
                (center[0] + 6, center[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
        return visualization


def _optional_float(point: Any, attribute: str) -> float | None:
    """Read MediaPipe's optional confidence-like metadata without inventing it."""
    value = getattr(point, attribute, None)
    return float(value) if value is not None else None


def _pose_height_metadata(landmarks: list[Any], image_height: int) -> tuple[float | None, bool]:
    """Calculate a coarse full-pose pixel span without treating it as a measurement.

    It is only a scale proxy. A pose that touches the image edge is deliberately
    flagged for later measurement rejection because its full span is unknowable.
    """
    y_values = [float(point.y) for point in landmarks if hasattr(point, "y")]
    if len(y_values) < 2 or image_height <= 0:
        return None, False
    min_y, max_y = min(y_values), max(y_values)
    pixel_height = (max_y - min_y) * image_height
    return (pixel_height if pixel_height > 1 else None), (min_y <= 0.02 or max_y >= 0.98)

