"""MediaPipe Pose Landmarker integration for full-body landmark detection."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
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

# Landmarks used for the fallback vertical span: face (0-10), shoulders (11-12),
# hips, legs and feet (23-32). Elbows, wrists and hands (13-22) are excluded so
# raised arms cannot stretch the span beyond the person's standing height.
SPAN_LANDMARK_INDICES: tuple[int, ...] = (*range(0, 13), *range(23, 33))
HIP_LANDMARK_INDICES: tuple[int, int] = (23, 24)
NOSE_LANDMARK_INDEX = 0
FOOT_LANDMARK_INDICES: tuple[int, ...] = (27, 28, 29, 30, 31, 32)

SEGMENTATION_THRESHOLD = 0.5
FRAME_BOUNDARY_MARGIN = 0.02


class PoseLandmarkerUnavailableError(RuntimeError):
    """Raised when the optional runtime/model needed for inference is unavailable."""


@dataclass(slots=True)
class PoseLandmarkDetector:
    """Thin, reusable wrapper around MediaPipe's Pose Landmarker image mode.

    The model is loaded once per detector instance. Injecting ``landmarker`` is
    supported for deterministic unit tests without MediaPipe or model assets.
    Calls to ``detect`` are serialised with a lock because one landmarker
    instance is shared by concurrent requests.
    """

    model_path: Path
    min_detection_confidence: float = 0.5
    min_landmark_visibility: float = 0.5
    output_segmentation_masks: bool = True
    landmarker: Any | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.landmarker is None:
            self.landmarker = self._create_landmarker()

    def _create_landmarker(self) -> Any:
        if not self.model_path.is_file():
            raise PoseLandmarkerUnavailableError(
                f"MediaPipe pose model is missing at '{self.model_path}'. Set "
                "POSE_LANDMARKER_MODEL_PATH to a local Pose Landmarker .task file before "
                "enabling body measurement."
            )
        try:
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
            output_segmentation_masks=self.output_segmentation_masks,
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

        image_height, image_width = int(bgr_image.shape[0]), int(bgr_image.shape[1])
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        with self._lock:
            result = self.landmarker.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
            )
        poses = getattr(result, "pose_landmarks", None) or []
        if not poses:
            return LandmarkDetectionResponse(
                landmarks_detected=False,
                landmarks={},
                pose_height_pixels=None,
                frame_width_pixels=image_width,
                frame_height_pixels=image_height,
                warnings=[
                    "No full-body pose was detected. Use a well-lit image with the person fully visible."
                ],
            )

        landmarks = poses[0]
        warnings: list[str] = []
        pose_height_pixels, touches_frame_boundary = _pose_height_metadata(
            landmarks, image_height, self.min_landmark_visibility
        )

        stature_pixels: float | None = None
        silhouette_touches_boundary = False
        masks = getattr(result, "segmentation_masks", None) or []
        if masks:
            extent = _silhouette_vertical_extent(_mask_array(masks[0]), landmarks, image_height)
            if extent is None:
                warnings.append(
                    "The person silhouette could not be matched to the detected pose; "
                    "the scale falls back to the landmark span."
                )
            else:
                top, bottom = extent
                silhouette_touches_boundary = top <= 1 or bottom >= image_height - 2
                stature_pixels = float(bottom - top + 1)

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

        if missing:
            warnings.append(f"Some required landmarks were unavailable: {', '.join(missing)}.")
        if touches_frame_boundary or silhouette_touches_boundary:
            warnings.append(
                "The detected person reaches the image boundary; full-body scaling may be unreliable."
            )
        return LandmarkDetectionResponse(
            landmarks_detected=bool(extracted),
            landmarks=extracted,
            pose_height_pixels=pose_height_pixels,
            stature_pixels=stature_pixels,
            frame_width_pixels=image_width,
            frame_height_pixels=image_height,
            pose_touches_frame_boundary=touches_frame_boundary,
            silhouette_touches_frame_boundary=silhouette_touches_boundary,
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


def _is_visible(point: Any, min_visibility: float) -> bool:
    visibility = getattr(point, "visibility", None)
    return visibility is None or float(visibility) >= min_visibility


def _pose_height_metadata(
    landmarks: list[Any], image_height: int, min_visibility: float = 0.5
) -> tuple[float | None, bool]:
    """Return the fallback landmark span and whether the pose looks cropped.

    The span covers face-to-feet landmarks that are visible. It starts at eye or
    nose level, so it is shorter than standing height; it is only used when no
    silhouette is available. The crop check deliberately includes landmarks of
    any visibility, because MediaPipe places hidden, out-of-frame feet or heads
    near or beyond the image edge.
    """
    span_points = [landmarks[i] for i in SPAN_LANDMARK_INDICES if i < len(landmarks)]
    all_y = [float(p.y) for p in span_points if hasattr(p, "y")]
    if len(all_y) < 2 or image_height <= 0:
        return None, False
    touches_boundary = min(all_y) <= FRAME_BOUNDARY_MARGIN or max(all_y) >= 1 - FRAME_BOUNDARY_MARGIN

    visible_y = [float(p.y) for p in span_points if hasattr(p, "y") and _is_visible(p, min_visibility)]
    if len(visible_y) < 2:
        return None, touches_boundary
    pixel_height = (max(visible_y) - min(visible_y)) * image_height
    return (pixel_height if pixel_height > 1 else None), touches_boundary


def _mask_array(mask: Any) -> np.ndarray | None:
    """Convert a MediaPipe mask (or a plain array in tests) to a 2D float array."""
    array = mask.numpy_view() if hasattr(mask, "numpy_view") else mask
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 3:
        array = array[..., 0]
    return array if array.ndim == 2 and array.size else None


def _silhouette_vertical_extent(
    mask: np.ndarray | None, landmarks: list[Any], image_height: int
) -> tuple[int, int] | None:
    """Return the (top, bottom) image rows of the detected person's silhouette.

    Only the connected region under the hips is used, so other people or objects
    in the mask are ignored. The result is rejected when it does not enclose the
    nose and feet landmarks, which indicates a broken or partial mask.
    """
    if mask is None or image_height <= 0:
        return None
    binary = (mask > SEGMENTATION_THRESHOLD).astype(np.uint8)
    count, labels = cv2.connectedComponents(binary, connectivity=8)
    if count <= 1:
        return None
    mask_height, mask_width = binary.shape

    label = _label_under_hips(labels, landmarks, mask_width, mask_height)
    if label == 0:
        areas = np.bincount(labels.ravel())
        areas[0] = 0
        label = int(areas.argmax())

    rows = np.flatnonzero((labels == label).any(axis=1))
    row_scale = image_height / mask_height
    top = int(round(rows[0] * row_scale))
    bottom = int(round((rows[-1] + 1) * row_scale)) - 1

    tolerance = 0.02 * image_height
    nose_y = _landmark_row(landmarks, NOSE_LANDMARK_INDEX, image_height)
    foot_rows = [
        y for i in FOOT_LANDMARK_INDICES
        if (y := _landmark_row(landmarks, i, image_height)) is not None
    ]
    if nose_y is not None and not top - tolerance <= nose_y <= bottom + tolerance:
        return None
    if foot_rows and not top <= max(foot_rows) <= bottom + tolerance:
        return None
    if bottom - top < 2:
        return None
    return top, bottom


def _label_under_hips(labels: np.ndarray, landmarks: list[Any], width: int, height: int) -> int:
    hips = [landmarks[i] for i in HIP_LANDMARK_INDICES if i < len(landmarks)]
    if not hips:
        return 0
    x = int(np.clip(np.mean([float(p.x) for p in hips]) * width, 0, width - 1))
    y = int(np.clip(np.mean([float(p.y) for p in hips]) * height, 0, height - 1))
    return int(labels[y, x])


def _landmark_row(landmarks: list[Any], index: int, image_height: int) -> float | None:
    if index >= len(landmarks) or not hasattr(landmarks[index], "y"):
        return None
    return float(landmarks[index].y) * image_height
