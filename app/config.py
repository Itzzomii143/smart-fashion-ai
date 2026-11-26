"""Application configuration with safe local defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


# ai-service/ directory. Relative paths in settings are resolved against it so the
# service behaves the same no matter which working directory uvicorn is started from.
SERVICE_ROOT = Path(__file__).resolve().parent.parent


def _resolve_service_path(raw: str) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else SERVICE_ROOT / path


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime settings. Uploaded photographs are never persisted by default."""

    max_upload_bytes: int = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
    pose_model_path: Path = _resolve_service_path(
        os.getenv("POSE_LANDMARKER_MODEL_PATH", "models/pose_landmarker_heavy.task")
    )
    min_detection_confidence: float = float(
        os.getenv("POSE_MIN_DETECTION_CONFIDENCE", "0.5")
    )
    # Landmarks below this MediaPipe visibility are treated as hidden: values that
    # depend on them are withheld instead of being computed from a guessed position.
    min_landmark_visibility: float = float(
        os.getenv("POSE_MIN_LANDMARK_VISIBILITY", "0.5")
    )


settings = Settings()

