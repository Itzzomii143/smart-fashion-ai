"""Application configuration with safe local defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime settings. Uploaded photographs are never persisted by default."""

    max_upload_bytes: int = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
    pose_model_path: Path = Path(
        os.getenv("POSE_LANDMARKER_MODEL_PATH", "models/pose_landmarker_heavy.task")
    )
    min_detection_confidence: float = float(
        os.getenv("POSE_MIN_DETECTION_CONFIDENCE", "0.5")
    )


settings = Settings()

