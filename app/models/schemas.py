"""Shared structured types for detection, measurement and API responses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


ScaleMethod = Literal["silhouette", "landmark_span"]


class LandmarkCoordinates(BaseModel):
    """A normalized landmark location returned by MediaPipe."""

    # MediaPipe can legitimately return values just outside the frame when a
    # person is cropped. Preserve those coordinates so the caller can reject
    # unreliable scaling instead of silently clamping them.
    x: float
    y: float
    z: float
    visibility: float | None = Field(default=None, ge=0.0, le=1.0)
    presence: float | None = Field(default=None, ge=0.0, le=1.0)


class LandmarkDetectionResponse(BaseModel):
    """Internal contract for body-landmark detection.

    ``stature_pixels`` is the person's silhouette height (top of head to the
    lowest foot pixel) when a segmentation mask is available. ``pose_height_pixels``
    is the landmark span (eyes/nose to feet), which is shorter than standing
    height and is only a fallback scale reference.
    """

    landmarks_detected: bool
    landmarks: dict[str, LandmarkCoordinates]
    pose_height_pixels: float | None = None
    stature_pixels: float | None = None
    frame_width_pixels: int | None = None
    frame_height_pixels: int | None = None
    pose_touches_frame_boundary: bool = False
    silhouette_touches_frame_boundary: bool = False
    warnings: list[str] = Field(default_factory=list)


class LinearMeasurement(BaseModel):
    """One conservative measurement result.

    ``confidence`` stays ``None`` until a model calibrated against physical
    measurements exists; the field accepts a 0-1 value so that can be added
    without a contract change.
    """

    value: float | None
    status: str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    note: str | None = None


class BodyMeasurementResult(BaseModel):
    """Service-level result for height-scaled 2D body estimates."""

    measurements: dict[str, LinearMeasurement]
    scale_cm_per_pixel: float | None
    scale_method: ScaleMethod | None = None
    pose_quality_issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class GarmentMeasurementResult(BaseModel):
    """Service-level response for calibrated flat-garment dimensions."""

    garment_category: str
    measurements: dict[str, LinearMeasurement]
    calibration_used: bool
    detection_method: str
    warnings: list[str] = Field(default_factory=list)


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    success: Literal[False] = False
    error: ErrorDetail


class BodyMeasurementResponse(BaseModel):
    success: Literal[True] = True
    measurement_type: Literal["body"] = "body"
    unit: Literal["cm"] = "cm"
    measurements: dict[str, LinearMeasurement]
    landmarks_detected: bool
    scale_cm_per_pixel: float | None
    scale_method: ScaleMethod | None = None
    pose_quality_issues: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class GarmentMeasurementResponse(BaseModel):
    success: Literal[True] = True
    measurement_type: Literal["garment"] = "garment"
    garment_category: str
    unit: Literal["cm"] = "cm"
    measurements: dict[str, LinearMeasurement]
    calibration_used: bool
    detection_method: str
    warnings: list[str] = Field(default_factory=list)
