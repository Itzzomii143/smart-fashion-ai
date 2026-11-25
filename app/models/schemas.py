"""Shared structured types. Measurement response types are added in later modules."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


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
    """Internal contract for body-landmark detection."""

    landmarks_detected: bool
    landmarks: dict[str, LandmarkCoordinates]
    pose_height_pixels: float | None = None
    frame_width_pixels: int | None = None
    frame_height_pixels: int | None = None
    pose_touches_frame_boundary: bool = False
    warnings: list[str] = Field(default_factory=list)


class LinearMeasurement(BaseModel):
    """One conservative body measurement result.

    ``confidence`` intentionally stays ``None``: this prototype has no
    calibrated accuracy model from which a confidence value could be derived.
    """

    value: float | None
    status: str
    confidence: None = None
    note: str | None = None


class BodyMeasurementResult(BaseModel):
    """Service-level result for height-scaled 2D body estimates."""

    measurements: dict[str, LinearMeasurement]
    scale_cm_per_pixel: float | None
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

