"""HTTP boundary for body landmark detection and conservative estimates."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.models.schemas import BodyMeasurementResponse
from app.services.body_measurement import InvalidHeightError, estimate_body_measurements
from app.services.landmark_detection import PoseLandmarkDetector, PoseLandmarkerUnavailableError
from app.utils.image_validation import ImageValidationError, validate_image_upload


router = APIRouter(prefix="/api/v1/measurements", tags=["measurements"])


@lru_cache(maxsize=1)
def get_pose_detector() -> PoseLandmarkDetector:
    """Create a detector only when body measurement is requested.

    The dependency remains replaceable in tests and lets the health endpoint
    operate while a local MediaPipe model is not yet configured.
    """
    return PoseLandmarkDetector(
        model_path=settings.pose_model_path,
        min_detection_confidence=settings.min_detection_confidence,
        min_landmark_visibility=settings.min_landmark_visibility,
    )


@router.post(
    "/body",
    response_model=BodyMeasurementResponse,
    responses={413: {"description": "Upload too large"}, 415: {"description": "Unsupported image format"}},
)
async def measure_body(
    image: Annotated[UploadFile, File(description="Full-body JPG or PNG photograph")],
    height_cm: Annotated[float, Form(gt=50, le=300, description="Actual height in centimetres")],
    weight_kg: Annotated[float | None, Form(gt=0, le=500, description="Optional weight in kilograms")] = None,
    detector: PoseLandmarkDetector = Depends(get_pose_detector),
) -> BodyMeasurementResponse:
    """Return conservative 2D linear estimates; no circumference is inferred."""
    content = await image.read()
    # Decoding and pose inference are CPU-bound; run them off the event loop so
    # concurrent requests and /health are not blocked.
    try:
        validated_image = await run_in_threadpool(
            validate_image_upload,
            content,
            image.filename,
            max_upload_bytes=settings.max_upload_bytes,
        )
    except ImageValidationError as exc:
        _raise_image_error(exc)

    try:
        detection = await run_in_threadpool(detector.detect, validated_image.bgr)
        result = estimate_body_measurements(
            detection, height_cm, min_visibility=settings.min_landmark_visibility
        )
    except PoseLandmarkerUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except InvalidHeightError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    warnings = [*validated_image.warnings, *result.warnings]
    if weight_kg is not None:
        warnings.append("Weight was accepted but is not used by the current 2D measurement method.")
    return BodyMeasurementResponse(
        measurements=result.measurements,
        landmarks_detected=detection.landmarks_detected,
        scale_cm_per_pixel=result.scale_cm_per_pixel,
        scale_method=result.scale_method,
        pose_quality_issues=result.pose_quality_issues,
        warnings=warnings,
    )


def _raise_image_error(error: ImageValidationError) -> None:
    message = str(error)
    if "maximum upload size" in message:
        code = status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
    elif "Unsupported" in message:
        code = status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
    else:
        code = status.HTTP_422_UNPROCESSABLE_CONTENT
    raise HTTPException(status_code=code, detail=message)
