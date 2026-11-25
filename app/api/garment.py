"""HTTP boundary for calibrated flat-garment measurements."""

from __future__ import annotations

import json
from typing import Annotated, Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.config import settings
from app.models.schemas import GarmentMeasurementResponse
from app.services.calibration import CalibrationError, LineSegment, Point, calibrate_from_reference
from app.services.garment_measurement import GarmentCategoryError, measure_garment
from app.utils.image_validation import ImageValidationError, validate_image_upload


router = APIRouter(prefix="/api/v1/measurements", tags=["measurements"])


@router.post(
    "/garment",
    response_model=GarmentMeasurementResponse,
    responses={413: {"description": "Upload too large"}, 415: {"description": "Unsupported image format"}},
)
async def measure_garment_endpoint(
    image: Annotated[UploadFile, File(description="Flat garment JPG or PNG photograph")],
    garment_category: Annotated[str, Form(description="shirt or trouser")],
    calibration_length_cm: Annotated[float, Form(gt=0, le=500)],
    calibration_start_x: Annotated[float, Form()],
    calibration_start_y: Annotated[float, Form()],
    calibration_end_x: Annotated[float, Form()],
    calibration_end_y: Annotated[float, Form()],
    guided_measurement_lines_json: Annotated[
        str | None,
        Form(description="Optional JSON map of measurement names to start/end pixel coordinates"),
    ] = None,
) -> GarmentMeasurementResponse:
    """Measure flat garment dimensions using an explicit known-size reference."""
    content = await image.read()
    try:
        validated_image = validate_image_upload(
            content, image.filename, max_upload_bytes=settings.max_upload_bytes
        )
    except ImageValidationError as exc:
        _raise_image_error(exc)

    try:
        calibration = calibrate_from_reference(
            calibration_length_cm,
            LineSegment(
                start=Point(calibration_start_x, calibration_start_y),
                end=Point(calibration_end_x, calibration_end_y),
            ),
        )
        guided_lines = _parse_guided_lines(guided_measurement_lines_json)
        result = measure_garment(
            validated_image.bgr,
            garment_category,
            calibration,
            guided_measurement_lines=guided_lines,
        )
    except (CalibrationError, GarmentCategoryError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    return GarmentMeasurementResponse(
        garment_category=result.garment_category,
        measurements=result.measurements,
        calibration_used=result.calibration_used,
        detection_method=result.detection_method,
        warnings=[*validated_image.warnings, *result.warnings],
    )


def _parse_guided_lines(value: str | None) -> dict[str, LineSegment]:
    if value is None or not value.strip():
        return {}
    try:
        raw_lines: Any = json.loads(value)
        if not isinstance(raw_lines, dict):
            raise ValueError("Guided measurement lines must be a JSON object.")
        result: dict[str, LineSegment] = {}
        for name, raw_line in raw_lines.items():
            start, end = raw_line["start"], raw_line["end"]
            result[str(name)] = LineSegment(
                start=Point(float(start["x"]), float(start["y"])),
                end=Point(float(end["x"]), float(end["y"])),
            )
        return result
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Guided measurement lines must be JSON like "
            '{"shoulder_width":{"start":{"x":1,"y":2},"end":{"x":3,"y":4}}}.'
        ) from exc


def _raise_image_error(error: ImageValidationError) -> None:
    message = str(error)
    if "maximum upload size" in message:
        code = status.HTTP_413_REQUEST_ENTITY_TOO_LARGE
    elif "Unsupported" in message:
        code = status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
    else:
        code = status.HTTP_422_UNPROCESSABLE_CONTENT
    raise HTTPException(status_code=code, detail=message)
