"""ASGI application for the Smart Fashion AI service."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api import body, garment
from app.models.schemas import ErrorDetail, ErrorResponse


app = FastAPI(
    title="Smart Fashion AI Service",
    version="0.1.0",
    description=(
        "Experimental body landmark and calibrated flat-garment measurements. "
        "Uploaded photos are processed in memory and are not stored by default."
    ),
)
app.include_router(body.router)
app.include_router(garment.router)


@app.get("/health", tags=["health"])
async def health_check() -> dict[str, str]:
    """Liveness endpoint; it does not require a MediaPipe model to be present."""
    return {"status": "ok", "service": "smart-fashion-ai"}


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
    message = exc.detail if isinstance(exc.detail, str) else "Request could not be processed."
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=ErrorDetail(code=_error_code(exc.status_code), message=message)
        ).model_dump(),
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    first_error = exc.errors()[0] if exc.errors() else {}
    field = ".".join(str(item) for item in first_error.get("loc", [])[1:])
    message = first_error.get("msg", "Invalid request data.")
    if field:
        message = f"{field}: {message}"
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content=ErrorResponse(
            error=ErrorDetail(code="validation_error", message=message)
        ).model_dump(),
    )


def _error_code(status_code: int) -> str:
    return {
        413: "upload_too_large",
        415: "unsupported_image_format",
        422: "unprocessable_request",
        503: "measurement_service_unavailable",
    }.get(status_code, "request_error")
