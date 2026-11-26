from __future__ import annotations

from io import BytesIO

import numpy as np
import httpx
import pytest
from PIL import Image

from app.api.body import get_pose_detector
from app.main import app
from app.models.schemas import LandmarkCoordinates, LandmarkDetectionResponse


pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
async def client() -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as test_client:
        yield test_client


def image_bytes(image_format: str = "PNG") -> bytes:
    image = Image.new("RGB", (400, 500), "white")
    image.paste((30, 30, 30), (120, 80, 280, 420))
    buffer = BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


class FakeDetector:
    def detect(self, _: np.ndarray) -> LandmarkDetectionResponse:
        points = {
            "left_shoulder": (0.35, 0.2), "right_shoulder": (0.65, 0.2),
            "left_elbow": (0.3, 0.35), "right_elbow": (0.7, 0.35),
            "left_wrist": (0.25, 0.5), "right_wrist": (0.75, 0.5),
            "left_hip": (0.4, 0.5), "right_hip": (0.6, 0.5),
            "left_knee": (0.42, 0.7), "right_knee": (0.58, 0.7),
            "left_ankle": (0.43, 0.9), "right_ankle": (0.57, 0.9),
        }
        return LandmarkDetectionResponse(
            landmarks_detected=True,
            landmarks={
                name: LandmarkCoordinates(x=x, y=y, z=0.0)
                for name, (x, y) in points.items()
            },
            pose_height_pixels=400,
            frame_width_pixels=400,
            frame_height_pixels=500,
        )


@pytest.fixture
def fake_detector_override() -> None:
    app.dependency_overrides[get_pose_detector] = FakeDetector
    yield
    app.dependency_overrides.clear()


async def test_health_check(client: httpx.AsyncClient) -> None:
    response = await client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


async def test_body_api_returns_structured_measurements(
    client: httpx.AsyncClient, fake_detector_override: None
) -> None:
    response = await client.post(
        "/api/v1/measurements/body",
        data={"height_cm": "180", "weight_kg": "70"},
        files={"image": ("person.png", image_bytes(), "image/png")},
    )

    payload = response.json()
    assert response.status_code == 200
    assert payload["success"] is True
    assert payload["measurement_type"] == "body"
    assert payload["measurements"]["shoulder_width"]["status"] == "estimated"
    assert payload["measurements"]["chest_circumference"]["status"] == "unsupported"
    assert payload["measurements"]["shoulder_width"]["confidence"] is None
    assert "hip_joint_width" in payload["measurements"]
    assert payload["scale_method"] == "landmark_span"
    assert payload["pose_quality_issues"] == []


async def test_body_api_rejects_unsupported_image_format(
    client: httpx.AsyncClient, fake_detector_override: None
) -> None:
    response = await client.post(
        "/api/v1/measurements/body",
        data={"height_cm": "180"},
        files={"image": ("person.gif", image_bytes(), "image/gif")},
    )

    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_image_format"


async def test_body_api_rejects_invalid_height(
    client: httpx.AsyncClient, fake_detector_override: None
) -> None:
    response = await client.post(
        "/api/v1/measurements/body",
        data={"height_cm": "0"},
        files={"image": ("person.png", image_bytes(), "image/png")},
    )

    assert response.status_code == 422
    assert response.json()["success"] is False
    assert response.json()["error"]["code"] == "validation_error"


async def test_garment_api_supports_guided_measurement(client: httpx.AsyncClient) -> None:
    response = await client.post(
        "/api/v1/measurements/garment",
        data={
            "garment_category": "shirt",
            "calibration_length_cm": "10",
            "calibration_start_x": "0",
            "calibration_start_y": "0",
            "calibration_end_x": "100",
            "calibration_end_y": "0",
            "guided_measurement_lines_json": (
                '{"shoulder_width":{"start":{"x":100,"y":100},'
                '"end":{"x":300,"y":100}}}'
            ),
        },
        files={"image": ("shirt.png", image_bytes(), "image/png")},
    )

    payload = response.json()
    assert response.status_code == 200
    assert payload["measurement_type"] == "garment"
    assert payload["calibration_used"] is True
    assert payload["measurements"]["shoulder_width"]["value"] == 20.0
    assert payload["measurements"]["shoulder_width"]["status"] == "guided_estimate"


async def test_garment_api_requires_calibration_fields(client: httpx.AsyncClient) -> None:
    response = await client.post(
        "/api/v1/measurements/garment",
        data={"garment_category": "shirt"},
        files={"image": ("shirt.png", image_bytes(), "image/png")},
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
