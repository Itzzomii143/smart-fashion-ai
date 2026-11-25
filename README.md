# Smart Fashion AI Service

Experimental Python microservice for a Smart Fashion Platform. It exposes two separate capabilities:

- **Body measurement:** MediaPipe Pose Landmarker detects body landmarks and produces conservative, height-scaled **2D linear estimates**.
- **Garment measurement:** OpenCV detects simple flat-lay garment contours and converts pixels to centimetres using an explicit calibration reference.

This is a prototype for product exploration, not a clinical, biometric, or made-to-measure tailoring system.

## Important limits

- A single 2D photo cannot reliably produce chest, waist, or hip **circumferences**. They are returned as `null` with status `unsupported`.
- Linear body values are `estimated`, use supplied height only as a rough image scale, and may be affected by perspective, pose, clothing, occlusion, and cropping.
- A pose reaching an image edge has no reliable full-body scale. Linear results are then returned as `null` with status `unavailable`.
- Automatic garment detection is limited to uncluttered flat-lay images with clear contrast from the background. Guided lines are preferred for shoulder width, sleeve length, and trouser waist width.
- Flat garment dimensions are not body dimensions.

## Project layout

```text
ai-service/
├── app/
│   ├── api/                    # FastAPI routes
│   ├── models/                 # Pydantic API contracts
│   ├── services/               # Landmark, body, garment, calibration logic
│   ├── utils/                  # Validation and OpenCV helpers
│   ├── config.py
│   └── main.py
├── models/                     # Local MediaPipe .task file (ignored by Git)
├── sample_images/              # Optional local test images
├── tests/
├── requirements.txt
└── README.md
```

## Install and run

Python **3.13** is required. The project uses MediaPipe 1.2+ because that release line publishes Windows wheels with Python 3.13 support.

PowerShell:

```powershell
cd ai-service
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Download a compatible `pose_landmarker_lite.task` model from the official [MediaPipe Pose Landmarker documentation](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker?tab=Python) and place it at:

```text
ai-service/models/pose_landmarker_lite.task
```

Or configure another local model location:

```powershell
$env:POSE_LANDMARKER_MODEL_PATH = "C:\models\pose_landmarker_lite.task"
$env:MAX_UPLOAD_BYTES = "10485760"  # Optional; default is 10 MB.
```

Start the service:

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open Swagger UI at [http://localhost:8000/docs](http://localhost:8000/docs). `GET /health` works without the pose model, while the body endpoint returns `503` until the model is available.

## API contract

All uploads are `multipart/form-data`. Supported image formats are JPG, JPEG, and PNG. The service processes uploads in memory and does not persist personal photographs by default.

### `GET /health`

Response (`200`):

```json
{"status":"ok","service":"smart-fashion-ai"}
```

### `POST /api/v1/measurements/body`

Required multipart fields:

| Field | Type | Notes |
| --- | --- | --- |
| `image` | file | Full-body JPG/JPEG/PNG image, maximum 10 MB by default. |
| `height_cm` | number | Required actual height, greater than 50 and at most 300. |
| `weight_kg` | number | Optional; accepted but not used in the current 2D method. |

Example success response:

```json
{
  "success": true,
  "measurement_type": "body",
  "unit": "cm",
  "landmarks_detected": true,
  "scale_cm_per_pixel": 0.23,
  "measurements": {
    "shoulder_width": {"value": 43.8, "status": "estimated", "confidence": null, "note": null},
    "chest_circumference": {"value": null, "status": "unsupported", "confidence": null, "note": "A circumference cannot be reliably obtained from a single 2D photograph."}
  },
  "warnings": ["All populated values are experimental 2D linear estimates..."]
}
```

Available linear keys are `shoulder_width`, `hip_width`, left/right upper arm, forearm, thigh, and lower-leg length. Missing landmarks only withhold the affected linear value when a usable full-body scale exists.

### `POST /api/v1/measurements/garment`

Required multipart fields:

| Field | Type | Notes |
| --- | --- | --- |
| `image` | file | Flat garment JPG/JPEG/PNG image. |
| `garment_category` | string | `shirt`, `trouser`, or `trousers`. |
| `calibration_length_cm` | number | Actual length of the visible ruler/marker line in cm. |
| `calibration_start_x`, `calibration_start_y` | number | First calibration point in image pixels. |
| `calibration_end_x`, `calibration_end_y` | number | Second calibration point in image pixels. |
| `guided_measurement_lines_json` | string | Optional guided dimensions as JSON. |

Guided line JSON example:

```json
{
  "shoulder_width": {
    "start": {"x": 142, "y": 215},
    "end": {"x": 666, "y": 215}
  }
}
```

Supported guided names:

- Shirt: `length`, `width`, `shoulder_width`, `sleeve_length`
- Trouser: `length`, `waist_width`

Successful values have either `estimated` (outer contour heuristic) or `guided_estimate` (user-selected points). The response identifies which method was used in `detection_method`.

### Error response

All handled errors use this structure:

```json
{
  "success": false,
  "error": {
    "code": "validation_error",
    "message": "height_cm: Input should be greater than 50"
  }
}
```

| Status | Error code | Meaning |
| --- | --- | --- |
| `413` | `upload_too_large` | Upload exceeds the configured limit. |
| `415` | `unsupported_image_format` | File is not JPG/JPEG/PNG. |
| `422` | `validation_error` or `unprocessable_request` | Missing/invalid form data, malformed image, calibration, or category. |
| `503` | `measurement_service_unavailable` | MediaPipe package or local pose model is unavailable. |

## Swagger and command-line testing

With the service running, use **Try it out** in Swagger UI:

1. Open `/docs`.
2. Select a measurement endpoint and click **Try it out**.
3. Choose a local image, complete the multipart fields, then click **Execute**.
4. Review `warnings`, `status`, and `null` values before using any result.

PowerShell body example:

```powershell
curl.exe -X POST "http://localhost:8000/api/v1/measurements/body" `
  -F "image=@C:\images\person.jpg" `
  -F "height_cm=175"
```

## Spring Boot integration

Keep the AI service base URL in Spring configuration, for example `http://localhost:8000`. Send the image and numeric values as multipart data; do not send the image as a JSON/Base64 field.

Illustrative WebClient usage:

```java
MultipartBodyBuilder form = new MultipartBodyBuilder();
form.part("image", new FileSystemResource(imagePath));
form.part("height_cm", heightCm);
form.part("weight_kg", weightKg);

BodyMeasurementResponse response = webClient.post()
    .uri("/api/v1/measurements/body")
    .contentType(MediaType.MULTIPART_FORM_DATA)
    .body(BodyInserters.fromMultipartData(form.build()))
    .retrieve()
    .bodyToMono(BodyMeasurementResponse.class)
    .block();
```

Map the returned `measurements` by key and retain the value status and warnings in the Java domain model. Treat `null`, `unavailable`, and `unsupported` as valid product outcomes—not numeric zeroes.

## Tests

Run all tests using the Python 3.13 virtual environment:

```powershell
pytest -q
```

The suite covers image validation, missing landmarks, invalid heights, calibration, garment-guidance fallback, invalid images/categories, and API response contracts. A real-photo smoke test additionally requires the local MediaPipe model and a fully visible, well-lit person image.
