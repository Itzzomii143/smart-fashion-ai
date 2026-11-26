"""Evaluate the body measurement pipeline against tape-measured ground truth.

Usage (from the ai-service folder):

    python scripts/evaluate.py data/ground_truth.csv
    python scripts/evaluate.py data/ground_truth.csv --tolerances my_tolerances.json \
        --predictions-out data/predictions.csv

The CSV format is described in data/ground_truth_template.csv and the README.
Image paths are resolved relative to the CSV file. Measurement columns must use
the API measurement names (for example ``shoulder_width``) and hold centimetres.
Empty cells mean "not measured" and are skipped.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

SERVICE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SERVICE_ROOT))

from app.config import settings  # noqa: E402
from app.evaluation.metrics import (  # noqa: E402
    DEFAULT_TOLERANCES_CM,
    MeasurementSummary,
    summarize_measurement,
)
from app.services.body_measurement import (  # noqa: E402
    CIRCUMFERENCE_MEASUREMENTS,
    LINEAR_MEASUREMENTS,
    estimate_body_measurements,
)
from app.services.landmark_detection import PoseLandmarkDetector  # noqa: E402
from app.utils.image_validation import ImageValidationError, validate_image_upload  # noqa: E402

MEASUREMENT_NAMES = (*LINEAR_MEASUREMENTS, *CIRCUMFERENCE_MEASUREMENTS)
REQUIRED_COLUMNS = ("subject_id", "image_path", "height_cm")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ground_truth_csv", type=Path)
    parser.add_argument("--tolerances", type=Path, help="JSON object of measurement name -> tolerance in cm")
    parser.add_argument("--predictions-out", type=Path, help="Optional CSV of per-subject predictions")
    args = parser.parse_args(argv)

    tolerances = dict(DEFAULT_TOLERANCES_CM)
    if args.tolerances:
        tolerances.update({k: float(v) for k, v in json.loads(args.tolerances.read_text()).items()})

    rows = _read_rows(args.ground_truth_csv)
    detector = PoseLandmarkDetector(
        model_path=settings.pose_model_path,
        min_detection_confidence=settings.min_detection_confidence,
        min_landmark_visibility=settings.min_landmark_visibility,
    )

    pairs: dict[str, list[tuple[float, float | None]]] = {name: [] for name in MEASUREMENT_NAMES}
    prediction_rows: list[dict[str, object]] = []
    failures = 0
    for row in rows:
        predictions, error = _predict(row, args.ground_truth_csv.parent, detector)
        if error:
            failures += 1
            print(f"[{row['subject_id']}] {error}", file=sys.stderr)
        prediction_rows.append({"subject_id": row["subject_id"], "error": error or "", **predictions})
        for name in MEASUREMENT_NAMES:
            truth = _parse_float(row.get(name))
            if truth is not None:
                pairs[name].append((truth, predictions.get(name)))

    summaries = [
        summarize_measurement(name, pairs[name], tolerances[name])
        for name in MEASUREMENT_NAMES
        if pairs[name]
    ]
    print(f"\nSubjects: {len(rows)}   pipeline failures (no prediction at all): {failures}\n")
    _print_table(summaries)

    if args.predictions_out:
        _write_predictions(args.predictions_out, prediction_rows)
        print(f"\nPer-subject predictions written to {args.predictions_out}")
    return 0


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"Ground-truth CSV is missing required columns: {', '.join(missing)}")
        unknown = [
            c for c in reader.fieldnames or []
            if c not in (*REQUIRED_COLUMNS, *MEASUREMENT_NAMES, "weight_kg", "sex", "notes")
        ]
        if unknown:
            print(f"Ignoring unrecognised columns: {', '.join(unknown)}", file=sys.stderr)
        return [row for row in reader if any(value.strip() for value in row.values() if value)]


def _predict(
    row: dict[str, str], base_dir: Path, detector: PoseLandmarkDetector
) -> tuple[dict[str, float | None], str | None]:
    height = _parse_float(row.get("height_cm"))
    if height is None:
        return {}, "height_cm is empty or not a number"
    image_path = (base_dir / row["image_path"]).resolve()
    try:
        image = validate_image_upload(
            image_path.read_bytes(), image_path.name, max_upload_bytes=settings.max_upload_bytes
        )
    except (OSError, ImageValidationError) as exc:
        return {}, f"image error: {exc}"
    detection = detector.detect(image.bgr)
    result = estimate_body_measurements(
        detection, height, min_visibility=settings.min_landmark_visibility
    )
    predictions = {name: m.value for name, m in result.measurements.items()}
    predictions["scale_method"] = result.scale_method  # type: ignore[assignment]
    predictions["pose_quality_issues"] = ";".join(result.pose_quality_issues)  # type: ignore[assignment]
    if result.scale_cm_per_pixel is None:
        return predictions, "no usable full-body scale (no pose, or person cropped)"
    return predictions, None


def _parse_float(value: str | None) -> float | None:
    if value is None or not value.strip():
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _fmt(value: float | None, pattern: str = "{:.2f}") -> str:
    return "-" if value is None else pattern.format(value)


def _fmt_rate(rate: float | None, ci: tuple[float, float] | None) -> str:
    if rate is None or ci is None:
        return "-"
    return f"{rate:.0%} [{ci[0]:.0%}-{ci[1]:.0%}]"


def _print_table(summaries: list[MeasurementSummary]) -> None:
    if not summaries:
        print("No ground-truth measurement columns contained values.")
        return
    header = (
        f"{'measurement':<24}{'tol cm':>7}{'n':>5}{'pred':>6}{'MAE':>8}{'bias':>8}"
        f"   {'within tol (predicted)':<24}{'within tol (all)':<20}"
    )
    print(header)
    print("-" * len(header))
    for s in summaries:
        print(
            f"{s.name:<24}{s.tolerance_cm:>7.1f}{s.n_ground_truth:>5}{s.n_predicted:>6}"
            f"{_fmt(s.mae_cm):>8}{_fmt(s.mean_bias_cm, '{:+.2f}'):>8}"
            f"   {_fmt_rate(s.within_tolerance_rate, s.within_tolerance_ci):<24}"
            f"{_fmt_rate(s.within_tolerance_rate_all, s.within_tolerance_all_ci):<20}"
        )
    print(
        "\nMAE and bias are in cm (bias = predicted - tape; positive means overestimate). "
        "Rates show Wilson 95% confidence intervals.\n"
        "Note: current outputs are joint-centre distances. Compare them only with tape "
        "measurements taken between the same anatomical points."
    )


def _write_predictions(path: Path, rows: list[dict[str, object]]) -> None:
    fields = ["subject_id", "error", "scale_method", "pose_quality_issues", *MEASUREMENT_NAMES]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
