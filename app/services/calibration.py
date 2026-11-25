"""Pixel-to-centimetre calibration for flat garment photographs."""

from __future__ import annotations

from dataclasses import dataclass
import math


class CalibrationError(ValueError):
    """Raised when a known-size reference is missing or invalid."""


@dataclass(frozen=True, slots=True)
class Point:
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class LineSegment:
    """A user-selected or algorithmically detected line in image pixel coordinates."""

    start: Point
    end: Point

    @property
    def length_pixels(self) -> float:
        return math.hypot(self.end.x - self.start.x, self.end.y - self.start.y)


@dataclass(frozen=True, slots=True)
class Calibration:
    """A validated conversion based on a visible known-size reference."""

    known_length_cm: float
    reference_line: LineSegment
    cm_per_pixel: float


def calibrate_from_reference(known_length_cm: float, reference_line: LineSegment) -> Calibration:
    """Create a conversion ratio from a user-provided ruler/marker line.

    Automatic ruler recognition is intentionally not assumed. The caller may
    obtain this line from guided clicks over a ruler or a calibration marker.
    """
    if not isinstance(known_length_cm, (int, float)) or isinstance(known_length_cm, bool):
        raise CalibrationError("Calibration length must be numeric centimetres.")
    if not math.isfinite(known_length_cm) or not 0 < known_length_cm <= 500:
        raise CalibrationError("Calibration length must be greater than 0 and at most 500 cm.")
    pixel_length = reference_line.length_pixels
    if not math.isfinite(pixel_length) or pixel_length < 2:
        raise CalibrationError("Calibration reference points must be at least 2 pixels apart.")
    return Calibration(
        known_length_cm=float(known_length_cm),
        reference_line=reference_line,
        cm_per_pixel=float(known_length_cm) / pixel_length,
    )
