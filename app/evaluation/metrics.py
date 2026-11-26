"""Accuracy metrics for comparing predicted measurements with tape measurements.

The headline metric is the share of people whose prediction falls within an
explicit tolerance, reported with a Wilson 95% confidence interval. Two rates
are reported because they answer different questions:

* ``within_tolerance_rate``: among people the pipeline produced a value for.
* ``within_tolerance_rate_all``: among everyone with ground truth, counting a
  withheld value as a miss. This is the honest number for a "90% within
  tolerance" product target.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass


# PROPOSED tolerances in centimetres. They are a starting point for the product
# team to agree on, not an industry standard; override them per evaluation.
DEFAULT_TOLERANCES_CM: dict[str, float] = {
    "shoulder_width": 2.0,
    "hip_joint_width": 2.0,
    "left_upper_arm_length": 2.5,
    "right_upper_arm_length": 2.5,
    "left_forearm_length": 2.5,
    "right_forearm_length": 2.5,
    "left_thigh_length": 2.5,
    "right_thigh_length": 2.5,
    "left_lower_leg_length": 2.5,
    "right_lower_leg_length": 2.5,
    "chest_circumference": 3.0,
    "waist_circumference": 3.0,
    "hip_circumference": 3.0,
}


@dataclass(frozen=True, slots=True)
class MeasurementSummary:
    name: str
    tolerance_cm: float
    n_ground_truth: int
    n_predicted: int
    mae_cm: float | None
    mean_bias_cm: float | None
    within_tolerance_rate: float | None
    within_tolerance_ci: tuple[float, float] | None
    within_tolerance_rate_all: float | None
    within_tolerance_all_ci: tuple[float, float] | None

    @property
    def coverage(self) -> float | None:
        return self.n_predicted / self.n_ground_truth if self.n_ground_truth else None


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (well behaved near 0 and 1)."""
    if n <= 0:
        raise ValueError("n must be positive.")
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n.")
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half_width), min(1.0, centre + half_width)


def summarize_measurement(
    name: str,
    pairs: Iterable[tuple[float, float | None]],
    tolerance_cm: float,
) -> MeasurementSummary:
    """Summarise (ground_truth_cm, predicted_cm_or_None) pairs for one measurement."""
    if tolerance_cm <= 0:
        raise ValueError("tolerance_cm must be positive.")
    pairs = list(pairs)
    errors = [predicted - truth for truth, predicted in pairs if predicted is not None]
    n_truth, n_predicted = len(pairs), len(errors)
    hits = sum(1 for error in errors if abs(error) <= tolerance_cm)

    return MeasurementSummary(
        name=name,
        tolerance_cm=tolerance_cm,
        n_ground_truth=n_truth,
        n_predicted=n_predicted,
        mae_cm=sum(abs(e) for e in errors) / n_predicted if n_predicted else None,
        mean_bias_cm=sum(errors) / n_predicted if n_predicted else None,
        within_tolerance_rate=hits / n_predicted if n_predicted else None,
        within_tolerance_ci=wilson_interval(hits, n_predicted) if n_predicted else None,
        within_tolerance_rate_all=hits / n_truth if n_truth else None,
        within_tolerance_all_ci=wilson_interval(hits, n_truth) if n_truth else None,
    )
