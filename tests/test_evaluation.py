from __future__ import annotations

import pytest

from app.evaluation.metrics import summarize_measurement, wilson_interval


def test_wilson_interval_known_value() -> None:
    low, high = wilson_interval(90, 100)

    assert low == pytest.approx(0.8256, abs=1e-3)
    assert high == pytest.approx(0.9448, abs=1e-3)


def test_wilson_interval_handles_extremes() -> None:
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(10, 10)[1] == 1.0


@pytest.mark.parametrize("successes, n", [(1, 0), (-1, 5), (6, 5)])
def test_wilson_interval_rejects_invalid_counts(successes: int, n: int) -> None:
    with pytest.raises(ValueError):
        wilson_interval(successes, n)


def test_summary_counts_withheld_values_as_misses_in_all_rate() -> None:
    # (tape, predicted): errors +1, -3, +2; one prediction withheld.
    pairs = [(40.0, 41.0), (40.0, 37.0), (40.0, 42.0), (40.0, None)]
    summary = summarize_measurement("shoulder_width", pairs, tolerance_cm=2.0)

    assert summary.n_ground_truth == 4
    assert summary.n_predicted == 3
    assert summary.coverage == 0.75
    assert summary.mae_cm == pytest.approx(2.0)
    assert summary.mean_bias_cm == pytest.approx(0.0)
    assert summary.within_tolerance_rate == pytest.approx(2 / 3)
    assert summary.within_tolerance_rate_all == pytest.approx(2 / 4)


def test_summary_with_no_predictions() -> None:
    summary = summarize_measurement("chest_circumference", [(90.0, None)], tolerance_cm=3.0)

    assert summary.mae_cm is None
    assert summary.within_tolerance_rate is None
    assert summary.within_tolerance_rate_all == 0.0
