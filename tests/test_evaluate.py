"""Tests for the accuracy-inflation measurement.

The delta is this project's headline claim, so these tests construct cases where the
correct answer is known by construction rather than checking that the code runs.
"""

from __future__ import annotations

import numpy as np
import pytest

from leakaudit.detect import AuditResult
from leakaudit.evaluate import measure_inflation, wilson_interval
from leakaudit.imageset import ImageSet


def _arrays(n: int) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 255, (n, 8, 8, 3), dtype=np.uint8)


def _result_flagging(contaminated: list[int], n_test: int = 100) -> AuditResult:
    """An AuditResult that flags exactly ``contaminated`` with perfect similarity."""
    return AuditResult(
        query_set=ImageSet.from_arrays(_arrays(n_test), "test"),
        reference_set=ImageSet.from_arrays(_arrays(n_test), "train"),
        query_indices=np.array(contaminated, dtype=np.int64),
        reference_indices=np.array(contaminated, dtype=np.int64),
        hamming=np.zeros(len(contaminated), dtype=np.int16),
        cosine=np.ones(len(contaminated), dtype=np.float32),
        config={"top_k": 5},
    )


def test_wilson_interval_brackets_the_estimate():
    low, high = wilson_interval(50, 100)
    assert low < 0.5 < high
    assert 0.0 <= low and high <= 1.0


def test_wilson_interval_stays_in_range_at_the_extremes():
    assert wilson_interval(0, 30)[0] == 0.0
    assert wilson_interval(30, 30)[1] == pytest.approx(1.0)
    assert wilson_interval(0, 30)[1] < 0.2   # still an interval, not a point
    assert wilson_interval(30, 30)[0] > 0.8
    assert np.isnan(wilson_interval(0, 0)[0])


def test_wilson_interval_narrows_with_more_data():
    small = wilson_interval(5, 10)
    large = wilson_interval(500, 1000)
    assert (large[1] - large[0]) < (small[1] - small[0])


def test_known_inflation_is_recovered_exactly():
    """20 contaminated samples all correct, 80 clean samples 50% correct.

    Reported = (20 + 40) / 100 = 60%. Corrected = 40 / 80 = 50%. Delta = -10 points.
    """
    n = 100
    contaminated = list(range(20))
    labels = np.zeros(n, dtype=int)
    predictions = np.zeros(n, dtype=int)
    predictions[20:60] = 1  # half the clean samples wrong

    report = measure_inflation(_result_flagging(contaminated), predictions, labels,
                               n_bootstrap=200)

    assert report.n_contaminated == 20
    assert report.n_clean == 80
    assert report.score_reported == pytest.approx(0.60)
    assert report.score_corrected == pytest.approx(0.50)
    assert report.delta == pytest.approx(-0.10)
    assert report.score_on_contaminated == pytest.approx(1.00)


def test_no_inflation_when_model_does_equally_well_on_duplicates():
    """Contamination exists but does not flatter the model; the tool must not claim it does."""
    rng = np.random.default_rng(1)
    n = 400
    labels = rng.integers(0, 5, n)
    predictions = labels.copy()
    wrong = rng.choice(n, size=n // 5, replace=False)  # errors spread uniformly
    predictions[wrong] = (predictions[wrong] + 1) % 5

    report = measure_inflation(_result_flagging(list(range(80)), n_test=n), predictions,
                               labels, n_bootstrap=500)

    assert abs(report.delta) < 0.05
    assert not report.delta_is_significant


def test_large_inflation_is_flagged_significant():
    n = 400
    labels = np.zeros(n, dtype=int)
    predictions = np.zeros(n, dtype=int)
    predictions[100:] = 1  # every clean sample wrong, every contaminated one right

    report = measure_inflation(_result_flagging(list(range(100)), n_test=n), predictions,
                               labels, n_bootstrap=500)

    assert report.delta < -0.2
    assert report.delta_is_significant
    assert report.ci_delta[1] < 0


def test_zero_contamination_leaves_score_untouched():
    n = 50
    labels = np.arange(n) % 3
    predictions = labels.copy()
    result = _result_flagging([], n_test=n)

    report = measure_inflation(result, predictions, labels, n_bootstrap=100)
    assert report.n_contaminated == 0
    assert report.delta == pytest.approx(0.0)
    assert np.isnan(report.score_on_contaminated)


def test_scores_matrix_is_argmaxed():
    n = 20
    labels = np.zeros(n, dtype=int)
    scores = np.tile(np.array([0.9, 0.1]), (n, 1))  # always predicts class 0
    report = measure_inflation(_result_flagging([0, 1], n_test=n), scores, labels,
                               n_bootstrap=50)
    assert report.score_reported == pytest.approx(1.0)


def test_misaligned_predictions_are_rejected():
    result = _result_flagging([0], n_test=10)
    with pytest.raises(ValueError, match="must both align"):
        measure_inflation(result, np.zeros(9), np.zeros(9))


def test_custom_metric_is_accepted():
    def always_half(y_true, y_pred):
        return 0.5

    report = measure_inflation(_result_flagging([0, 1]), np.zeros(100), np.zeros(100),
                               metric=always_half, n_bootstrap=50)
    assert report.score_reported == 0.5
    assert report.metric_name == "always_half"
