"""Tests for false-positive-budget threshold calibration.

The first version of this calibrator was silently wrong: it used a point estimate of the
per-pair false-match probability from 200,000 samples, so any probability below the
sampling floor read as exactly zero and every loose threshold "passed" the budget. It
recommended a looser threshold than the default that had already failed.

Several tests below exist specifically to make that class of failure impossible to
reintroduce -- see ``test_unresolvably_small_probability_is_not_treated_as_zero`` and
``test_recommendation_is_never_looser_than_a_failing_threshold``.
"""

from __future__ import annotations

import numpy as np
import pytest

from leakaudit.calibrate import (
    HAMMING_BITS,
    NullModel,
    build_hamming_null,
    calibrate_cosine,
    calibrate_hamming,
    expected_fp_rate,
)


def _hamming_null(counts_by_distance: dict[int, int]) -> NullModel:
    counts = np.zeros(HAMMING_BITS + 1, dtype=np.int64)
    for distance, count in counts_by_distance.items():
        counts[distance] = count
    return NullModel("hamming", counts, int(counts.sum()))


def _binomial_null(total: int, seed: int = 0) -> NullModel:
    draws = np.random.default_rng(seed).binomial(HAMMING_BITS, 0.5, total)
    return NullModel("hamming", np.bincount(draws, minlength=HAMMING_BITS + 1), total)


# -- the arithmetic --------------------------------------------------------------------

def test_expected_fp_rate_grows_with_reference_count():
    """The core insight: the same per-pair probability gets worse as the corpus grows."""
    p = 1e-5
    assert expected_fp_rate(p, 100) < expected_fp_rate(p, 10_000)
    assert expected_fp_rate(p, 50_000) > 0.35   # ~39%: the CIFAR-10 situation
    assert expected_fp_rate(0.0, 50_000) == 0.0


def test_expected_fp_rate_survives_tiny_probabilities():
    """Naive (1-p)**R underflows here; the log-space form must not."""
    rate = expected_fp_rate(1e-12, 50_000)
    assert 0.0 < rate < 1e-6
    assert np.isfinite(rate)


def test_expected_fp_rate_is_bounded():
    assert expected_fp_rate(0.5, 1_000_000) <= 1.0


# -- the bug that shipped --------------------------------------------------------------

def test_unresolvably_small_probability_is_not_treated_as_zero():
    """Zero observed hits must be read as 'p < ~4/N', never as 'p == 0'.

    This is the regression test for the original calibration bug.
    """
    null = _hamming_null({64: 200_000})       # nothing anywhere near the threshold
    point, upper = null.probability(8)

    assert point == 0.0
    assert upper > 1e-5, "an upper bound of zero from a finite sample is not credible"
    assert expected_fp_rate(upper, 50_000) > 0.1


def test_small_sample_cannot_certify_a_large_corpus():
    """With too few comparisons, the honest answer is 'no threshold qualifies'."""
    null = _hamming_null({64: 5_000})
    recommendation = calibrate_hamming(null, n_references=50_000, budget=0.01)

    assert recommendation.threshold is None
    assert "Do not use this stage" in str(recommendation)


def test_more_comparisons_can_certify_what_fewer_cannot():
    small = calibrate_hamming(_hamming_null({64: 100_000}), 50_000, budget=0.01)
    large = calibrate_hamming(_hamming_null({64: 500_000_000}), 50_000, budget=0.01)

    assert small.threshold is None
    assert large.threshold is not None


def test_recommendation_is_never_looser_than_a_failing_threshold():
    """No threshold above the chosen one may fit the budget. The old bug violated this."""
    recommendation = calibrate_hamming(_binomial_null(2_000_000), 10_000, budget=0.01)
    if recommendation.threshold is not None:
        looser = [row for row in recommendation.table if row[0] > recommendation.threshold]
        assert all(row[3] > 0.01 for row in looser)


# -- monotonicity ----------------------------------------------------------------------

def test_hamming_calibration_tightens_as_the_corpus_grows():
    null = _binomial_null(2_000_000)
    small = calibrate_hamming(null, n_references=100)
    large = calibrate_hamming(null, n_references=1_000_000)
    if small.threshold is not None and large.threshold is not None:
        assert large.threshold <= small.threshold


def test_cosine_calibration_tightens_as_the_corpus_grows():
    edges = np.linspace(-1.0, 1.0, 2001, dtype=np.float32)
    draws = np.random.default_rng(0).normal(0.3, 0.1, 2_000_000).clip(-1, 1)
    counts = np.bincount(np.searchsorted(edges, draws, side="left"), minlength=2001)[:2001]
    null = NullModel("cosine", counts, int(counts.sum()), edges)

    small = calibrate_cosine(null, n_references=100)
    large = calibrate_cosine(null, n_references=1_000_000)
    if small.threshold is not None and large.threshold is not None:
        assert large.threshold >= small.threshold


@pytest.mark.parametrize("budget", [0.001, 0.01, 0.1])
def test_looser_budget_never_yields_a_stricter_threshold(budget):
    null = _binomial_null(2_000_000, seed=2)
    strict = calibrate_hamming(null, 10_000, budget=0.0001)
    loose = calibrate_hamming(null, 10_000, budget=budget)
    if strict.threshold is not None and loose.threshold is not None:
        assert loose.threshold >= strict.threshold


# -- null construction -----------------------------------------------------------------

def test_hamming_null_counts_every_pair_except_each_querys_best():
    rng = np.random.default_rng(0)
    queries = rng.integers(0, 2**63, 200, dtype=np.uint64)
    references = rng.integers(0, 2**63, 500, dtype=np.uint64)

    null = build_hamming_null(queries, references, n_reference_sample=100)
    assert null.total == 200 * (100 - 1)    # one dropped per query, see _drop_extremes
    assert null.counts.sum() == null.total
    assert null.counts.shape == (HAMMING_BITS + 1,)

    unfiltered = build_hamming_null(queries, references, n_reference_sample=100,
                                    exclude_top=0)
    assert unfiltered.total == 200 * 100


def test_hamming_null_is_exhaustive_not_sampled():
    """Far more comparisons than the old sampler produced, for less work."""
    rng = np.random.default_rng(0)
    queries = rng.integers(0, 2**63, 2000, dtype=np.uint64)
    references = rng.integers(0, 2**63, 20_000, dtype=np.uint64)

    null = build_hamming_null(queries, references, n_reference_sample=5000)
    assert null.total == 2000 * (5000 - 1)


def test_hamming_null_is_deterministic():
    rng = np.random.default_rng(0)
    queries = rng.integers(0, 2**63, 100, dtype=np.uint64)
    references = rng.integers(0, 2**63, 400, dtype=np.uint64)

    first = build_hamming_null(queries, references, n_reference_sample=50, seed=3)
    second = build_hamming_null(queries, references, n_reference_sample=50, seed=3)
    assert np.array_equal(first.counts, second.counts)


def test_probability_is_monotonic_in_threshold():
    from itertools import pairwise

    null = _binomial_null(200_000)
    probabilities = [null.probability(t)[1] for t in range(HAMMING_BITS + 1)]
    assert all(a <= b for a, b in pairwise(probabilities))


# -- null contamination by true positives ----------------------------------------------

def test_drop_extremes_removes_each_querys_best_match():
    from leakaudit.calibrate import _drop_extremes

    scores = np.array([[10, 2, 8], [1, 9, 5]])
    kept = _drop_extremes(scores, exclude_top=1, largest=False)
    assert sorted(kept.tolist()) == [5, 8, 9, 10]          # the 2 and the 1 are gone

    kept = _drop_extremes(scores, exclude_top=1, largest=True)
    assert sorted(kept.tolist()) == [1, 2, 5, 8]           # the 10 and the 9 are gone


def test_drop_extremes_is_a_noop_when_disabled():
    from leakaudit.calibrate import _drop_extremes

    scores = np.array([[3, 1], [4, 2]])
    assert sorted(_drop_extremes(scores, 0, largest=False).tolist()) == [1, 2, 3, 4]


def test_planted_duplicates_do_not_poison_the_null():
    """Regression: true positives in the null made every threshold look unusable.

    A duplicate is by construction its query's best match, so including it in the "null"
    drags the tail out and forces absurd strictness. On the demo fixture this reported 0%
    contamination for a dataset containing 95 planted duplicates.
    """
    from leakaudit.calibrate import build_hamming_null

    rng = np.random.default_rng(0)
    references = rng.integers(0, 2**63, 2000, dtype=np.uint64)
    queries = references[:200].copy()          # 200 exact duplicates

    poisoned = build_hamming_null(queries, references, n_reference_sample=2000,
                                  exclude_top=0)
    cleaned = build_hamming_null(queries, references, n_reference_sample=2000,
                                 exclude_top=1)

    assert poisoned.counts[0] == 200, "the planted duplicates should be in the raw null"
    assert cleaned.counts[0] == 0, "excluding the top match should remove them"
    assert cleaned.probability(0)[1] < poisoned.probability(0)[1]
