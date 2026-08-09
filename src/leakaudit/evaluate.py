"""Measure how much contamination inflates a reported score.

Detecting duplicates is only half the job, and on its own it proves nothing: a test set
can contain duplicates without those duplicates flattering the model. The claim this
project exists to support is a *causal-sounding* one -- "your number is too high" -- and
that requires evaluating an actual model twice.

    result = audit(test_set, train_set)
    report = measure_inflation(result, predictions, labels)
    print(report)

Three deliberate choices here:

**We take predictions, not a model.** Anyone can produce a prediction array from any
framework. Shipping a trainer would tie the tool to one stack and invite the objection
that the delta is an artefact of our training recipe.

**The delta gets a paired bootstrap.** The clean set is a *subset* of the full set, so
the two scores are statistically dependent. Bootstrapping them independently would give
a confidence interval that is simply wrong. Each resample is drawn once and scored both
ways, preserving the dependency.

**We report the score on the contaminated samples too.** If a model scores no better on
duplicated test images than on clean ones, then the duplicates are not inflating
anything, and this tool should say so rather than bury it. That number is the honest
check on the project's own headline.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from math import sqrt

import numpy as np

from .detect import AuditResult

Metric = Callable[[np.ndarray, np.ndarray], float]


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


METRICS: dict[str, Metric] = {"accuracy": accuracy}


def wilson_interval(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Used for contamination rate and verification precision. Preferred over the normal
    approximation because both are often small proportions on modest samples, exactly
    where the normal approximation misbehaves (and can leave the [0, 1] range).
    """
    if total == 0:
        return (float("nan"), float("nan"))
    z = 1.959963984540054 if confidence == 0.95 else _z_for(confidence)
    p = successes / total
    denominator = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denominator
    margin = z * sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def _z_for(confidence: float) -> float:
    from statistics import NormalDist

    return NormalDist().inv_cdf(1 - (1 - confidence) / 2)


@dataclass
class InflationReport:
    """The headline result: what the score was, what it should be, and how sure we are."""

    metric_name: str
    n_test: int
    n_contaminated: int
    n_clean: int

    score_reported: float
    score_corrected: float
    score_on_contaminated: float
    delta: float                       # corrected - reported; negative means inflated

    ci_reported: tuple[float, float]
    ci_corrected: tuple[float, float]
    ci_delta: tuple[float, float]
    contamination_ci: tuple[float, float]

    confidence: float
    thresholds: dict = field(default_factory=dict)
    n_bootstrap: int = 0

    @property
    def contamination_rate(self) -> float:
        return self.n_contaminated / self.n_test

    @property
    def delta_is_significant(self) -> bool:
        """True when the confidence interval for the delta excludes zero."""
        low, high = self.ci_delta
        return not (low <= 0.0 <= high)

    def as_dict(self) -> dict:
        return {
            "metric": self.metric_name,
            "n_test": self.n_test,
            "n_contaminated": self.n_contaminated,
            "n_clean": self.n_clean,
            "contamination_rate": self.contamination_rate,
            "contamination_ci": list(self.contamination_ci),
            "score_reported": self.score_reported,
            "score_corrected": self.score_corrected,
            "score_on_contaminated": self.score_on_contaminated,
            "delta": self.delta,
            "ci_reported": list(self.ci_reported),
            "ci_corrected": list(self.ci_corrected),
            "ci_delta": list(self.ci_delta),
            "delta_is_significant": self.delta_is_significant,
            "confidence": self.confidence,
            "thresholds": self.thresholds,
            "n_bootstrap": self.n_bootstrap,
        }

    def __str__(self) -> str:
        percent = 100.0
        lines = [
            f"  metric:              {self.metric_name}",
            f"  test images:         {self.n_test:,}",
            f"  contaminated:        {self.n_contaminated:,} "
            f"({self.contamination_rate * percent:.2f}%, "
            f"{self.contamination_ci[0] * percent:.2f}-"
            f"{self.contamination_ci[1] * percent:.2f}% CI)",
            "",
            f"  reported score:      {self.score_reported * percent:.2f}%  "
            f"[{self.ci_reported[0] * percent:.2f}, {self.ci_reported[1] * percent:.2f}]",
            f"  corrected score:     {self.score_corrected * percent:.2f}%  "
            f"[{self.ci_corrected[0] * percent:.2f}, {self.ci_corrected[1] * percent:.2f}]",
            f"  delta:               {self.delta * percent:+.2f} pts  "
            f"[{self.ci_delta[0] * percent:+.2f}, {self.ci_delta[1] * percent:+.2f}]",
            "",
            f"  score on contaminated subset: {self.score_on_contaminated * percent:.2f}%",
        ]
        if self.n_contaminated == 0:
            lines.append("\n  No contamination detected at these thresholds; nothing to correct.")
        elif self.delta_is_significant:
            lines.append(
                "\n  The interval for the delta excludes zero: removing the contaminated\n"
                "  samples changes the score by more than resampling noise explains."
            )
        else:
            lines.append(
                "\n  The interval for the delta includes zero. Contamination was detected,\n"
                "  but this evaluation does not show it inflating the score. Report that\n"
                "  plainly -- a null result here is still a result."
            )
        return "\n".join(lines)


def measure_inflation(
    result: AuditResult,
    predictions: np.ndarray,
    labels: np.ndarray,
    metric: str | Metric = "accuracy",
    max_hamming: int | None = 8,
    min_cosine: float | None = 0.95,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> InflationReport:
    """Score a model on the full test set and on the decontaminated test set.

    ``predictions`` may be ``(N,)`` predicted labels or ``(N, C)`` scores (argmaxed).
    Both must be aligned with the query set the audit was run on.
    """
    predictions = np.asarray(predictions)
    labels = np.asarray(labels)
    if predictions.ndim == 2:
        predictions = predictions.argmax(axis=1)

    n_test = len(result.query_set)
    if len(predictions) != n_test or len(labels) != n_test:
        raise ValueError(
            f"predictions ({len(predictions)}) and labels ({len(labels)}) must both align "
            f"with the audited query set ({n_test} images)"
        )

    metric_fn = METRICS[metric] if isinstance(metric, str) else metric
    metric_name = metric if isinstance(metric, str) else getattr(metric, "__name__", "custom")

    clean = result.clean_mask(max_hamming, min_cosine)
    n_clean = int(clean.sum())
    n_contaminated = n_test - n_clean

    score_reported = metric_fn(labels, predictions)
    score_corrected = metric_fn(labels[clean], predictions[clean]) if n_clean else float("nan")
    score_on_contaminated = (
        metric_fn(labels[~clean], predictions[~clean]) if n_contaminated else float("nan")
    )

    ci_reported, ci_corrected, ci_delta = _paired_bootstrap(
        labels, predictions, clean, metric_fn, n_bootstrap, confidence, seed
    )

    return InflationReport(
        metric_name=metric_name,
        n_test=n_test,
        n_contaminated=n_contaminated,
        n_clean=n_clean,
        score_reported=score_reported,
        score_corrected=score_corrected,
        score_on_contaminated=score_on_contaminated,
        delta=score_corrected - score_reported,
        ci_reported=ci_reported,
        ci_corrected=ci_corrected,
        ci_delta=ci_delta,
        contamination_ci=wilson_interval(n_contaminated, n_test, confidence),
        confidence=confidence,
        thresholds={"max_hamming": max_hamming, "min_cosine": min_cosine},
        n_bootstrap=n_bootstrap,
    )


def _paired_bootstrap(labels, predictions, clean, metric_fn, n_bootstrap, confidence, seed):
    """Resample test indices once per iteration and score both ways on that same resample.

    Scoring the full and clean sets on *independent* resamples would treat two dependent
    quantities as independent and produce a delta interval that is too wide.
    """
    if n_bootstrap <= 0 or clean.sum() == 0:
        nan = (float("nan"), float("nan"))
        return nan, nan, nan

    rng = np.random.default_rng(seed)
    n = len(labels)
    full_scores = np.empty(n_bootstrap)
    clean_scores = np.empty(n_bootstrap)

    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        resampled_labels = labels[idx]
        resampled_predictions = predictions[idx]
        resampled_clean = clean[idx]

        full_scores[i] = metric_fn(resampled_labels, resampled_predictions)
        clean_scores[i] = (
            metric_fn(resampled_labels[resampled_clean], resampled_predictions[resampled_clean])
            if resampled_clean.any()
            else np.nan
        )

    alpha = (1 - confidence) / 2
    percentiles = (100 * alpha, 100 * (1 - alpha))
    deltas = clean_scores - full_scores

    def interval(values):
        values = values[~np.isnan(values)]
        low, high = np.percentile(values, percentiles)
        return (float(low), float(high))

    return interval(full_scores), interval(clean_scores), interval(deltas)
