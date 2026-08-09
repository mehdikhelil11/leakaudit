"""Deriving thresholds from a measured false-positive budget instead of taste.

The CIFAR-10 audit that motivated this module reported 3.87% contamination at the
default ``hamming <= 8`` and looked like a pass against the ~3.2% published figure. It
was not a pass: 292 of the 387 flagged images came from the hash stage alone, and
inspection showed those were mostly nonsense -- a plane matched to a bird, a car to a
sheep. The aggregate agreed with the literature by coincidence.

The mechanism is a multiple-comparisons problem, and it is entirely predictable. Let
``p`` be the chance that two *unrelated* images fall within the threshold. Each test
image is compared against every one of ``R`` reference images, so its chance of picking
up at least one false match is::

    1 - (1 - p)^R

With R = 50,000, a per-pair false-match probability of just 1e-5 puts ~39% of test
images at risk. A 64-bit perceptual hash of a 32x32 image does not carry enough
information to keep ``p`` below that at a distance of 8.

**Why this module uses upper bounds rather than point estimates.** The first version of
it sampled 200,000 random pairs and used the observed frequency directly. That is
broken: 200,000 samples cannot resolve a probability below ~5e-6, so every threshold
whose true ``p`` was small-but-not-tiny reported exactly zero, predicted a 0% false
positive rate, and passed the budget. It recommended a *looser* threshold than the
default that had already failed -- a sampling artifact dressed up as a measurement,
which is the exact failure this project exists to catch.

Two changes fix it:

1. Null distances come from an exhaustive cross-product against a random subsample of
   the reference set, not from sampled pairs, giving orders of magnitude more
   comparisons for the same work.
2. Thresholds are chosen using the **upper confidence bound** on ``p``, so "we observed
   no false matches" is correctly read as "``p`` is below roughly 4/N" rather than
   "``p`` is zero". When the sample cannot certify the budget, the honest answer is that
   no threshold qualifies -- and this module returns exactly that.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .evaluate import wilson_interval
from .hashing import _popcount

HAMMING_BITS = 64
COSINE_BINS = 2001  # similarity resolution of 0.001 over [-1, 1]


@dataclass
class NullModel:
    """Empirical distribution of scores between unrelated images.

    Stored as counts rather than raw values: an exhaustive cross-product is far too
    large to keep, but its histogram is tiny and answers every question we have.
    """

    kind: str                  # "hamming" or "cosine"
    counts: np.ndarray
    total: int
    edges: np.ndarray | None = None   # cosine only

    def probability(self, threshold, confidence: float = 0.95) -> tuple[float, float]:
        """``(point estimate, upper bound)`` for a random pair scoring at least as extreme.

        The upper bound is what callers should use. Zero observed hits does not mean
        zero probability, and at R = 50,000 comparisons that distinction decides whether
        a threshold is usable.
        """
        if self.kind == "hamming":
            hits = int(self.counts[:int(threshold) + 1].sum())
        else:
            index = int(np.searchsorted(self.edges, threshold, side="left"))
            hits = int(self.counts[index:].sum())

        point = hits / self.total if self.total else float("nan")
        upper = wilson_interval(hits, self.total, confidence)[1]
        return point, upper


@dataclass
class ThresholdRecommendation:
    """A threshold, the budget it was chosen under, and the table behind the choice."""

    kind: str
    threshold: float | int | None
    budget: float
    expected_fp_rate: float
    n_references: int
    n_comparisons: int
    table: list[tuple]         # (threshold, p_point, p_upper, expected_fp_rate)

    def __str__(self) -> str:
        header = (
            f"  {self.kind}: no threshold meets a {self.budget:.1%} false-positive budget "
            f"against {self.n_references:,} reference images\n"
            f"  (null estimated from {self.n_comparisons:,} unrelated comparisons). "
            f"Do not use this stage on this dataset."
            if self.threshold is None else
            f"  {self.kind}: {self.threshold} "
            f"(predicted false positives <= {self.expected_fp_rate:.2%}, "
            f"budget {self.budget:.2%}, null from {self.n_comparisons:,} comparisons)"
        )
        lines = [header, f"  {'thresh':>8}  {'P(pair)':>10}  {'P upper':>10}  {'FP rate':>10}"]
        for threshold, point, upper, fp_rate in self.table:
            marker = " <-" if threshold == self.threshold else ""
            value = f"{threshold:.2f}" if isinstance(threshold, float) else f"{threshold}"
            lines.append(
                f"  {value:>8}  {point:>10.2e}  {upper:>10.2e}  {fp_rate:>9.2%}{marker}"
            )
        return "\n".join(lines)


def _reference_subsample(size: int, n_sample: int, seed: int) -> np.ndarray:
    if n_sample >= size:
        return np.arange(size)
    return np.random.default_rng(seed).choice(size, n_sample, replace=False)


def _drop_extremes(scores: np.ndarray, exclude_top: int, largest: bool) -> np.ndarray:
    """Remove each query's strongest matches before histogramming.

    The null is supposed to describe *unrelated* pairs, but a genuine duplicate is by
    construction its query's best match, so leaving those in contaminates the null with
    exactly the signal we are trying to distinguish from it.

    On a large corpus this barely matters (95 true duplicates among 50 million pairs).
    On a small or duplicate-rich dataset it is fatal: the demo fixture measured 0%
    contamination despite containing 95 planted duplicates, because those duplicates
    dragged the null's tail out far enough to make every usable threshold look unsafe.

    The trade-off is real and worth stating: dropping the top match per query also drops
    the most extreme *unrelated* pairs, which biases slightly toward permissiveness. One
    per query is a deliberately small dose -- enough to remove the planted signal, little
    enough to leave the tail's shape intact.
    """
    if exclude_top <= 0 or scores.shape[1] <= exclude_top:
        return scores.ravel()

    ordered = np.argpartition(-scores if largest else scores, exclude_top - 1, axis=1)
    keep = np.ones(scores.shape, dtype=bool)
    np.put_along_axis(keep, ordered[:, :exclude_top], False, axis=1)
    return scores[keep]


def build_hamming_null(query_hashes: np.ndarray, reference_hashes: np.ndarray,
                       n_reference_sample: int = 5000, seed: int = 0,
                       chunk_size: int = 256, exclude_top: int = 1) -> NullModel:
    """Exhaustive distance histogram between all queries and a reference subsample."""
    indices = _reference_subsample(len(reference_hashes), n_reference_sample, seed)
    sample = reference_hashes[indices]
    counts = np.zeros(HAMMING_BITS + 1, dtype=np.int64)

    for start in range(0, len(query_hashes), chunk_size):
        block = query_hashes[start:start + chunk_size]
        distances = _popcount(block[:, None] ^ sample[None, :])
        kept = _drop_extremes(distances, exclude_top, largest=False)
        counts += np.bincount(kept, minlength=HAMMING_BITS + 1)

    return NullModel(kind="hamming", counts=counts, total=int(counts.sum()))


def build_cosine_null(query_embeddings: np.ndarray, reference_embeddings: np.ndarray,
                      n_reference_sample: int = 5000, seed: int = 0,
                      chunk_size: int = 512, device: str | None = None,
                      exclude_top: int = 1) -> NullModel:
    """Exhaustive similarity histogram between all queries and a reference subsample."""
    import torch

    from .embeddings import _resolve_device

    indices = _reference_subsample(len(reference_embeddings), n_reference_sample, seed)
    dev = _resolve_device(device)
    sample = torch.from_numpy(
        np.ascontiguousarray(reference_embeddings[indices], dtype=np.float32)
    ).to(dev)

    edges = np.linspace(-1.0, 1.0, COSINE_BINS, dtype=np.float32)
    counts = np.zeros(COSINE_BINS, dtype=np.int64)

    with torch.no_grad():
        for start in range(0, len(query_embeddings), chunk_size):
            block = torch.from_numpy(
                np.ascontiguousarray(query_embeddings[start:start + chunk_size],
                                     dtype=np.float32)
            ).to(dev)
            similarities = (block @ sample.T).clamp(-1.0, 1.0).cpu().numpy()
            kept = _drop_extremes(similarities, exclude_top, largest=True)
            counts += np.bincount(np.searchsorted(edges, kept, side="left"),
                                  minlength=COSINE_BINS)[:COSINE_BINS]

    return NullModel(kind="cosine", counts=counts, total=int(counts.sum()), edges=edges)


def expected_fp_rate(p_pair: float, n_references: int) -> float:
    """Fraction of query images expected to collect at least one false match."""
    if p_pair <= 0.0:
        return 0.0
    # Computed in log space: (1-p)^R underflows for the small p and large R we care about.
    return float(-np.expm1(n_references * np.log1p(-min(p_pair, 1.0 - 1e-15))))


def _recommend(null: NullModel, n_references: int, budget: float, candidates,
               confidence: float, looser_is_larger: bool) -> ThresholdRecommendation:
    table, chosen = [], None
    ordered = sorted(candidates, reverse=not looser_is_larger)

    for threshold in ordered:
        point, upper = null.probability(threshold, confidence)
        fp_rate = expected_fp_rate(upper, n_references)
        key = int(threshold) if null.kind == "hamming" else float(threshold)
        table.append((key, point, upper, fp_rate))
        if fp_rate <= budget:
            chosen = key

    if not looser_is_larger:
        table.reverse()
    selected = next((row for row in table if row[0] == chosen), None)

    return ThresholdRecommendation(
        kind=null.kind, threshold=chosen, budget=budget,
        expected_fp_rate=selected[3] if selected else float("nan"),
        n_references=n_references, n_comparisons=null.total, table=table,
    )


def calibrate_hamming(null: NullModel, n_references: int, budget: float = 0.01,
                      candidates=range(HAMMING_BITS + 1), confidence: float = 0.95):
    """Loosest hamming threshold whose predicted false-positive rate fits the budget."""
    return _recommend(null, n_references, budget, candidates, confidence,
                      looser_is_larger=True)


def calibrate_cosine(null: NullModel, n_references: int, budget: float = 0.01,
                     candidates=None, confidence: float = 0.95):
    """Lowest cosine threshold whose predicted false-positive rate fits the budget."""
    if candidates is None:
        candidates = np.round(np.arange(0.50, 1.001, 0.01), 2)
    return _recommend(null, n_references, budget, candidates, confidence,
                      looser_is_larger=False)
