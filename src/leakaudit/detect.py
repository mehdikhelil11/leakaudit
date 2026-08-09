"""The two-stage detector and the result object everything else is built on.

Design note -- why one permissive pass instead of one pass per threshold:

Any single similarity threshold is arbitrary, and defending an arbitrary threshold is
the fastest way to have a contamination finding dismissed. So :func:`audit` collects a
deliberately *permissive* candidate pool once (the expensive part), and
:class:`AuditResult` then answers threshold questions for free. That makes publishing a
sensitivity curve the path of least resistance rather than extra work.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .embeddings import compute_embeddings, cosine_matches
from .hashing import compute_hashes, hamming_matches
from .imageset import ImageSet

NO_HAMMING = np.int16(-1)


@dataclass(frozen=True)
class DuplicatePair:
    """One flagged (test image, train image) pair."""

    query_index: int
    reference_index: int
    hamming_distance: int | None
    cosine_similarity: float | None

    @property
    def stages(self) -> tuple[str, ...]:
        found_by = []
        if self.hamming_distance is not None:
            found_by.append("hash")
        if self.cosine_similarity is not None:
            found_by.append("embedding")
        return tuple(found_by)


class AuditResult:
    """Candidate duplicate pairs plus every threshold-dependent question you can ask.

    Nothing here re-reads images, so sweeps and re-thresholding are instant.
    """

    def __init__(
        self,
        query_set: ImageSet,
        reference_set: ImageSet,
        query_indices: np.ndarray,
        reference_indices: np.ndarray,
        hamming: np.ndarray,
        cosine: np.ndarray,
        config: dict,
        null_hamming: np.ndarray | None = None,
        null_cosine: np.ndarray | None = None,
    ) -> None:
        self.query_set = query_set
        self.reference_set = reference_set
        self.query_indices = query_indices.astype(np.int64)
        self.reference_indices = reference_indices.astype(np.int64)
        self.hamming = hamming.astype(np.int16)          # -1 where the hash stage missed
        self.cosine = cosine.astype(np.float32)          # NaN where the embedding stage missed
        self.config = config
        # Distances between randomly paired images, used to derive thresholds from a
        # false-positive budget rather than from habit. See leakaudit.calibrate.
        self.null_hamming = null_hamming
        self.null_cosine = null_cosine

    def __len__(self) -> int:
        return len(self.query_indices)

    def __repr__(self) -> str:
        return (
            f"AuditResult({self.query_set.name} vs {self.reference_set.name}: "
            f"{len(self)} candidate pairs over {len(self.query_set)} query images)"
        )

    # -- thresholding ----------------------------------------------------------------

    def pair_mask(self, max_hamming: int | None = 8,
                  min_cosine: float | None = 0.95) -> np.ndarray:
        """Boolean mask over candidate pairs meeting *either* stage's threshold.

        Pass ``None`` to disable a stage, which is how you isolate one stage's
        contribution when reporting.
        """
        mask = np.zeros(len(self), dtype=bool)
        if max_hamming is not None:
            mask |= (self.hamming >= 0) & (self.hamming <= max_hamming)
        if min_cosine is not None:
            mask |= ~np.isnan(self.cosine) & (self.cosine >= min_cosine)
        return mask

    def contaminated_indices(self, max_hamming: int | None = 8,
                             min_cosine: float | None = 0.95) -> np.ndarray:
        """Indices of query (test) images having at least one match in the reference set."""
        return np.unique(self.query_indices[self.pair_mask(max_hamming, min_cosine)])

    def contamination_rate(self, max_hamming: int | None = 8,
                           min_cosine: float | None = 0.95) -> float:
        """Fraction of the query set that is contaminated, in ``[0, 1]``."""
        return len(self.contaminated_indices(max_hamming, min_cosine)) / len(self.query_set)

    def clean_mask(self, max_hamming: int | None = 8,
                   min_cosine: float | None = 0.95) -> np.ndarray:
        """Boolean mask over the *query set*: True for images safe to evaluate on."""
        mask = np.ones(len(self.query_set), dtype=bool)
        mask[self.contaminated_indices(max_hamming, min_cosine)] = False
        return mask

    def sweep_cosine(self, thresholds=None, max_hamming: int | None = None) -> list[tuple]:
        """Contamination rate as a function of the cosine threshold.

        This is the figure that replaces "trust my threshold" with "here is the whole
        curve, pick your own".
        """
        if thresholds is None:
            thresholds = np.round(np.arange(0.80, 1.001, 0.01), 3)
        return [(float(t), self.contamination_rate(max_hamming, float(t))) for t in thresholds]

    def sweep_hamming(self, thresholds=None, min_cosine: float | None = None) -> list[tuple]:
        """Contamination rate as a function of the perceptual-hash distance threshold."""
        if thresholds is None:
            thresholds = range(13)
        return [(int(t), self.contamination_rate(int(t), min_cosine)) for t in thresholds]

    # -- inspection ------------------------------------------------------------------

    def pairs(self, max_hamming: int | None = 8, min_cosine: float | None = 0.95,
              limit: int | None = None) -> list[DuplicatePair]:
        """Flagged pairs as objects, strongest match first."""
        selected = np.flatnonzero(self.pair_mask(max_hamming, min_cosine))
        strength = np.where(np.isnan(self.cosine[selected]), -1.0, self.cosine[selected])
        selected = selected[np.argsort(-strength, kind="stable")]
        if limit is not None:
            selected = selected[:limit]
        return [
            DuplicatePair(
                query_index=int(self.query_indices[i]),
                reference_index=int(self.reference_indices[i]),
                hamming_distance=None if self.hamming[i] < 0 else int(self.hamming[i]),
                cosine_similarity=None if np.isnan(self.cosine[i]) else float(self.cosine[i]),
            )
            for i in selected
        ]

    def sample_pairs(self, n: int = 200, seed: int = 0, max_hamming: int | None = 8,
                     min_cosine: float | None = 0.95) -> list[DuplicatePair]:
        """A random sample of flagged pairs, for the manual verification pass.

        Hand-scoring this sample is what turns "my tool flagged N pairs" into "my tool
        flags true instance duplicates with X% precision". Do not skip it.
        """
        all_pairs = self.pairs(max_hamming, min_cosine)
        if len(all_pairs) <= n:
            return all_pairs
        rng = np.random.default_rng(seed)
        return [all_pairs[i] for i in sorted(rng.choice(len(all_pairs), n, replace=False))]

    def group_id_scores(self, max_hamming: int | None = 8,
                        min_cosine: float | None = 0.95) -> dict:
        """Score the detector against ground-truth instance ids, when the dataset has them.

        A pair is a true positive when both images carry the same ``group_id`` -- i.e.
        they really are the same physical instance. This is the only place in the
        pipeline where we get to check ourselves rather than assert.
        """
        if self.query_set.group_ids is None or self.reference_set.group_ids is None:
            raise ValueError("both ImageSets need `group_ids` to score against ground truth")

        mask = self.pair_mask(max_hamming, min_cosine)
        query_groups = self.query_set.group_ids[self.query_indices[mask]]
        reference_groups = self.reference_set.group_ids[self.reference_indices[mask]]
        correct = int(np.sum(query_groups == reference_groups))
        flagged = int(mask.sum())

        shared_groups = np.intersect1d(self.query_set.group_ids, self.reference_set.group_ids)
        truly_contaminated = np.flatnonzero(np.isin(self.query_set.group_ids, shared_groups))
        detected = np.intersect1d(self.contaminated_indices(max_hamming, min_cosine),
                                  truly_contaminated)

        return {
            "pair_precision": correct / flagged if flagged else float("nan"),
            "pairs_flagged": flagged,
            "pairs_correct": correct,
            "image_recall": (len(detected) / len(truly_contaminated)
                             if len(truly_contaminated) else float("nan")),
            "images_truly_contaminated": len(truly_contaminated),
            "images_detected": len(detected),
        }

    def recommend_thresholds(self, budget: float = 0.01) -> dict:
        """Thresholds derived from a false-positive budget, measured on this dataset.

        The defaults (``hamming <= 8``, ``cos >= 0.95``) are not universal constants.
        On CIFAR-10 the hash default predicts a false-positive rate above 30%, which is
        why it produced a plausible-looking but meaningless contamination figure. Call
        this before quoting any number.
        """
        from .calibrate import calibrate_cosine, calibrate_hamming

        n_references = len(self.reference_set)
        recommendations = {}
        if self.null_hamming is not None:
            recommendations["hamming"] = calibrate_hamming(self.null_hamming, n_references,
                                                           budget)
        if self.null_cosine is not None:
            recommendations["cosine"] = calibrate_cosine(self.null_cosine, n_references,
                                                         budget)
        return recommendations

    def calibrated_rate(self, budget: float = 0.01) -> dict:
        """Contamination at calibrated thresholds, reported per stage and combined.

        Per-stage reporting is not decoration. When one stage dominates the total, that
        is the signal to go and look at its pairs before believing the headline.
        """
        recommended = self.recommend_thresholds(budget)
        max_hamming = recommended["hamming"].threshold if "hamming" in recommended else None
        min_cosine = recommended["cosine"].threshold if "cosine" in recommended else None

        return {
            "budget": budget,
            "max_hamming": max_hamming,
            "min_cosine": min_cosine,
            "rate_hash_only": (self.contamination_rate(max_hamming, None)
                               if max_hamming is not None else 0.0),
            "rate_embedding_only": (self.contamination_rate(None, min_cosine)
                                    if min_cosine is not None else 0.0),
            "rate_combined": self.contamination_rate(max_hamming, min_cosine),
        }

    def top_k_saturation(self) -> dict:
        """How many query images filled their ``top_k`` candidate slots.

        ``top_k`` truncation is not free: if more than ``top_k`` training images rank
        above the true duplicate, that duplicate never enters the candidate pool and the
        image is scored clean. Contamination rates *can* therefore be understated -- most
        plausibly on datasets with many repeated frames, which is exactly where the
        headline findings are expected to come from.

        A non-zero count here means the reported rate is a lower bound. Re-run with a
        larger ``top_k`` and check that the number stops moving.
        """
        top_k = self.config.get("top_k")
        hash_counts = np.bincount(self.query_indices[self.hamming >= 0],
                                  minlength=len(self.query_set))
        embedding_counts = np.bincount(self.query_indices[~np.isnan(self.cosine)],
                                       minlength=len(self.query_set))
        saturated = int(np.sum((hash_counts >= top_k) | (embedding_counts >= top_k)))
        return {
            "top_k": top_k,
            "queries_at_limit": saturated,
            "fraction_at_limit": saturated / len(self.query_set),
            "rate_is_lower_bound": saturated > 0,
        }

    # -- persistence -----------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            "query_indices": self.query_indices,
            "reference_indices": self.reference_indices,
            "hamming": self.hamming,
            "cosine": self.cosine,
            "config": json.dumps(self.config),
        }
        if self.null_hamming is not None:
            arrays["null_hamming_counts"] = self.null_hamming.counts
            arrays["null_hamming_total"] = self.null_hamming.total
        if self.null_cosine is not None:
            arrays["null_cosine_counts"] = self.null_cosine.counts
            arrays["null_cosine_edges"] = self.null_cosine.edges
            arrays["null_cosine_total"] = self.null_cosine.total
        np.savez_compressed(path, **arrays)
        return path

    def summary(self, max_hamming: int | None = 8, min_cosine: float | None = 0.95) -> dict:
        contaminated = self.contaminated_indices(max_hamming, min_cosine)
        hash_only = self.contaminated_indices(max_hamming, None)
        embedding_only = self.contaminated_indices(None, min_cosine)
        return {
            "query_set": self.query_set.name,
            "reference_set": self.reference_set.name,
            "n_query": len(self.query_set),
            "n_reference": len(self.reference_set),
            "candidate_pairs": len(self),
            "thresholds": {"max_hamming": max_hamming, "min_cosine": min_cosine},
            "contaminated_images": len(contaminated),
            "contamination_rate": float(len(contaminated) / len(self.query_set)),
            "found_by_hash_only": len(np.setdiff1d(hash_only, embedding_only)),
            "found_by_embedding_only": len(np.setdiff1d(embedding_only, hash_only)),
            "found_by_both": len(np.intersect1d(hash_only, embedding_only)),
            "top_k_saturation": self.top_k_saturation(),
        }


def audit(
    test_set: ImageSet,
    train_set: ImageSet,
    hash_kind: str = "phash",
    backbone: str = "resnet50",
    candidate_max_hamming: int = 12,
    candidate_min_cosine: float = 0.80,
    top_k: int = 5,
    batch_size: int = 64,
    device: str | None = None,
    cache_dir: str | Path | None = ".leakaudit_cache",
    show_progress: bool = True,
    on_stage: Callable[[str], None] | None = None,
) -> AuditResult:
    """Run both detection stages and return a re-thresholdable :class:`AuditResult`.

    The ``candidate_*`` arguments define the permissive pool, not the reported
    thresholds. Keep them loose; tighten later on the result object.

    ``on_stage`` is called with a short description before each phase, so a UI can show
    what is happening during a run that takes minutes.
    """
    def announce(message: str) -> None:
        if on_stage is not None:
            on_stage(message)

    announce("Hashing test images")
    test_hashes = compute_hashes(test_set, hash_kind, cache_dir=cache_dir,
                                 show_progress=show_progress)
    announce("Hashing training images")
    train_hashes = compute_hashes(train_set, hash_kind, cache_dir=cache_dir,
                                  show_progress=show_progress)
    announce("Matching hashes")
    hash_hits = hamming_matches(test_hashes, train_hashes, candidate_max_hamming,
                                top_k, show_progress=show_progress)

    announce(f"Embedding test images ({backbone})")
    test_embeddings = compute_embeddings(test_set, backbone, batch_size, device,
                                         cache_dir, show_progress)
    announce(f"Embedding training images ({backbone})")
    train_embeddings = compute_embeddings(train_set, backbone, batch_size, device,
                                          cache_dir, show_progress)
    announce("Retrieving nearest neighbours")
    embedding_hits = cosine_matches(test_embeddings, train_embeddings, candidate_min_cosine,
                                    top_k, device=device, show_progress=show_progress)

    # Merge both stages, keeping every score we have for each unique pair.
    merged: dict[tuple[int, int], list] = {}
    for query_index, reference_index, distance in hash_hits:
        merged.setdefault((query_index, reference_index), [None, None])[0] = distance
    for query_index, reference_index, similarity in embedding_hits:
        merged.setdefault((query_index, reference_index), [None, None])[1] = similarity

    n = len(merged)
    query_indices = np.empty(n, dtype=np.int64)
    reference_indices = np.empty(n, dtype=np.int64)
    hamming = np.full(n, NO_HAMMING, dtype=np.int16)
    cosine = np.full(n, np.nan, dtype=np.float32)

    for i, ((query_index, reference_index), (distance, similarity)) in enumerate(merged.items()):
        query_indices[i] = query_index
        reference_indices[i] = reference_index
        if distance is not None:
            hamming[i] = distance
        if similarity is not None:
            cosine[i] = similarity

    announce("Building null model for threshold calibration")
    from .calibrate import build_cosine_null, build_hamming_null

    return AuditResult(
        query_set=test_set,
        reference_set=train_set,
        query_indices=query_indices,
        reference_indices=reference_indices,
        hamming=hamming,
        cosine=cosine,
        null_hamming=build_hamming_null(test_hashes, train_hashes, seed=0),
        null_cosine=build_cosine_null(test_embeddings, train_embeddings, device=device,
                                      seed=0),
        config={
            "hash_kind": hash_kind,
            "backbone": backbone,
            "candidate_max_hamming": candidate_max_hamming,
            "candidate_min_cosine": candidate_min_cosine,
            "top_k": top_k,
        },
    )
