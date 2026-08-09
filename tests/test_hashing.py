"""Tests for the perceptual-hash stage.

These build a synthetic dataset with *known* contamination: some test images are
deliberate re-encodings of training images, the rest are unrelated noise. That gives us
ground truth to measure recall and false-positive rate against, which is the only
honest way to unit-test a similarity detector.
"""

from __future__ import annotations

import numpy as np
import pytest

from leakaudit.hashing import _popcount, compute_hashes, hamming_matches
from leakaudit.imageset import ImageSet

RNG = np.random.default_rng(0)


def _random_images(n: int, size: int = 64) -> np.ndarray:
    """Structured noise -- smooth blobs, not white noise, so hashes are meaningful."""
    coarse = RNG.integers(0, 255, size=(n, 8, 8, 3), dtype=np.uint8)
    return np.repeat(np.repeat(coarse, size // 8, axis=1), size // 8, axis=2)


def _degrade(images: np.ndarray, brightness: int = 12) -> np.ndarray:
    """Simulate the mild edits real duplicates go through (brightness + noise)."""
    noise = RNG.integers(-6, 7, size=images.shape)
    return np.clip(images.astype(np.int16) + brightness + noise, 0, 255).astype(np.uint8)


def test_popcount_matches_python():
    values = np.array([0, 1, 2**63, 2**64 - 1, 12345678901234], dtype=np.uint64)
    expected = np.array([int(v).bit_count() for v in values])
    assert np.array_equal(_popcount(values), expected)


def test_identical_images_have_zero_distance():
    images = _random_images(8)
    imageset = ImageSet.from_arrays(images, "same")
    hashes = compute_hashes(imageset, cache_dir=None, show_progress=False)
    matches = hamming_matches(hashes, hashes, max_distance=0, top_k=1, show_progress=False)
    assert len(matches) == len(images)
    assert all(distance == 0 for _, _, distance in matches)


def test_detects_known_duplicates_and_avoids_unrelated():
    """20 train images; test = 10 degraded copies of them + 10 unrelated images."""
    train_images = _random_images(20)
    duplicated = _degrade(train_images[:10])
    unrelated = _random_images(10)
    test_images = np.concatenate([duplicated, unrelated])

    train_set = ImageSet.from_arrays(train_images, "train")
    test_set = ImageSet.from_arrays(test_images, "test")

    train_hashes = compute_hashes(train_set, cache_dir=None, show_progress=False)
    test_hashes = compute_hashes(test_set, cache_dir=None, show_progress=False)
    matches = hamming_matches(test_hashes, train_hashes, max_distance=8, top_k=1,
                              show_progress=False)

    flagged = {query for query, _, _ in matches}
    true_positives = flagged & set(range(10))
    false_positives = flagged & set(range(10, 20))

    assert len(true_positives) >= 8, f"recall too low: caught {len(true_positives)}/10"
    assert len(false_positives) <= 1, f"too many false positives: {len(false_positives)}"

    # Each detected duplicate should point at the training image it was copied from.
    for query, reference, _ in matches:
        if query < 10:
            assert reference == query


def test_top_k_caps_matches_per_query():
    images = _random_images(6)
    imageset = ImageSet.from_arrays(np.tile(images, (4, 1, 1, 1)), "repeated")
    hashes = compute_hashes(imageset, cache_dir=None, show_progress=False)
    matches = hamming_matches(hashes, hashes, max_distance=8, top_k=2, show_progress=False)

    counts: dict[int, int] = {}
    for query, _, _ in matches:
        counts[query] = counts.get(query, 0) + 1
    assert max(counts.values()) <= 2


def test_rejects_unknown_hash_kind():
    imageset = ImageSet.from_arrays(_random_images(2), "x")
    with pytest.raises(ValueError, match="unknown hash kind"):
        compute_hashes(imageset, kind="notahash", cache_dir=None, show_progress=False)
