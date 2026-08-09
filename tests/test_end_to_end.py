"""End-to-end tests, including the embedding stage.

The embedding stage is the scientifically load-bearing part of this tool and was
previously untested. These tests build datasets with injected, known contamination and
check the retrieval *ranking* rather than any particular similarity threshold -- ranking
is the property that must hold; thresholds are dataset- and backbone-dependent and are
deliberately not asserted here.

Marked slow because they load a pretrained backbone: `pytest -m "not slow"` skips them.
"""

from __future__ import annotations

import numpy as np
import pytest

from leakaudit import audit, measure_inflation
from leakaudit.embeddings import compute_embeddings, cosine_matches
from leakaudit.imageset import ImageSet

pytestmark = pytest.mark.slow

RNG = np.random.default_rng(7)


def _distinct_images(n: int, size: int = 64, seed: int | None = None) -> np.ndarray:
    """Images with edges, regions and texture -- the structure a CNN actually encodes.

    Flat colour blocks are *not* a usable fixture here: see
    ``test_flat_images_collapse_in_imagenet_feature_space`` for why.
    """
    rng = RNG if seed is None else np.random.default_rng(seed)
    out = np.zeros((n, size, size, 3), dtype=np.uint8)
    for i in range(n):
        out[i] = rng.integers(0, 255, 3, dtype=np.uint8)
        for _ in range(6):
            x0, y0 = rng.integers(0, size - 12, 2)
            width, height = rng.integers(8, 28, 2)
            out[i, y0:y0 + height, x0:x0 + width] = rng.integers(0, 255, 3, dtype=np.uint8)
        out[i] = np.clip(out[i].astype(np.int16) + rng.integers(-25, 26, (size, size, 3)),
                         0, 255)
    return out


def _flat_images(n: int, size: int = 64, seed: int = 3) -> np.ndarray:
    """Low-semantic-content images: uniform colour blocks, no edges worth speaking of."""
    coarse = np.random.default_rng(seed).integers(0, 255, (n, 4, 4, 3), dtype=np.uint8)
    return np.repeat(np.repeat(coarse, size // 4, axis=1), size // 4, axis=2)


def _degrade(images: np.ndarray) -> np.ndarray:
    """The same images after mild brightness change and noise -- still the same instance."""
    noise = RNG.integers(-8, 9, size=images.shape)
    return np.clip(images.astype(np.int16) + 10 + noise, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def contaminated_split():
    """Test set = 10 degraded copies of training images + 10 unrelated images."""
    train_images = _distinct_images(30)
    test_images = np.concatenate([_degrade(train_images[:10]), _distinct_images(10)])
    return (
        ImageSet.from_arrays(test_images, "e2e-test"),
        ImageSet.from_arrays(train_images, "e2e-train"),
        set(range(10)),  # indices of genuinely contaminated test images
    )


def test_flat_images_collapse_in_imagenet_feature_space():
    """A documented failure mode, pinned as a test so it cannot regress silently.

    On images with almost no semantic content -- flat colour blocks, uniform textures --
    ImageNet-supervised ResNet-50 maps everything into the same small region: unrelated
    images score *higher* similarity (~0.98) than genuine duplicates do, and the true
    source is not ranked first even once.

    This is not a bug in the detector; it is the backbone being asked for something it
    was never trained to provide. It is the strongest argument for DINOv2 on datasets
    that are visually homogeneous, and the reason this tool reports sweeps instead of a
    single confident number.
    """
    train_images = _flat_images(20, seed=3)
    test_images = _degrade(train_images[:10])

    test_vectors = compute_embeddings(ImageSet.from_arrays(test_images, "flat-test"),
                                      cache_dir=None, show_progress=False)
    train_vectors = compute_embeddings(ImageSet.from_arrays(train_images, "flat-train"),
                                       cache_dir=None, show_progress=False)
    similarity = test_vectors @ train_vectors.T

    true_pair = np.diag(similarity[:10, :10])
    unrelated = similarity[:10, 10:]
    assert unrelated.max() > true_pair.min(), (
        "flat images unexpectedly separated; if the backbone changed, revisit the "
        "homogeneous-dataset warnings in the README"
    )


def test_embeddings_are_unit_norm(contaminated_split):
    test_set, _, _ = contaminated_split
    vectors = compute_embeddings(test_set, cache_dir=None, show_progress=False)
    assert vectors.shape[0] == len(test_set)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)


def test_embedding_retrieval_ranks_the_true_source_first(contaminated_split):
    """For a duplicated test image, the nearest training image should be its source.

    This is threshold-free: it tests that the feature space orders things correctly,
    which is the property the whole embedding stage depends on.
    """
    test_set, train_set, contaminated = contaminated_split
    test_vectors = compute_embeddings(test_set, cache_dir=None, show_progress=False)
    train_vectors = compute_embeddings(train_set, cache_dir=None, show_progress=False)

    matches = cosine_matches(test_vectors, train_vectors, min_similarity=-1.0, top_k=1,
                             show_progress=False)
    top_match = {query: reference for query, reference, _ in matches}

    correct = sum(1 for i in contaminated if top_match.get(i) == i)
    assert correct >= 8, f"only {correct}/10 duplicates ranked their source first"


def test_duplicates_score_higher_than_unrelated_images(contaminated_split):
    """Separation, not absolute value: duplicates must out-score non-duplicates."""
    test_set, train_set, contaminated = contaminated_split
    test_vectors = compute_embeddings(test_set, cache_dir=None, show_progress=False)
    train_vectors = compute_embeddings(train_set, cache_dir=None, show_progress=False)

    best = np.full(len(test_set), -1.0)
    for query, _, similarity in cosine_matches(test_vectors, train_vectors,
                                               min_similarity=-1.0, top_k=1,
                                               show_progress=False):
        best[query] = similarity

    is_duplicate = np.array([i in contaminated for i in range(len(test_set))])
    assert best[is_duplicate].mean() > best[~is_duplicate].mean() + 0.05


def test_audit_detects_injected_contamination(contaminated_split):
    test_set, train_set, contaminated = contaminated_split
    result = audit(test_set, train_set, cache_dir=None, show_progress=False)

    # Choose the operating point from the sweep rather than assuming a fixed threshold.
    sweep = result.sweep_cosine(thresholds=np.arange(0.5, 1.0, 0.01))
    usable = [t for t, rate in sweep if 0 < rate <= 0.6]
    assert usable, "no threshold separates duplicates from the rest"

    detected = set(result.contaminated_indices(min_cosine=max(usable)).tolist())
    assert len(detected & contaminated) >= 8
    assert len(detected - contaminated) <= 2


def test_clean_mask_excludes_exactly_the_flagged_images(contaminated_split):
    test_set, train_set, _ = contaminated_split
    result = audit(test_set, train_set, cache_dir=None, show_progress=False)

    flagged = result.contaminated_indices(min_cosine=0.95)
    clean = result.clean_mask(min_cosine=0.95)
    assert clean.sum() + len(flagged) == len(test_set)
    assert not clean[flagged].any()


def test_inflation_pipeline_runs_on_a_real_audit(contaminated_split):
    """The full path: audit -> clean mask -> two scores -> delta."""
    test_set, train_set, contaminated = contaminated_split
    result = audit(test_set, train_set, cache_dir=None, show_progress=False)

    labels = np.zeros(len(test_set), dtype=int)
    predictions = np.ones(len(test_set), dtype=int)
    for i in contaminated:
        predictions[i] = 0  # "memorised" duplicates are the only ones it gets right

    report = measure_inflation(result, predictions, labels, min_cosine=0.95, n_bootstrap=200)
    assert report.delta <= 0
    assert report.score_on_contaminated > report.score_corrected


def test_group_id_scoring_against_ground_truth():
    """With instance ids available, the detector is scored rather than trusted."""
    train_images = _distinct_images(20)
    test_images = np.concatenate([_degrade(train_images[:8]), _distinct_images(8)])

    train_set = ImageSet.from_arrays(train_images, "gid-train",
                                     group_ids=np.arange(20))
    test_set = ImageSet.from_arrays(test_images, "gid-test",
                                    group_ids=np.concatenate([np.arange(8),
                                                              np.arange(100, 108)]))

    result = audit(test_set, train_set, cache_dir=None, show_progress=False)
    scores = result.group_id_scores(min_cosine=0.95)

    assert scores["images_truly_contaminated"] == 8
    assert 0.0 <= scores["pair_precision"] <= 1.0
    assert 0.0 <= scores["image_recall"] <= 1.0


def test_backbone_loads_when_stderr_is_unwritable():
    """Regression: `OSError: [Errno 22]` from a progress message, not from a real failure.

    torch.hub and torchvision write download progress to sys.stderr. Under Streamlit on
    Windows that stream rejects writes, so the *logging* raised and killed the whole run
    before any weights were fetched.
    """
    import sys

    from leakaudit.embeddings import load_backbone

    class Unwritable:
        def write(self, *args):
            raise OSError(22, "Invalid argument")

        def flush(self):
            raise OSError(22, "Invalid argument")

    original = sys.stderr
    sys.stderr = Unwritable()
    try:
        _, _, dim = load_backbone("resnet50")
    finally:
        sys.stderr = original

    assert dim == 2048
