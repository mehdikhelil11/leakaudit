from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from leakaudit.imageset import ImageSet


def _arrays(n: int = 5) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 255, (n, 16, 16, 3), dtype=np.uint8)


def test_requires_exactly_one_source():
    with pytest.raises(ValueError, match="exactly one"):
        ImageSet(name="x")
    with pytest.raises(ValueError, match="exactly one"):
        ImageSet(name="x", paths=[], arrays=_arrays())


def test_rejects_wrong_dtype_and_shape():
    with pytest.raises(ValueError, match="uint8"):
        ImageSet.from_arrays(_arrays().astype(np.float32), "x")
    with pytest.raises(ValueError, match=r"\(N, H, W, C\)"):
        ImageSet.from_arrays(_arrays()[0], "x")


def test_rejects_mismatched_label_length():
    with pytest.raises(ValueError, match="labels has length"):
        ImageSet.from_arrays(_arrays(5), "x", labels=np.arange(3))


def test_load_returns_rgb_image():
    imageset = ImageSet.from_arrays(_arrays(3), "x")
    image = imageset.load(0)
    assert isinstance(image, Image.Image)
    assert image.mode == "RGB"
    assert image.size == (16, 16)


def test_subset_keeps_alignment():
    labels = np.arange(5)
    groups = np.array([0, 0, 1, 1, 2])
    imageset = ImageSet.from_arrays(_arrays(5), "x", labels=labels, group_ids=groups)
    subset = imageset.subset([4, 2])

    assert len(subset) == 2
    assert np.array_equal(subset.labels, [4, 2])
    assert np.array_equal(subset.group_ids, [2, 1])


def test_from_directory_reads_images_and_labels(tmp_path):
    for class_name in ("cat", "dog"):
        (tmp_path / class_name).mkdir()
        for i in range(2):
            Image.fromarray(_arrays(1)[0]).save(tmp_path / class_name / f"{i}.png")

    imageset = ImageSet.from_directory(tmp_path, name="tiny")
    assert len(imageset) == 4
    assert sorted(np.unique(imageset.labels)) == [0, 1]
    assert imageset.load(0).mode == "RGB"


def test_from_directory_rejects_empty(tmp_path):
    with pytest.raises(ValueError, match="no images found"):
        ImageSet.from_directory(tmp_path)
