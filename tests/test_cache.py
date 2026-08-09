"""Cache-correctness tests.

The failure this guards against is specific and nasty: a data-audit tool returning
yesterday's answer because a directory kept its name and file count while its contents
changed. Silence there would undermine the whole point of the tool.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from leakaudit._cache import cache_path
from leakaudit.hashing import compute_hashes
from leakaudit.imageset import ImageSet


def _arrays(seed: int, n: int = 6) -> np.ndarray:
    coarse = np.random.default_rng(seed).integers(0, 255, (n, 4, 4, 3), dtype=np.uint8)
    return np.repeat(np.repeat(coarse, 8, axis=1), 8, axis=2)


def test_fingerprint_is_stable_for_identical_content():
    a = ImageSet.from_arrays(_arrays(0), "x")
    b = ImageSet.from_arrays(_arrays(0), "x")
    assert a.fingerprint() == b.fingerprint()


def test_fingerprint_changes_when_content_changes_but_name_and_length_do_not():
    """The exact scenario a (name, length) cache key would miss."""
    original = ImageSet.from_arrays(_arrays(0), "same-name")
    swapped = ImageSet.from_arrays(_arrays(999), "same-name")

    assert len(original) == len(swapped)
    assert original.name == swapped.name
    assert original.fingerprint() != swapped.fingerprint()


def test_cache_path_changes_with_content(tmp_path):
    original = ImageSet.from_arrays(_arrays(0), "ds")
    swapped = ImageSet.from_arrays(_arrays(1), "ds")
    assert cache_path(tmp_path, original, "phash") != cache_path(tmp_path, swapped, "phash")


def test_cache_path_changes_with_parameters(tmp_path):
    imageset = ImageSet.from_arrays(_arrays(0), "ds")
    assert (cache_path(tmp_path, imageset, "phash", hash_size=8)
            != cache_path(tmp_path, imageset, "phash", hash_size=16))
    assert (cache_path(tmp_path, imageset, "phash", library="1.0")
            != cache_path(tmp_path, imageset, "phash", library="2.0"))
    assert cache_path(tmp_path, imageset, "phash") != cache_path(tmp_path, imageset, "dhash")


def test_cache_path_is_none_when_caching_disabled():
    assert cache_path(None, ImageSet.from_arrays(_arrays(0), "ds"), "phash") is None


def test_changed_images_do_not_reuse_cached_hashes(tmp_path):
    """Full round trip: cache, swap the pixels, recompute, and get a different answer."""
    original = ImageSet.from_arrays(_arrays(0), "swap-me")
    first = compute_hashes(original, cache_dir=tmp_path, show_progress=False)

    swapped = ImageSet.from_arrays(_arrays(42), "swap-me")
    second = compute_hashes(swapped, cache_dir=tmp_path, show_progress=False)

    assert not np.array_equal(first, second)


def test_identical_content_does_reuse_the_cache(tmp_path):
    imageset = ImageSet.from_arrays(_arrays(3), "reuse")
    first = compute_hashes(imageset, cache_dir=tmp_path, show_progress=False)

    path = cache_path(tmp_path, imageset, "phash", hash_size=8,
                      imagehash=__import__("imagehash").__version__)
    assert path.exists()

    again = compute_hashes(ImageSet.from_arrays(_arrays(3), "reuse"),
                           cache_dir=tmp_path, show_progress=False)
    assert np.array_equal(first, again)


def test_directory_fingerprint_tracks_file_changes(tmp_path):
    directory = tmp_path / "imgs"
    directory.mkdir()
    for i in range(3):
        Image.fromarray(_arrays(0)[i]).save(directory / f"{i}.png")

    before = ImageSet.from_directory(directory, labels_from_subdirs=False).fingerprint()
    Image.fromarray(_arrays(77)[0]).save(directory / "1.png")  # same name, new content
    after = ImageSet.from_directory(directory, labels_from_subdirs=False).fingerprint()

    assert before != after
