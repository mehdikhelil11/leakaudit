"""Stage 1: perceptual hashing.

Cheap prefilter that catches exact copies, re-encodings, crops, and mild colour or
brightness edits. It will *not* catch "same object photographed from another angle" --
that is what the embedding stage in :mod:`leakaudit.embeddings` is for.

Hashes are packed into ``uint64`` so distance is a XOR and a popcount, which lets us
brute-force the full test x train matrix in chunks instead of building an index.
"""

from __future__ import annotations

from pathlib import Path

import imagehash
import numpy as np
from tqdm import tqdm

from ._cache import cache_path
from .imageset import ImageSet

HASH_FUNCTIONS = {
    "phash": imagehash.phash,      # DCT-based; robust to scaling and mild edits
    "dhash": imagehash.dhash,      # gradient-based; cheap, good on crops
    "ahash": imagehash.average_hash,
    "whash": imagehash.whash,      # wavelet-based
}

# Precomputed popcount for every possible byte, used when numpy lacks `bitwise_count`.
_POPCOUNT_LUT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def _popcount(x: np.ndarray) -> np.ndarray:
    """Number of set bits in each element of a uint64 array."""
    if hasattr(np, "bitwise_count"):  # numpy >= 2.0
        return np.bitwise_count(x).astype(np.uint16)
    return _POPCOUNT_LUT[x.view(np.uint8)].reshape(*x.shape, 8).sum(axis=-1).astype(np.uint16)


def _pack(hash_obj: imagehash.ImageHash) -> np.uint64:
    """Flatten an ImageHash bit matrix into a single uint64."""
    bits = hash_obj.hash.flatten()
    if bits.size > 64:
        raise ValueError(f"hash of {bits.size} bits does not fit in uint64; use hash_size<=8")
    packed = 0
    for bit in bits:
        packed = (packed << 1) | int(bit)
    return np.uint64(packed)


def compute_hashes(
    imageset: ImageSet,
    kind: str = "phash",
    hash_size: int = 8,
    cache_dir: str | Path | None = ".leakaudit_cache",
    show_progress: bool = True,
) -> np.ndarray:
    """Perceptual hash for every image, returned as a ``(N,)`` uint64 array.

    Results are cached on disk keyed by set name, hash kind, size and length, so
    re-running an audit with different thresholds costs nothing.
    """
    if kind not in HASH_FUNCTIONS:
        raise ValueError(f"unknown hash kind {kind!r}; choose from {sorted(HASH_FUNCTIONS)}")

    path = cache_path(cache_dir, imageset, kind, hash_size=hash_size,
                      imagehash=imagehash.__version__)
    if path is not None and path.exists():
        return np.load(path)

    fn = HASH_FUNCTIONS[kind]
    out = np.empty(len(imageset), dtype=np.uint64)
    iterator = range(len(imageset))
    if show_progress:
        iterator = tqdm(iterator, desc=f"{kind} [{imageset.name}]", unit="img")

    for i in iterator:
        out[i] = _pack(fn(imageset.load(i), hash_size=hash_size))

    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, out)
    return out


def hamming_matches(
    query_hashes: np.ndarray,
    reference_hashes: np.ndarray,
    max_distance: int = 12,
    top_k: int = 5,
    chunk_size: int = 256,
    show_progress: bool = True,
) -> list[tuple[int, int, int]]:
    """Find reference images within ``max_distance`` bits of each query image.

    Returns ``(query_index, reference_index, distance)`` triples, at most ``top_k`` per
    query, nearest first.

    ``max_distance`` deliberately defaults high (12/64). We collect a permissive
    candidate pool once and let the caller tighten the threshold afterwards -- that is
    what makes the threshold-sensitivity curves cheap to produce.
    """
    matches: list[tuple[int, int, int]] = []
    n_queries = len(query_hashes)

    chunks = range(0, n_queries, chunk_size)
    if show_progress:
        chunks = tqdm(chunks, desc="hamming scan", unit="chunk")

    for start in chunks:
        block = query_hashes[start:start + chunk_size]
        # (B, 1) ^ (1, M) -> (B, M) pairwise XOR, then count differing bits.
        distances = _popcount(block[:, None] ^ reference_hashes[None, :])

        for row, row_distances in enumerate(distances):
            hits = np.flatnonzero(row_distances <= max_distance)
            if hits.size == 0:
                continue
            if hits.size > top_k:
                hits = hits[np.argsort(row_distances[hits], kind="stable")[:top_k]]
            else:
                hits = hits[np.argsort(row_distances[hits], kind="stable")]
            query_index = start + row
            matches.extend((query_index, int(j), int(row_distances[j])) for j in hits)

    return matches
