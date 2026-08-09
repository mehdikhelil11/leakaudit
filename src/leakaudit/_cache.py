"""Cache keys that actually change when the answer would change.

A cache key of ``(name, length)`` is unsafe for a data-audit tool: swap the images in a
directory while keeping its name and file count and you get yesterday's answer with no
indication anything is wrong. Keys here digest the image content itself plus everything
that affects the computation -- algorithm, parameters, and the versions of the libraries
that implement them.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from .imageset import ImageSet

# Bump when preprocessing changes in a way that invalidates previously cached vectors
# without any dependency version changing.
PREPROCESSING_VERSION = 1


def cache_path(cache_dir: str | Path | None, imageset: ImageSet, kind: str,
               **parameters) -> Path | None:
    """Deterministic cache file for ``imageset`` under a given computation.

    ``parameters`` should include every knob that changes the output -- hash size,
    backbone name, library versions -- so that changing any of them yields a new file
    rather than a silent stale hit.
    """
    if cache_dir is None:
        return None

    digest = hashlib.blake2b(digest_size=12)
    digest.update(imageset.fingerprint().encode())
    digest.update(f"{kind}|v{PREPROCESSING_VERSION}".encode())
    for key in sorted(parameters):
        digest.update(f"|{key}={parameters[key]}".encode())

    safe_name = "".join(c if c.isalnum() or c in "-_." else "_" for c in imageset.name)[:48]
    return Path(cache_dir) / f"{safe_name}__{kind}__{digest.hexdigest()}.npy"
