"""Uniform access to a collection of images, whether on disk or already in memory.

Every other module in leakaudit consumes an :class:`ImageSet`, so adding support for a
new dataset format means writing one constructor here and nothing else.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".tif", ".tiff", ".webp"}


@dataclass
class ImageSet:
    """A named collection of images addressed by integer index.

    Backed by either a list of file paths or an in-memory uint8 array of shape
    ``(N, H, W, C)``. Exactly one of ``paths`` / ``arrays`` is populated.

    ``labels`` is optional and only used for reporting. ``group_ids`` is optional but
    important: when a dataset tells us which images depict the *same physical instance*
    (video id, product id, identity id), we can score our own detector against that
    ground truth instead of trusting it blindly.
    """

    name: str
    paths: list[Path] | None = None
    arrays: np.ndarray | None = None
    labels: np.ndarray | None = None
    group_ids: np.ndarray | None = None
    class_names: list[str] | None = None
    _meta: dict = field(default_factory=dict)
    _fingerprint: str | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if (self.paths is None) == (self.arrays is None):
            raise ValueError("ImageSet needs exactly one of `paths` or `arrays`")
        if self.arrays is not None:
            if self.arrays.dtype != np.uint8:
                raise ValueError(f"arrays must be uint8, got {self.arrays.dtype}")
            if self.arrays.ndim != 4:
                raise ValueError(f"arrays must be (N, H, W, C), got shape {self.arrays.shape}")
        for attr in ("labels", "group_ids"):
            value = getattr(self, attr)
            if value is not None and len(value) != len(self):
                raise ValueError(f"{attr} has length {len(value)}, expected {len(self)}")

    def __len__(self) -> int:
        return len(self.paths) if self.paths is not None else len(self.arrays)

    def load(self, index: int) -> Image.Image:
        """Return image ``index`` as an RGB PIL image."""
        if self.arrays is not None:
            return Image.fromarray(self.arrays[index]).convert("RGB")
        return Image.open(self.paths[index]).convert("RGB")

    def identifier(self, index: int) -> str:
        """Human-readable id for an image, used in reports."""
        if self.paths is not None:
            return str(self.paths[index])
        return f"{self.name}[{index}]"

    def fingerprint(self) -> str:
        """Content hash identifying exactly these images.

        Cache keys are built from this rather than from ``(name, length)``. A tool whose
        job is auditing data integrity must not serve a stale answer because a directory
        kept its name and file count while its contents changed underneath.

        For on-disk sets this digests each path with its size and modification time; for
        in-memory sets it digests the pixel buffer itself.
        """
        if self._fingerprint is not None:
            return self._fingerprint

        digest = hashlib.blake2b(digest_size=16)
        if self.arrays is not None:
            digest.update(str(self.arrays.shape).encode())
            digest.update(np.ascontiguousarray(self.arrays).tobytes())
        else:
            for path in self.paths:
                stat = path.stat()
                digest.update(str(path).encode("utf-8", "replace"))
                digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())

        object.__setattr__(self, "_fingerprint", digest.hexdigest())
        return self._fingerprint

    def subset(self, indices) -> ImageSet:
        """A new ImageSet containing only ``indices`` (used for smoke tests and sampling)."""
        indices = np.asarray(indices, dtype=np.int64)
        return ImageSet(
            name=f"{self.name}[subset:{len(indices)}]",
            paths=[self.paths[i] for i in indices] if self.paths is not None else None,
            arrays=self.arrays[indices] if self.arrays is not None else None,
            labels=self.labels[indices] if self.labels is not None else None,
            group_ids=self.group_ids[indices] if self.group_ids is not None else None,
            class_names=list(self.class_names) if self.class_names is not None else None,
            _meta=dict(self._meta),
        )

    # -- constructors ----------------------------------------------------------------

    @classmethod
    def from_directory(cls, root: str | Path, name: str | None = None,
                       labels_from_subdirs: bool = True,
                       classes: list[str] | None = None) -> ImageSet:
        """Load every image under ``root`` recursively.

        With ``labels_from_subdirs`` (the ImageFolder convention), the immediate
        subdirectory name becomes the label, so ``train/cat/0.jpg`` gets label ``cat``.

        Pass ``classes`` to fix the label mapping explicitly. Without it, each directory
        derives its own mapping from whatever classes happen to be present -- so a test
        split missing one class silently shifts every label after it. Prefer
        :func:`load_split_pair`, which shares one mapping across both splits.
        """
        root = Path(root)
        if not root.is_dir():
            raise FileNotFoundError(f"not a directory: {root}")

        paths = sorted(
            p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file()
        )
        if not paths:
            raise ValueError(f"no images found under {root}")

        labels = None
        class_names = None
        if labels_from_subdirs:
            raw = [p.parent.name if p.parent != root else "" for p in paths]
            class_names = list(classes) if classes is not None else sorted(set(raw))
            lookup = {c: i for i, c in enumerate(class_names)}
            missing = sorted(set(raw) - lookup.keys())
            if missing:
                raise ValueError(f"{root} contains classes absent from `classes`: {missing}")
            labels = np.array([lookup[r] for r in raw], dtype=np.int64)

        return cls(name=name or root.name, paths=paths, labels=labels,
                   class_names=class_names, _meta={"root": str(root)})

    @classmethod
    def from_arrays(cls, arrays: np.ndarray, name: str, labels=None, group_ids=None,
                    class_names=None) -> ImageSet:
        """Wrap an in-memory ``(N, H, W, C)`` uint8 array, e.g. CIFAR."""
        return cls(
            name=name,
            arrays=arrays,
            labels=None if labels is None else np.asarray(labels),
            group_ids=None if group_ids is None else np.asarray(group_ids),
            class_names=None if class_names is None else list(class_names),
        )


def load_split_pair(train_root: str | Path, test_root: str | Path,
                    labels_from_subdirs: bool = True) -> tuple[ImageSet, ImageSet]:
    """Load a train/test pair of directories under one shared class mapping.

    Use this rather than two independent :meth:`ImageSet.from_directory` calls. Deriving
    the mapping per directory means a split that lacks a class -- common in long-tailed
    or subsampled data -- renumbers every class after it, and the resulting labels are
    quietly wrong in a way nothing downstream can detect.
    """
    train_root, test_root = Path(train_root), Path(test_root)
    classes = None
    if labels_from_subdirs:
        found = set()
        for root in (train_root, test_root):
            found |= {
                p.parent.name
                for p in root.rglob("*")
                if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file() and p.parent != root
            }
        classes = sorted(found)

    return (
        ImageSet.from_directory(train_root, f"{train_root.name}-train",
                                labels_from_subdirs, classes),
        ImageSet.from_directory(test_root, f"{test_root.name}-test",
                                labels_from_subdirs, classes),
    )
