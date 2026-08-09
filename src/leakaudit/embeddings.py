"""Stage 2: embedding-based retrieval.

Perceptual hashing only recognises images that *look* alike pixel-wise. The harder and
more interesting case is the same physical object shot from a different angle, distance
or light -- visually different images, identical instance. A pretrained vision backbone
maps those close together.

Backbone choice matters more than anything else here. ImageNet-supervised features
(``resnet50``) are trained to collapse instances into categories, which is precisely the
wrong inductive bias for us: it pulls *different* objects of the same class together.
Self-supervised features (``dinov2``) preserve instance identity far better and are the
recommended default when the download is available.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from .imageset import ImageSet

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# torch.hub ref used for DINOv2. "main" is a moving target: set this to a commit SHA
# before publishing results, or the numbers cannot be reproduced later.
DINOV2_REF = "main"

# torch is imported lazily inside each function rather than at module scope, so that
# `leakaudit.hashing` stays usable (and importable, and testable) without a 2.5GB
# dependency. Only the embedding stage actually needs it.


def _resolve_device(device: str | None):
    import torch

    if device:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _SafeStderr:
    """stderr wrapper that degrades to silence instead of raising.

    torch.hub and torchvision write download progress straight to ``sys.stderr``. Under
    Streamlit on Windows that stream is not writable, so the *progress message* raises
    ``OSError: [Errno 22] Invalid argument`` and takes the whole run down before a single
    byte is fetched. Writes are forwarded when the underlying stream accepts them, so
    terminal users keep their progress bars.
    """

    def __init__(self, target):
        self._target = target

    def write(self, text: str) -> int:
        try:
            self._target.write(text)
        except Exception:
            pass
        return len(text)

    def flush(self) -> None:
        try:
            self._target.flush()
        except Exception:
            pass

    def isatty(self) -> bool:
        try:
            return self._target.isatty()
        except Exception:
            return False


def load_backbone(name: str = "resnet50", device: str | None = None):
    """Return ``(model, preprocess, dimension)`` for a supported backbone."""
    import contextlib
    import sys

    import torch
    from torchvision import transforms

    dev = _resolve_device(device)

    # Weight downloads happen inside this block; keep their logging from killing the
    # process on hosts where stderr is not writable.
    with contextlib.redirect_stderr(_SafeStderr(sys.stderr)):
        if name == "resnet50":
            from torchvision.models import ResNet50_Weights, resnet50

            model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            model.fc = torch.nn.Identity()  # keep 2048-d pooled features
            dim = 2048
            preprocess = transforms.Compose([
                transforms.Resize(232),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])

        elif name in {"dinov2", "dinov2_vits14"}:
            if DINOV2_REF == "main":
                warnings.warn(
                    "DINOv2 is being loaded from an unpinned 'main'. Results produced "
                    "this way are not reproducible if upstream changes. Set "
                    "leakaudit.embeddings.DINOV2_REF to a commit SHA before publishing "
                    "any number computed with this backbone.",
                    stacklevel=2,
                )
            try:
                model = torch.hub.load(f"facebookresearch/dinov2:{DINOV2_REF}",
                                       "dinov2_vits14", trust_repo=True)
            except Exception as error:  # network, proxy, or torch.hub cache problems
                raise RuntimeError(
                    "Could not load DINOv2 via torch.hub "
                    f"({type(error).__name__}: {error}). It needs to download ~90 MB on "
                    "first use. Pre-fetch it once from a terminal with:\n"
                    "  python -c \"import torch; "
                    "torch.hub.load('facebookresearch/dinov2','dinov2_vits14')\"\n"
                    "then re-run. Until then use --backbone resnet50."
                ) from error
            dim = 384
            preprocess = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])

        else:
            raise ValueError(f"unknown backbone {name!r}; expected 'resnet50' or 'dinov2'")

    return model.eval().to(dev), preprocess, dim


def compute_embeddings(
    imageset: ImageSet,
    backbone: str = "resnet50",
    batch_size: int = 64,
    device: str | None = None,
    cache_dir: str | Path | None = ".leakaudit_cache",
    show_progress: bool = True,
    amp: bool = False,
) -> np.ndarray:
    """L2-normalised feature vectors, shape ``(N, D)`` float32.

    Because the vectors are unit-norm, cosine similarity is a plain inner product.

    ``amp`` (float16 autocast) is **off by default**, deliberately. Some GPUs return
    non-finite activations from fp16 convolution paths for particular batch shapes --
    observed on a GTX 1650 (TU117, no tensor cores), where a batch of 20 produced all-NaN
    features while a batch of 10 was fine. NaN features silently become zero similarity,
    which this tool would then report as *no contamination found*: a confident, wrong,
    and completely invisible answer. Correctness beats the speedup.

    Every batch is checked for finiteness regardless. If an fp16 batch comes back bad it
    is recomputed in fp32 with a warning; if fp32 is also bad, we raise rather than
    return numbers nobody should trust.
    """
    import torch
    import torch.nn.functional as F
    import torchvision

    from ._cache import cache_path

    path = cache_path(cache_dir, imageset, backbone, torch=torch.__version__,
                      torchvision=torchvision.__version__)
    if path is not None and path.exists():
        return np.load(path)

    model, preprocess, dim = load_backbone(backbone, device)
    dev = _resolve_device(device)
    use_amp = amp and dev.type == "cuda"

    out = np.empty((len(imageset), dim), dtype=np.float32)
    starts = range(0, len(imageset), batch_size)
    if show_progress:
        starts = tqdm(starts, desc=f"embed [{imageset.name}]", unit="batch")

    with torch.no_grad():
        for start in starts:
            stop = min(start + batch_size, len(imageset))
            batch = torch.stack(
                [preprocess(imageset.load(i)) for i in range(start, stop)]
            ).to(dev)

            if use_amp:
                with torch.autocast(device_type=dev.type, dtype=torch.float16):
                    features = model(batch)
                if not torch.isfinite(features).all():
                    warnings.warn(
                        f"Non-finite features from the fp16 path for images "
                        f"{start}-{stop}; recomputing this batch in fp32. Consider "
                        f"amp=False for this GPU.",
                        stacklevel=2,
                    )
                    features = model(batch)
            else:
                features = model(batch)

            if not torch.isfinite(features).all():
                raise RuntimeError(
                    f"Backbone {backbone!r} produced non-finite features for images "
                    f"{start}-{stop} in fp32. Refusing to return them: NaN features "
                    f"score as zero similarity, which would be reported as 'no "
                    f"contamination found'."
                )

            out[start:stop] = F.normalize(features.float(), p=2, dim=1).cpu().numpy()

    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, out)
    return out


def cosine_matches(
    query_embeddings: np.ndarray,
    reference_embeddings: np.ndarray,
    min_similarity: float = 0.80,
    top_k: int = 5,
    chunk_size: int = 512,
    device: str | None = None,
    show_progress: bool = True,
) -> list[tuple[int, int, float]]:
    """Nearest reference neighbours for each query above ``min_similarity``.

    Returns ``(query_index, reference_index, similarity)`` triples, at most ``top_k``
    per query, most similar first.

    Uses faiss when installed, otherwise a chunked torch matmul (GPU if available).
    The permissive default floor is intentional -- see :func:`leakaudit.hashing.hamming_matches`.
    """
    try:
        import faiss  # noqa: F401

        return _cosine_matches_faiss(
            query_embeddings, reference_embeddings, min_similarity, top_k, show_progress
        )
    except ImportError:
        return _cosine_matches_torch(
            query_embeddings, reference_embeddings, min_similarity, top_k,
            chunk_size, device, show_progress,
        )


def _cosine_matches_faiss(queries, references, min_similarity, top_k, show_progress):
    import faiss

    index = faiss.IndexFlatIP(references.shape[1])  # inner product == cosine on unit vectors
    index.add(np.ascontiguousarray(references, dtype=np.float32))
    similarities, indices = index.search(np.ascontiguousarray(queries, dtype=np.float32), top_k)

    matches = []
    for query_index in range(len(queries)):
        neighbours = zip(similarities[query_index], indices[query_index], strict=True)
        for similarity, reference_index in neighbours:
            if reference_index < 0 or similarity < min_similarity:
                continue
            matches.append((query_index, int(reference_index), float(similarity)))
    return matches


def _cosine_matches_torch(queries, references, min_similarity, top_k,
                          chunk_size, device, show_progress):
    import torch

    dev = _resolve_device(device)
    reference_tensor = torch.from_numpy(np.ascontiguousarray(references)).to(dev)
    k = min(top_k, len(references))

    matches = []
    starts = range(0, len(queries), chunk_size)
    if show_progress:
        starts = tqdm(starts, desc="cosine scan", unit="chunk")

    for start in starts:
        block = torch.from_numpy(
            np.ascontiguousarray(queries[start:start + chunk_size])
        ).to(dev)
        similarities = block @ reference_tensor.T
        top_similarities, top_indices = similarities.topk(k, dim=1)
        top_similarities = top_similarities.cpu().numpy()
        top_indices = top_indices.cpu().numpy()

        for row in range(len(top_indices)):
            neighbours = zip(top_similarities[row], top_indices[row], strict=True)
            for similarity, reference_index in neighbours:
                if similarity < min_similarity:
                    break  # topk is sorted descending, so the rest are lower too
                matches.append((start + row, int(reference_index), float(similarity)))

    return matches


def open_pair(query: ImageSet, reference: ImageSet, pair) -> tuple[Image.Image, Image.Image]:
    """Load both images of a flagged pair, for visual verification."""
    return query.load(pair.query_index), reference.load(pair.reference_index)
