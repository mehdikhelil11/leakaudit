"""Export a small ImageFolder dataset for exercising the UI.

This is a **demo fixture, not a benchmark**. It is a CIFAR-10 subset deliberately
constructed to contain known near-duplicate pairs, so the interface has something to
display within a minute or two rather than requiring a 20-minute full run. Any
contamination rate measured on it is a property of how it was built and means nothing
about CIFAR-10.

    python experiments/export_demo_subset.py --out data/demo
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                 "dog", "frog", "horse", "ship", "truck"]


def write_split(images, labels, indices, root: Path) -> int:
    for class_name in CIFAR_CLASSES:
        (root / class_name).mkdir(parents=True, exist_ok=True)
    for index in indices:
        Image.fromarray(images[index]).save(
            root / CIFAR_CLASSES[int(labels[index])] / f"{int(index):05d}.png"
        )
    return len(indices)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/demo")
    parser.add_argument("--pairs", type=str, default="results/cifar10/pairs.npz",
                        help="audit output used to locate known duplicate pairs")
    parser.add_argument("--min-cosine", type=float, default=0.95)
    parser.add_argument("--filler-train", type=int, default=2000)
    parser.add_argument("--filler-test", type=int, default=400)
    args = parser.parse_args()

    from torchvision.datasets import CIFAR10

    train = CIFAR10(root="data", train=True, download=True)
    test = CIFAR10(root="data", train=False, download=True)
    train_images = np.array(train.data, dtype=np.uint8)
    test_images = np.array(test.data, dtype=np.uint8)
    train_labels = np.array(train.targets)
    test_labels = np.array(test.targets)

    stored = np.load(args.pairs, allow_pickle=True)
    cosine = stored["cosine"]
    keep = ~np.isnan(cosine) & (cosine >= args.min_cosine)
    pair_test = np.unique(stored["query_indices"][keep])
    pair_train = np.unique(stored["reference_indices"][keep])
    print(f"{len(pair_test)} known-duplicate test images and their "
          f"{len(pair_train)} training matches")

    rng = np.random.default_rng(0)
    filler_train = rng.choice(np.setdiff1d(np.arange(len(train_images)), pair_train),
                              args.filler_train, replace=False)
    filler_test = rng.choice(np.setdiff1d(np.arange(len(test_images)), pair_test),
                             args.filler_test, replace=False)

    out = Path(args.out)
    n_train = write_split(train_images, train_labels,
                          np.concatenate([pair_train, filler_train]), out / "train")
    n_test = write_split(test_images, test_labels,
                         np.concatenate([pair_test, filler_test]), out / "test")

    print(f"\nWrote {n_train:,} train and {n_test:,} test images to {out}/")
    print("Reminder: a constructed fixture. Do not quote its contamination rate.")


if __name__ == "__main__":
    main()
