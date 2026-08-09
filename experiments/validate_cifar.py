"""Milestone 1: validate the detector against a published result.

CIFAR-10 and CIFAR-100 are the right first datasets precisely because the answer is
already known. Barz & Denzler ("Do We Train on Test Data? Purging CIFAR of
Near-Duplicates", 2020, https://arxiv.org/abs/1902.00423) hand-audited both test sets
and released the de-duplicated ciFAIR splits.

If leakaudit lands in the same ballpark, the detector works and every later dataset is
credible. If it does not, stop and fix the detector -- do not go audit ten more datasets
with a broken instrument.

    python experiments/validate_cifar.py --dataset cifar10
    python experiments/validate_cifar.py --dataset cifar100 --backbone dinov2

NOTE: confirm the reference percentages below against the paper before quoting them
anywhere public. They are here as a sanity target, not as an authority.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from leakaudit import ImageSet, audit, write_report, write_verification_sheet

# Approximate published near-duplicate rates in the CIFAR *test* sets. Verify before citing.
PUBLISHED_REFERENCE = {
    "cifar10": 0.032,
    "cifar100": 0.100,
}


def load_cifar(name: str, root: str = "data") -> tuple[ImageSet, ImageSet]:
    from torchvision.datasets import CIFAR10, CIFAR100

    dataset_class = {"cifar10": CIFAR10, "cifar100": CIFAR100}[name]
    train = dataset_class(root=root, train=True, download=True)
    test = dataset_class(root=root, train=False, download=True)

    return (
        ImageSet.from_arrays(np.array(test.data, dtype=np.uint8), f"{name}-test",
                             labels=np.array(test.targets)),
        ImageSet.from_arrays(np.array(train.data, dtype=np.uint8), f"{name}-train",
                             labels=np.array(train.targets)),
    )


def save_pair_montage(result, path: Path, n: int = 24, seed: int = 0,
                      max_hamming: int = 8, min_cosine: float = 0.95) -> Path | None:
    """Write a grid of flagged test/train pairs so a human can check them by eye.

    Every contamination number this project publishes should ship next to one of these.
    A percentage is an assertion; a side-by-side grid is evidence.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed, skipping montage)")
        return None

    pairs = result.sample_pairs(n, seed=seed, max_hamming=max_hamming, min_cosine=min_cosine)
    if not pairs:
        print("  (no flagged pairs to visualise)")
        return None

    rows = len(pairs)
    fig, axes = plt.subplots(rows, 2, figsize=(3.2, 1.5 * rows))
    axes = np.atleast_2d(axes)

    for row, pair in enumerate(pairs):
        axes[row, 0].imshow(result.query_set.load(pair.query_index))
        axes[row, 1].imshow(result.reference_set.load(pair.reference_index))
        similarity = "--" if pair.cosine_similarity is None else f"{pair.cosine_similarity:.3f}"
        distance = "--" if pair.hamming_distance is None else str(pair.hamming_distance)
        axes[row, 0].set_ylabel(f"cos {similarity}\nham {distance}", fontsize=6, rotation=0,
                                labelpad=24, va="center")
        for column in (0, 1):
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])

    axes[0, 0].set_title("test", fontsize=8)
    axes[0, 1].set_title("train", fontsize=8)
    fig.suptitle(f"{result.query_set.name}: flagged pairs", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    parser.add_argument("--backbone", default="resnet50", choices=["resnet50", "dinov2"])
    parser.add_argument("--hash-kind", default="phash", choices=["phash", "dhash", "ahash"])
    parser.add_argument("--max-hamming", type=int, default=8)
    parser.add_argument("--min-cosine", type=float, default=0.95)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None,
                        help="use only the first N images of each split (smoke test)")
    parser.add_argument("--budget", type=float, default=0.01,
                        help="predicted false-positive rate allowed when calibrating")
    parser.add_argument("--verify-n", type=int, default=200,
                        help="pairs to sample into the hand-verification sheet")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    print(f"\n=== leakaudit validation: {args.dataset} ===\n")
    test_set, train_set = load_cifar(args.dataset)

    if args.limit:
        test_set = test_set.subset(np.arange(min(args.limit, len(test_set))))
        train_set = train_set.subset(np.arange(min(args.limit * 5, len(train_set))))
        print(f"SMOKE TEST: {len(test_set)} test vs {len(train_set)} train images\n")

    result = audit(test_set, train_set, hash_kind=args.hash_kind, backbone=args.backbone,
                   batch_size=args.batch_size)

    summary = result.summary(args.max_hamming, args.min_cosine)
    print("\n--- summary ---")
    for key, value in summary.items():
        print(f"  {key}: {value}")

    print("\n--- threshold calibration (false-positive budget) ---")
    recommended = result.recommend_thresholds(budget=args.budget)
    for recommendation in recommended.values():
        print(recommendation)
        print()

    calibrated = result.calibrated_rate(budget=args.budget)
    print(f"  contamination at calibrated thresholds "
          f"(hamming<={calibrated['max_hamming']}, cos>={calibrated['min_cosine']}):")
    print(f"    hash stage alone:      {calibrated['rate_hash_only']:7.2%}")
    print(f"    embedding stage alone: {calibrated['rate_embedding_only']:7.2%}")
    print(f"    combined:              {calibrated['rate_combined']:7.2%}")

    measured = summary["contamination_rate"]
    reference = PUBLISHED_REFERENCE[args.dataset]
    print("\n--- validation against published reference ---")

    if args.limit:
        # The published rate is measured against the *full* training set. Searching a
        # fraction of it finds a proportional fraction of the duplicates, so comparing
        # the two directly is meaningless -- a smoke test that finds nothing is passing.
        coverage = len(train_set) / 50_000
        expected = reference * coverage * len(test_set)
        print(f"  leakaudit:  {measured:.2%} ({summary['contaminated_images']} images)")
        print(f"  SMOKE TEST -- searching {coverage:.1%} of the training set, so roughly")
        print(f"  {expected:.2f} contaminated test images are expected here, not "
              f"{reference:.1%} of {len(test_set)}.")
        print("  No verdict from a subset run. Re-run without --limit for the real check.")
    else:
        combined = calibrated["rate_combined"]
        print(f"  at defaults (hamming<={args.max_hamming}, cos>={args.min_cosine}): "
              f"{measured:.2%}")
        print(f"  at calibrated thresholds:                    {combined:.2%}")
        print(f"  published (hand-verified):                  ~{reference:.2%}")

        # A matching aggregate is not evidence. The first CIFAR-10 run hit 1.21x the
        # published figure while three quarters of its flags came from one stage and were
        # visibly wrong. So the verdict now requires the stages to corroborate each other.
        hash_rate = calibrated["rate_hash_only"]
        embedding_rate = calibrated["rate_embedding_only"]
        dominant = max(hash_rate, embedding_rate)
        agreement = min(hash_rate, embedding_rate) / dominant if dominant else 0.0
        in_range = combined and 0.5 <= combined / reference <= 2.0

        print(f"\n  stage agreement: hash {hash_rate:.2%} vs embedding "
              f"{embedding_rate:.2%} (ratio {agreement:.2f})")
        if in_range and agreement >= 0.25:
            print("  VERDICT: right magnitude AND both stages corroborate. Detector looks sound.")
        elif in_range:
            print("  VERDICT: WITHHELD. The total is in range but one stage dominates,")
            print("  which is what a coincidence looks like. Verify pairs by hand before")
            print("  quoting this number.")
        else:
            print("  VERDICT: outside the expected range. Inspect the pairs.")
        print("  Either way this is a detector check, not a verified contamination rate.")

    peak = max(rate for _, rate in result.sweep_cosine())
    if peak == 0.0:
        print("\n  WARNING: no pairs cleared even the loosest cosine threshold. Either the")
        print("  splits really are clean, or the backbone is a poor similarity judge here.")
    elif summary["contamination_rate"] == 0.0:
        print(f"\n  NOTE: nothing clears cos>={args.min_cosine}, but the sweep peaks at "
              f"{peak:.2%}.")
        print("  Similarity scores are backbone- and dataset-dependent; a threshold tuned")
        print("  on one pairing does not transfer to another. Read the curve below before")
        print("  settling on a threshold for this dataset.")

    print("\n--- cosine threshold sensitivity ---")
    for threshold, rate in result.sweep_cosine():
        if round(threshold * 100) % 2 == 0:
            print(f"  cos >= {threshold:.2f}   contamination {rate:6.2%}")

    out_dir = Path(args.out) / args.dataset
    result.save(out_dir / "pairs.npz")
    (out_dir / "summary.json").write_text(json.dumps({
        "summary": summary,
        "published_reference": reference,
        "cosine_sweep": result.sweep_cosine(),
        "hamming_sweep": result.sweep_hamming(),
        "config": result.config,
    }, indent=2))

    montage = save_pair_montage(result, out_dir / "flagged_pairs.png",
                                max_hamming=args.max_hamming, min_cosine=args.min_cosine)
    print(f"\nWrote {out_dir}/summary.json and pairs.npz")
    if montage:
        print(f"Wrote {montage}  <-- LOOK AT THIS before believing any number above.")

    if summary["contaminated_images"]:
        write_report(result, out_dir / "report.html",
                     max_hamming=args.max_hamming, min_cosine=args.min_cosine)
        write_verification_sheet(result, out_dir / "verify.html", n=args.verify_n,
                                 max_hamming=args.max_hamming, min_cosine=args.min_cosine)
        print(f"Wrote {out_dir}/report.html")
        print(f"Wrote {out_dir}/verify.html  <-- label these, then: "
              f"leakaudit verify --labelled verify.csv")


if __name__ == "__main__":
    main()
