"""Streamlit front end: point it at any dataset and audit it.

Launch with ``leakaudit app`` (needs ``pip install leakaudit[app]``).

Two ways in:

* **Local folders** -- type or paste the paths. Nothing is copied, so this handles
  datasets of any size and is the sensible choice for real work.
* **Upload a ZIP** -- convenient for small datasets and for trying the tool on a machine
  where the data is not already local. Browsers are poor at moving tens of thousands of
  files, so this is capped deliberately.

The UI deliberately refuses to show a contamination number before showing the calibration
that produced it, and never shows one without the "these are candidates, not verified
leakage" warning attached. Those two rules are the whole reason this project exists; a
friendly interface is not a licence to drop them.
"""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import streamlit as st

# Absolute imports, not relative: `streamlit run app.py` executes this file as a
# top-level script with no parent package, so `from .detect import ...` raises
# ImportError. This is the documented way to launch the UI, so it has to work.
from leakaudit.detect import audit
from leakaudit.evaluate import measure_inflation
from leakaudit.imageset import IMAGE_EXTENSIONS, ImageSet, load_split_pair
from leakaudit.report import write_report
from leakaudit.verify import write_verification_sheet

MAX_UPLOAD_MB = 500


def _find_split_dirs(root: Path) -> tuple[Path | None, Path | None]:
    """Locate train/test directories inside an extracted archive."""
    train = test = None
    for path in [root, *root.iterdir()] if root.is_dir() else []:
        if not path.is_dir():
            continue
        for child in path.iterdir():
            if not child.is_dir():
                continue
            name = child.name.lower()
            if train is None and name in {"train", "training"}:
                train = child
            elif test is None and name in {"test", "testing", "val", "validation"}:
                test = child
    return train, test


def _count_images(directory: Path) -> int:
    return sum(1 for p in directory.rglob("*")
               if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def _load_from_folders(train_path: str, test_path: str):
    train_dir, test_dir = Path(train_path), Path(test_path)
    for label, directory in (("Train", train_dir), ("Test", test_dir)):
        if not directory.is_dir():
            st.error(f"{label} folder not found: `{directory}`")
            return None
        if _count_images(directory) == 0:
            st.error(f"{label} folder contains no images: `{directory}`")
            return None
    try:
        return load_split_pair(train_dir, test_dir)
    except ValueError:
        # No class subdirectories -- flat layout is fine, just unlabelled.
        return (
            ImageSet.from_directory(train_dir, "train", labels_from_subdirs=False),
            ImageSet.from_directory(test_dir, "test", labels_from_subdirs=False),
        )


def _load_from_zip(uploaded):
    if uploaded.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"Archive is {uploaded.size / 1e6:.0f} MB; the limit is {MAX_UPLOAD_MB} MB. "
                 "Use the Local folders option for datasets this size.")
        return None

    workdir = Path(tempfile.mkdtemp(prefix="leakaudit_"))
    with zipfile.ZipFile(uploaded) as archive:
        archive.extractall(workdir)

    train_dir, test_dir = _find_split_dirs(workdir)
    if train_dir is None or test_dir is None:
        st.error("Could not find `train/` and `test/` folders inside the archive. "
                 "Expected a layout like `dataset/train/...` and `dataset/test/...`.")
        shutil.rmtree(workdir, ignore_errors=True)
        return None

    st.success(f"Extracted {_count_images(train_dir):,} train and "
               f"{_count_images(test_dir):,} test images")
    return _load_from_folders(str(train_dir), str(test_dir))


def _sidebar() -> dict:
    # Query parameters make a run reproducible from a link:
    #   ?train=data/demo/train&test=data/demo/test&backbone=dinov2&run=1
    params = st.query_params

    st.sidebar.header("Data")
    source = st.sidebar.radio("Source", ["Local folders", "Upload ZIP"],
                              help="Local folders handle datasets of any size.")

    train_path = test_path = uploaded = None
    if source == "Local folders":
        train_path = st.sidebar.text_input("Train folder", placeholder="data/train",
                                           value=params.get("train", ""))
        test_path = st.sidebar.text_input("Test folder", placeholder="data/test",
                                          value=params.get("test", ""))
    else:
        uploaded = st.sidebar.file_uploader(
            f"ZIP with train/ and test/ (max {MAX_UPLOAD_MB} MB)", type="zip"
        )

    st.sidebar.header("Detection")
    backbones = ["resnet50", "dinov2"]
    backbone = st.sidebar.selectbox(
        "Embedding backbone", backbones,
        index=backbones.index(params.get("backbone", "resnet50"))
        if params.get("backbone") in backbones else 0,
        help="DINOv2 judges instance identity far better. ResNet-50 is the reproducible "
             "default because its weights are versioned.",
    )
    hash_kind = st.sidebar.selectbox("Perceptual hash", ["phash", "dhash", "ahash", "whash"])
    top_k = st.sidebar.slider("Candidates kept per test image", 1, 50, 5,
                              help="Too low and true matches get crowded out by junk, "
                                   "which understates contamination.")
    budget = st.sidebar.select_slider(
        "False-positive budget", [0.001, 0.005, 0.01, 0.05, 0.10], value=0.01,
        format_func=lambda v: f"{v:.1%}",
        help="Thresholds are the loosest whose predicted false-positive rate stays under "
             "this. Nothing is hand-picked.",
    )
    batch_size = st.sidebar.slider("Batch size", 8, 256, 64, step=8)

    st.sidebar.header("Accuracy delta (optional)")
    st.sidebar.caption(
        "Upload predictions and labels as .npy, ordered to match the test set's sorted "
        "file paths. Misaligned arrays produce a meaningless delta and nothing can warn you."
    )
    predictions = st.sidebar.file_uploader("predictions.npy", type="npy")
    labels = st.sidebar.file_uploader("labels.npy", type="npy")

    return {
        "source": source, "train_path": train_path, "test_path": test_path,
        "uploaded": uploaded, "backbone": backbone, "hash_kind": hash_kind,
        "top_k": top_k, "budget": budget, "batch_size": batch_size,
        "predictions": predictions, "labels": labels,
        "autorun": params.get("run") in {"1", "true", "yes"},
    }


def _table_window(recommendation, size: int = 12) -> list[tuple]:
    """Rows of the calibration table worth showing.

    When a threshold was found, centre on it. When none was, show the *strictest* end --
    that is where the reader can see how far short the stage falls. Showing the loosest
    rows instead (all sitting at a 100% predicted false-positive rate) says nothing.
    Hamming tables run strict-to-loose; cosine tables run loose-to-strict.
    """
    table = recommendation.table
    if recommendation.threshold is None:
        return table[:size] if recommendation.kind == "hamming" else table[-size:]

    position = next((i for i, row in enumerate(table) if row[0] == recommendation.threshold), 0)
    start = max(0, position - 3)
    return table[start:start + size]


def _show_calibration(result, budget: float):
    st.subheader("1. Threshold calibration")
    st.caption(
        f"Each test image is compared against {len(result.reference_set):,} reference "
        "images, so even a tiny per-pair false-match probability becomes a near-certainty "
        "somewhere. Thresholds below are the loosest whose *upper confidence bound* keeps "
        f"the predicted false-positive rate under {budget:.1%}."
    )

    recommendations = result.recommend_thresholds(budget=budget)
    columns = st.columns(len(recommendations) or 1)
    thresholds = {}

    for column, (kind, recommendation) in zip(columns, recommendations.items(), strict=False):
        with column:
            if recommendation.threshold is None:
                st.error(f"**{kind}**: no threshold meets the budget. "
                         "This stage cannot be trusted on this dataset.")
            else:
                st.metric(f"{kind} threshold", recommendation.threshold,
                          f"{recommendation.expected_fp_rate:.2%} predicted FP")
            thresholds[kind] = recommendation.threshold
            window = _table_window(recommendation, size=12)
            st.dataframe(
                {"threshold": [row[0] for row in window],
                 "P upper": [f"{row[2]:.2e}" for row in window],
                 "predicted FP": [f"{row[3]:.2%}" for row in window]},
                hide_index=True, use_container_width=True,
            )

    st.warning(
        "**Calibration bounds false positives only -- it says nothing about recall.** "
        "A threshold strict enough to keep spurious matches near zero will also miss "
        "genuine duplicates, so the rate below is best read as a *lower bound on "
        "high-confidence contamination*. Use the sensitivity curve to see the trade-off, "
        "and the verification sheet to establish precision at whatever operating point "
        "you choose."
    )
    failed = tuple(kind for kind, value in thresholds.items() if value is None)
    return thresholds.get("hamming"), thresholds.get("cosine"), failed


def _show_contamination(result, max_hamming, min_cosine, stages_failed=()):
    st.subheader("2. Contamination")
    summary = result.summary(max_hamming, min_cosine)
    saturation = summary["top_k_saturation"]

    # A rate is only meaningful if the detector could actually operate. When calibration
    # had to disable a stage, or every query filled its candidate slots, a low number is
    # a false negative -- and presenting it as a headline is precisely the overconfident
    # reporting this tool exists to argue against.
    unusable = []
    if stages_failed:
        unusable.append(
            f"calibration could not find a usable threshold for: {', '.join(stages_failed)}"
        )
    if saturation["fraction_at_limit"] > 0.5:
        unusable.append(
            f"{saturation['fraction_at_limit']:.0%} of test images filled all "
            f"{saturation['top_k']} candidate slots, so real matches were truncated"
        )

    if unusable:
        st.error(
            "**No contamination rate is reported for this dataset.**\n\n"
            + "\n".join(f"- {reason}" for reason in unusable)
            + "\n\nA low number under these conditions would be a false negative, not a "
              "clean bill of health. What this actually means: the images are too similar "
              "to each other for these methods to separate 'same object' from 'same kind "
              "of object'.\n\n"
              "**Try, in order:** raise *Candidates kept per test image* well above "
              f"{saturation['top_k']}; switch the backbone to **dinov2**, which preserves "
              "instance identity far better than ImageNet features; and if the dataset is "
              "many shots of a few physical objects, note that the correct unit of "
              "analysis is the object, not the image -- which this tool does not yet "
              "support."
        )
        with st.expander("Show the raw numbers anyway (not a result)"):
            st.write(summary)
        return summary

    a, b, c, d = st.columns(4)
    a.metric("Test images", f"{summary['n_query']:,}")
    b.metric("Contaminated", f"{summary['contaminated_images']:,}")
    c.metric("Rate", f"{summary['contamination_rate']:.2%}")
    d.metric("Candidate pairs", f"{summary['candidate_pairs']:,}")

    stages = st.columns(3)
    stages[0].metric("Hash only", f"{summary['found_by_hash_only']:,}")
    stages[1].metric("Embedding only", f"{summary['found_by_embedding_only']:,}")
    stages[2].metric("Both", f"{summary['found_by_both']:,}")

    dominant = max(summary["found_by_hash_only"], summary["found_by_embedding_only"])
    if dominant > 3 * max(summary["found_by_both"], 1):
        st.warning(
            "One stage dominates the total and the two barely overlap. That is what a "
            "coincidence looks like -- on CIFAR-10 this pattern produced a number that "
            "matched the published figure while being mostly false positives. Verify pairs "
            "by hand before quoting anything."
        )

    saturation = summary["top_k_saturation"]
    if saturation["rate_is_lower_bound"]:
        st.warning(
            f"{saturation['queries_at_limit']:,} images "
            f"({saturation['fraction_at_limit']:.1%}) filled all "
            f"{saturation['top_k']} candidate slots, so true matches may have been "
            "truncated. **This rate is a lower bound.** Raise the candidate slider and "
            "confirm the number stops moving."
        )

    st.info(
        "Flagged pairs are **candidates, not verified leakage**. Telling 'the same object "
        "photographed twice' from 'two objects that look alike' needs human review -- "
        "download the verification sheet below."
    )
    return summary


def _show_sweeps(result):
    st.subheader("3. Threshold sensitivity")
    st.caption("No single threshold is defensible alone, so here is the whole curve.")
    left, right = st.columns(2)
    with left:
        sweep = result.sweep_cosine()
        st.line_chart({"cosine threshold": [t for t, _ in sweep],
                       "contamination": [r for _, r in sweep]},
                      x="cosine threshold", y="contamination")
    with right:
        sweep = result.sweep_hamming()
        st.line_chart({"hamming threshold": [t for t, _ in sweep],
                       "contamination": [r for _, r in sweep]},
                      x="hamming threshold", y="contamination")


def _show_pairs(result, max_hamming, min_cosine, limit=24):
    st.subheader("4. Flagged pairs")
    pairs = result.pairs(max_hamming, min_cosine, limit=limit)
    if not pairs:
        st.success("Nothing flagged at these thresholds.")
        return

    st.caption(f"Strongest {len(pairs)}. Left: test image. Right: the training image "
               "it matched.")
    for row_start in range(0, len(pairs), 4):
        for column, pair in zip(st.columns(4), pairs[row_start:row_start + 4], strict=False):
            with column:
                st.image(
                    [result.query_set.load(pair.query_index),
                     result.reference_set.load(pair.reference_index)],
                    width=88,
                )
                cosine = "--" if pair.cosine_similarity is None else f"{pair.cosine_similarity:.3f}"
                hamming = "--" if pair.hamming_distance is None else pair.hamming_distance
                st.caption(f"cos {cosine} / ham {hamming}")


def _show_inflation(result, config, max_hamming, min_cosine):
    if not (config["predictions"] and config["labels"]):
        return None
    try:
        report = measure_inflation(
            result, np.load(config["predictions"]), np.load(config["labels"]),
            max_hamming=max_hamming, min_cosine=min_cosine,
        )
    except ValueError as error:
        st.error(f"Could not measure inflation: {error}")
        return None

    st.subheader("5. Accuracy inflation")
    a, b, c = st.columns(3)
    a.metric("Reported", f"{report.score_reported:.2%}")
    b.metric("Corrected", f"{report.score_corrected:.2%}")
    c.metric("Delta", f"{report.delta * 100:+.2f} pts")
    st.caption(
        f"{report.confidence:.0%} paired bootstrap over {report.n_bootstrap:,} resamples. "
        f"Score on the contaminated subset: {report.score_on_contaminated:.2%}."
    )
    if report.delta_is_significant:
        st.success("The interval for the delta excludes zero.")
    else:
        st.info(
            "The interval for the delta **includes zero**. Contamination was detected, "
            "but this evaluation does not show it inflating the score. That is a real "
            "result -- report it as such."
        )
    return report


def main() -> None:
    st.set_page_config(page_title="leakaudit", page_icon="*", layout="wide")
    st.title("leakaudit")
    st.caption("Is your test set actually unseen? Point this at any train/test split "
               "and measure it.")

    config = _sidebar()
    ready = bool(
        (config["source"] == "Local folders" and config["train_path"] and config["test_path"])
        or (config["source"] == "Upload ZIP" and config["uploaded"])
    )
    clicked = st.sidebar.button("Run audit", type="primary", disabled=not ready)
    if not (clicked or (config["autorun"] and ready)):
        if not ready:
            st.info("Choose a data source in the sidebar to begin.")
        return

    loaded = (_load_from_zip(config["uploaded"]) if config["source"] == "Upload ZIP"
              else _load_from_folders(config["train_path"], config["test_path"]))
    if loaded is None:
        return
    train_set, test_set = loaded

    st.write(f"Auditing **{len(test_set):,}** test images against "
             f"**{len(train_set):,}** training images.")

    with st.status("Running audit...", expanded=True) as status:
        result = audit(
            test_set, train_set,
            hash_kind=config["hash_kind"], backbone=config["backbone"],
            top_k=config["top_k"], batch_size=config["batch_size"],
            show_progress=False,
            on_stage=lambda message: status.update(label=message),
        )
        status.update(label="Audit complete", state="complete")

    max_hamming, min_cosine, stages_failed = _show_calibration(result, config["budget"])
    if max_hamming is None and min_cosine is None:
        st.error("Neither stage meets the false-positive budget on this dataset. "
                 "Raise the budget deliberately, or treat this data as unauditable "
                 "by these methods.")
        return

    _show_contamination(result, max_hamming, min_cosine, stages_failed)
    _show_sweeps(result)
    _show_pairs(result, max_hamming, min_cosine)
    inflation = _show_inflation(result, config, max_hamming, min_cosine)

    st.subheader("6. Take it away")
    outdir = Path(tempfile.mkdtemp(prefix="leakaudit_out_"))
    report_path = write_report(result, outdir / "report.html", inflation=inflation,
                               max_hamming=max_hamming, min_cosine=min_cosine)
    left, right = st.columns(2)
    left.download_button("Download audit report (HTML)", report_path.read_bytes(),
                         "leakaudit_report.html", "text/html")
    try:
        verify_path = write_verification_sheet(result, outdir / "verify.html", n=200,
                                               max_hamming=max_hamming,
                                               min_cosine=min_cosine)
        right.download_button("Download verification sheet (HTML)",
                              verify_path.read_bytes(), "leakaudit_verify.html", "text/html")
        st.caption("Label the sheet, then run `leakaudit verify --labelled <file>.csv` "
                   "to turn it into a precision estimate with a confidence interval.")
    except ValueError:
        right.info("Nothing flagged, so there is nothing to verify.")


if __name__ == "__main__":
    main()
