"""Command-line interface.

    leakaudit audit --train data/train --test data/test --report out.html
    leakaudit audit --train data/train --test data/test \\
                    --predictions preds.npy --labels labels.npy
    leakaudit audit --train data/train --test data/test --verify-sheet verify/sheet.html
    leakaudit verify --labelled verify/sheet.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from .detect import audit as run_audit
from .evaluate import measure_inflation
from .imageset import load_split_pair
from .report import write_report
from .verify import load_verification, verification_precision, write_verification_sheet

app = typer.Typer(add_completion=False, help=__doc__)
console = Console()


@app.command()
def audit(
    train: Path = typer.Option(..., "--train", help="Directory of training images"),
    test: Path = typer.Option(..., "--test", help="Directory of test images"),
    backbone: str = typer.Option("resnet50", help="Embedding backbone: resnet50 or dinov2"),
    hash_kind: str = typer.Option("phash", help="Perceptual hash: phash, dhash, ahash, whash"),
    max_hamming: int = typer.Option(
        None, help="Hash distance threshold. Omit to calibrate it from --budget."
    ),
    min_cosine: float = typer.Option(
        None, help="Embedding similarity threshold. Omit to calibrate it from --budget."
    ),
    budget: float = typer.Option(
        0.01, help="Predicted false-positive rate allowed when calibrating thresholds"
    ),
    top_k: int = typer.Option(5, help="Candidate matches retained per test image"),
    batch_size: int = typer.Option(64, help="Embedding batch size"),
    device: str = typer.Option(None, help="cuda / cpu (auto-detected by default)"),
    predictions: Path = typer.Option(
        None, help=".npy of model predictions on the test split (enables the accuracy delta)"
    ),
    labels: Path = typer.Option(None, help=".npy of ground-truth test labels"),
    report: Path = typer.Option(None, "--report", help="Write a self-contained HTML report"),
    verify_sheet: Path = typer.Option(
        None, help="Write an HTML sheet for hand-labelling a sample of flagged pairs"
    ),
    verify_n: int = typer.Option(200, help="Pairs to sample into the verification sheet"),
    json_out: Path = typer.Option(None, "--json", help="Write the full report as JSON"),
    no_cache: bool = typer.Option(False, help="Recompute hashes and embeddings from scratch"),
) -> None:
    """Audit a train/test split for near-duplicate contamination."""
    train_set, test_set = load_split_pair(train, test)
    console.print(
        f"[bold]{len(test_set)}[/] test vs [bold]{len(train_set)}[/] train images\n"
    )

    result = run_audit(
        test_set, train_set,
        hash_kind=hash_kind, backbone=backbone, top_k=top_k,
        batch_size=batch_size, device=device,
        cache_dir=None if no_cache else ".leakaudit_cache",
    )
    # Thresholds are calibrated per dataset unless the caller overrides them. Shipping a
    # fixed default is what produced a confident, meaningless 3.87% on CIFAR-10: at
    # hamming<=8 the predicted false-positive rate there is 6.27%.
    if max_hamming is None and min_cosine is None:
        recommendations = result.recommend_thresholds(budget=budget)
        console.print(f"[bold]Calibrating thresholds[/] to a {budget:.1%} "
                      "false-positive budget\n")
        for recommendation in recommendations.values():
            console.print(str(recommendation).split("\n")[0])
            if recommendation.threshold is None:
                console.print(f"  [red]{recommendation.kind} stage disabled for this "
                              "dataset.[/]")
        max_hamming = getattr(recommendations.get("hamming"), "threshold", None)
        min_cosine = getattr(recommendations.get("cosine"), "threshold", None)
        console.print()
        if max_hamming is None and min_cosine is None:
            console.print("[red]Neither stage can meet the budget on this dataset.[/] "
                          "Raise --budget deliberately, or treat this data as unauditable "
                          "by these methods.")
            raise typer.Exit(code=1)

    summary = result.summary(max_hamming, min_cosine)

    table = Table(title="Contamination summary", show_header=False, title_justify="left")
    table.add_column(style="dim")
    table.add_column(style="bold")
    table.add_row("Test images", f"{summary['n_query']:,}")
    table.add_row("Contaminated", f"{summary['contaminated_images']:,}")
    table.add_row("Contamination rate", f"{summary['contamination_rate']:.2%}")
    table.add_row("Found by hash only", f"{summary['found_by_hash_only']:,}")
    table.add_row("Found by embedding only", f"{summary['found_by_embedding_only']:,}")
    table.add_row("Found by both", f"{summary['found_by_both']:,}")
    console.print(table)

    saturation = summary["top_k_saturation"]
    if saturation["rate_is_lower_bound"]:
        console.print(
            f"\n[yellow]{saturation['queries_at_limit']:,} images "
            f"({saturation['fraction_at_limit']:.1%}) filled all {saturation['top_k']} "
            "candidate slots.[/] True matches may have been truncated, so the rate above "
            f"is a LOWER BOUND. Re-run with --top-k {top_k * 2} and check it stops moving."
        )

    sweep = Table(title="\nCosine threshold sensitivity", title_justify="left")
    sweep.add_column("min cosine")
    sweep.add_column("contamination", justify="right")
    for threshold, rate in result.sweep_cosine():
        if round(threshold * 100) % 2 == 0:
            sweep.add_row(f"{threshold:.2f}", f"{rate:.2%}")
    console.print(sweep)

    inflation = None
    if (predictions is None) != (labels is None):
        raise typer.BadParameter("--predictions and --labels must be given together")
    if predictions is not None:
        inflation = measure_inflation(
            result, np.load(predictions), np.load(labels),
            max_hamming=max_hamming, min_cosine=min_cosine,
        )
        console.print("\n[bold]Accuracy inflation[/]")
        console.print(str(inflation))

    console.print(
        "\n[yellow]Before quoting any number above:[/] hand-check a sample of flagged "
        "pairs. Similar-looking is not the same as same-instance, and that distinction "
        "is this tool's main failure mode. Use --verify-sheet."
    )

    if report:
        write_report(result, report, inflation=inflation,
                     max_hamming=max_hamming, min_cosine=min_cosine)
        console.print(f"\nWrote {report}")

    if verify_sheet:
        write_verification_sheet(result, verify_sheet, n=verify_n,
                                 max_hamming=max_hamming, min_cosine=min_cosine)
        console.print(f"Wrote {verify_sheet} -- label it, then run `leakaudit verify`")

    if json_out:
        payload = {
            "summary": summary,
            "cosine_sweep": result.sweep_cosine(),
            "hamming_sweep": result.sweep_hamming(),
            "config": result.config,
        }
        if inflation is not None:
            payload["inflation"] = inflation.as_dict()
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(payload, indent=2))
        console.print(f"Wrote {json_out}")


@app.command()
def app_ui(
    port: int = typer.Option(8501, help="Port to serve the UI on"),
) -> None:
    """Launch the browser UI for auditing any dataset (needs `pip install leakaudit[app]`)."""
    import subprocess
    import sys
    from pathlib import Path as _Path

    try:
        import streamlit  # noqa: F401
    except ImportError:
        console.print("[red]Streamlit is not installed.[/] Run: "
                      "[bold]pip install 'leakaudit[app]'[/]")
        raise typer.Exit(code=1) from None

    script = _Path(__file__).parent / "app.py"
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(script),
         "--server.port", str(port), "--server.headless", "true"],
        check=False,
    )


@app.command()
def verify(
    labelled: Path = typer.Option(..., help="CSV downloaded from the verification sheet"),
    confidence: float = typer.Option(0.95, help="Confidence level for the interval"),
) -> None:
    """Turn hand-labelled pairs into a precision estimate with a confidence interval."""
    rows = load_verification(labelled)
    console.print(str(verification_precision(rows, confidence=confidence)))


if __name__ == "__main__":
    app()
