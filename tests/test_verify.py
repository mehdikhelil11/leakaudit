"""Tests for the human-verification workflow, the report, and the CLI wiring."""

from __future__ import annotations

import numpy as np
import pytest

from leakaudit.detect import AuditResult
from leakaudit.imageset import ImageSet
from leakaudit.report import write_report
from leakaudit.verify import (
    apply_precision_correction,
    load_verification,
    verification_precision,
    write_verification_sheet,
)


def _arrays(n: int, seed: int = 0) -> np.ndarray:
    coarse = np.random.default_rng(seed).integers(0, 255, (n, 4, 4, 3), dtype=np.uint8)
    return np.repeat(np.repeat(coarse, 8, axis=1), 8, axis=2)


@pytest.fixture
def result() -> AuditResult:
    n = 12
    return AuditResult(
        query_set=ImageSet.from_arrays(_arrays(n, 0), "q"),
        reference_set=ImageSet.from_arrays(_arrays(n, 1), "r"),
        query_indices=np.arange(n, dtype=np.int64),
        reference_indices=np.arange(n, dtype=np.int64),
        hamming=np.zeros(n, dtype=np.int16),
        cosine=np.linspace(0.90, 0.999, n).astype(np.float32),
        config={"top_k": 5, "backbone": "resnet50", "hash_kind": "phash"},
    )


def _rows(same: int, similar: int, unsure: int = 0, cosine: float = 0.97) -> list[dict]:
    rows = []
    for verdict, count in (("same", same), ("similar", similar), ("unsure", unsure)):
        rows += [{"verdict": verdict, "cosine": str(cosine)} for _ in range(count)]
    return rows


def test_precision_counts_and_interval():
    precision = verification_precision(_rows(same=90, similar=10))
    assert precision.n_labelled == 100
    assert precision.precision == pytest.approx(0.90)
    assert precision.precision_ci[0] < 0.90 < precision.precision_ci[1]


def test_unsure_is_excluded_from_precision_but_reported():
    precision = verification_precision(_rows(same=40, similar=10, unsure=50))
    assert precision.n_unsure == 50
    assert precision.precision == pytest.approx(0.80)  # 40 / (40 + 10)
    assert "WARNING" in str(precision)                 # >20% unsure


def test_precision_buckets_split_by_similarity():
    rows = _rows(same=10, similar=0, cosine=0.99) + _rows(same=2, similar=8, cosine=0.92)
    precision = verification_precision(rows)
    buckets = precision.by_bucket
    assert len(buckets) == 2
    high = max(buckets)
    low = min(buckets)
    assert buckets[high]["precision"] > buckets[low]["precision"]


def test_unlabelled_rows_are_ignored():
    rows = _rows(same=5, similar=5) + [{"verdict": "", "cosine": "0.97"}] * 20
    assert verification_precision(rows).n_labelled == 10


def test_precision_correction_scales_the_rate():
    precision = verification_precision(_rows(same=70, similar=30))
    low, high = apply_precision_correction(0.10, precision)
    assert low < 0.10 * 0.70 * 1.2
    assert high < 0.10, "correcting by precision must never raise the rate"


def test_verification_sheet_round_trips_through_csv(tmp_path, result):
    sheet = write_verification_sheet(result, tmp_path / "sheet.html", n=5)
    html = sheet.read_text(encoding="utf-8")
    assert "data:image/png;base64," in html
    assert html.count('value="same"') == 5
    assert "Download CSV" in html

    # Simulate the browser's export, then read it back.
    csv_path = tmp_path / "sheet.csv"
    csv_path.write_text(
        "pair_id,query_index,reference_index,cosine,hamming,verdict\n"
        "0,0,0,0.9900,0,same\n1,1,1,0.9800,0,similar\n2,2,2,0.9700,0,\n",
        encoding="utf-8",
    )
    rows = load_verification(csv_path)
    assert [row["verdict"] for row in rows] == ["same", "similar", ""]
    assert verification_precision(rows).precision == pytest.approx(0.5)


def test_bad_verdict_is_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("pair_id,cosine,verdict\n0,0.99,definitely\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown verdict"):
        load_verification(path)


def test_sheet_refuses_when_nothing_is_flagged(result):
    with pytest.raises(ValueError, match="nothing to verify"):
        write_verification_sheet(result, "unused.html", min_cosine=1.1, max_hamming=None)


def test_report_contains_numbers_and_caveats(tmp_path, result):
    path = write_report(result, tmp_path / "report.html", min_cosine=0.95)
    html = path.read_text(encoding="utf-8")
    assert "Contamination" in html
    assert "Threshold sensitivity" in html
    assert "data:image/png;base64," in html
    assert "human review" in html  # the caveat block is never optional


def test_report_includes_inflation_when_supplied(tmp_path, result):
    from leakaudit.evaluate import measure_inflation

    labels = np.zeros(len(result.query_set), dtype=int)
    predictions = np.zeros(len(result.query_set), dtype=int)
    predictions[6:] = 1
    inflation = measure_inflation(result, predictions, labels, min_cosine=0.95,
                                  n_bootstrap=100)

    html = write_report(result, tmp_path / "r2.html", inflation=inflation,
                        min_cosine=0.95).read_text(encoding="utf-8")
    assert "Accuracy inflation" in html
    assert "paired bootstrap" in html


def test_cli_exposes_audit_and_verify():
    from typer.testing import CliRunner

    from leakaudit.cli import app

    output = CliRunner().invoke(app, ["--help"]).output
    assert "audit" in output and "verify" in output


def test_cli_verify_reports_precision(tmp_path):
    from typer.testing import CliRunner

    from leakaudit.cli import app

    path = tmp_path / "labelled.csv"
    path.write_text(
        "pair_id,cosine,verdict\n0,0.99,same\n1,0.99,same\n2,0.97,similar\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["verify", "--labelled", str(path)])
    assert result.exit_code == 0
    assert "66.7%" in result.output
