"""Human verification of flagged pairs, and the precision estimate it produces.

The detector's core failure mode is confusing *two photographs of one object* with *two
objects that look alike*. No amount of threshold tuning resolves that from the inside --
somebody has to look. This module makes looking cheap and turns the result into a number
with an interval on it.

Workflow:

    sheet = write_verification_sheet(result, "verify/cifar10.html", n=200)
    # open the HTML, label each pair, click "Download CSV"
    labels = load_verification("verify/cifar10.csv")
    print(verification_precision(labels))

The three verdicts exist to name the distinction precisely:

``same``     the same physical instance -- genuine contamination
``similar``  different instances that resemble each other -- a false positive
``unsure``   excluded from the precision estimate, and counted separately

Reporting the ``unsure`` count matters. A high rate of it means the images themselves do
not settle the question, and no precision figure computed from the remainder deserves
much weight.
"""

from __future__ import annotations

import base64
import csv
import io
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .detect import AuditResult
from .evaluate import wilson_interval

VERDICTS = ("same", "similar", "unsure")


@dataclass
class VerificationResult:
    """Precision of the detector as judged by a human, with a Wilson interval."""

    n_labelled: int
    n_same: int
    n_similar: int
    n_unsure: int
    precision: float
    precision_ci: tuple[float, float]
    confidence: float
    by_bucket: dict

    def as_dict(self) -> dict:
        return {
            "n_labelled": self.n_labelled,
            "n_same": self.n_same,
            "n_similar": self.n_similar,
            "n_unsure": self.n_unsure,
            "precision": self.precision,
            "precision_ci": list(self.precision_ci),
            "confidence": self.confidence,
            "by_bucket": self.by_bucket,
        }

    def __str__(self) -> str:
        pct = 100.0
        lines = [
            f"  pairs labelled:   {self.n_labelled}",
            f"  same instance:    {self.n_same}",
            f"  merely similar:   {self.n_similar}",
            f"  unsure:           {self.n_unsure}",
            f"  precision:        {self.precision * pct:.1f}%  "
            f"[{self.precision_ci[0] * pct:.1f}, {self.precision_ci[1] * pct:.1f}] "
            f"({self.confidence:.0%} CI)",
        ]
        if self.by_bucket:
            lines.append("\n  precision by similarity bucket:")
            for bucket, stats in sorted(self.by_bucket.items()):
                lines.append(
                    f"    cos {bucket}: {stats['precision'] * pct:5.1f}% "
                    f"({stats['n_same']}/{stats['n_decided']})"
                )
        if self.n_unsure > self.n_labelled * 0.2:
            lines.append(
                "\n  WARNING: over 20% of pairs were unresolvable by eye. Treat the\n"
                "  precision figure above with corresponding scepticism."
            )
        return "\n".join(lines)


def _thumbnail_data_uri(image, size: int = 128) -> str:
    image = image.copy()
    image.thumbnail((size, size))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def write_verification_sheet(
    result: AuditResult,
    path: str | Path,
    n: int = 200,
    seed: int = 0,
    max_hamming: int | None = 8,
    min_cosine: float | None = 0.95,
    thumbnail_size: int = 128,
) -> Path:
    """Write a self-contained HTML sheet for labelling a random sample of flagged pairs.

    Images are embedded as data URIs so the file works offline and can be sent to someone
    else to label. The page's "Download CSV" button produces the input for
    :func:`load_verification`.
    """
    path = Path(path)
    pairs = result.sample_pairs(n, seed=seed, max_hamming=max_hamming, min_cosine=min_cosine)
    if not pairs:
        raise ValueError("no flagged pairs at these thresholds -- nothing to verify")

    rows = []
    for pair_id, pair in enumerate(pairs):
        query_image = result.query_set.load(pair.query_index)
        reference_image = result.reference_set.load(pair.reference_index)
        cosine = "" if pair.cosine_similarity is None else f"{pair.cosine_similarity:.4f}"
        hamming = "" if pair.hamming_distance is None else str(pair.hamming_distance)
        rows.append(f"""
<div class="pair" data-id="{pair_id}" data-q="{pair.query_index}" data-r="{pair.reference_index}"
     data-cos="{cosine}" data-ham="{hamming}">
  <div class="imgs">
    <figure><img src="{_thumbnail_data_uri(query_image, thumbnail_size)}"><figcaption>test #{pair.query_index}</figcaption></figure>
    <figure><img src="{_thumbnail_data_uri(reference_image, thumbnail_size)}"><figcaption>train #{pair.reference_index}</figcaption></figure>
  </div>
  <div class="meta">pair {pair_id} &middot; cos {cosine or "--"} &middot; ham {hamming or "--"}</div>
  <div class="verdicts">
    <label><input type="radio" name="v{pair_id}" value="same"> same instance</label>
    <label><input type="radio" name="v{pair_id}" value="similar"> only similar</label>
    <label><input type="radio" name="v{pair_id}" value="unsure"> unsure</label>
  </div>
</div>""")

    html = _SHEET_TEMPLATE.format(
        title=f"leakaudit verification -- {result.query_set.name}",
        subtitle=(
            f"{len(pairs)} pairs sampled from {len(result.pairs(max_hamming, min_cosine)):,} "
            f"flagged at hamming&le;{max_hamming}, cos&ge;{min_cosine}"
        ),
        stem=path.stem,
        rows="\n".join(rows),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


def load_verification(path: str | Path) -> list[dict]:
    """Read a labelled CSV produced by the verification sheet."""
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    for row in rows:
        verdict = (row.get("verdict") or "").strip().lower()
        if verdict and verdict not in VERDICTS:
            raise ValueError(f"unknown verdict {verdict!r}; expected one of {VERDICTS}")
        row["verdict"] = verdict
    return rows


def verification_precision(
    rows: list[dict],
    confidence: float = 0.95,
    buckets: tuple[float, ...] = (0.90, 0.95, 0.98, 1.01),
) -> VerificationResult:
    """Precision of the detector from human labels, overall and by similarity bucket.

    The per-bucket breakdown is the useful part: it shows where the detector stops being
    trustworthy, which is how a threshold gets chosen on evidence instead of taste.
    """
    labelled = [row for row in rows if row.get("verdict")]
    counts = Counter(row["verdict"] for row in labelled)
    n_same, n_similar, n_unsure = counts["same"], counts["similar"], counts["unsure"]
    decided = n_same + n_similar

    by_bucket: dict[str, dict] = {}
    for row in labelled:
        if row["verdict"] == "unsure" or not row.get("cosine"):
            continue
        cosine = float(row["cosine"])
        edges = [b for b in buckets if cosine < b]
        if not edges:
            continue
        upper = edges[0]
        lower = max([b for b in (0.0, *buckets) if b <= cosine], default=0.0)
        key = f"{lower:.2f}-{upper:.2f}"
        stats = by_bucket.setdefault(key, {"n_same": 0, "n_decided": 0})
        stats["n_decided"] += 1
        stats["n_same"] += int(row["verdict"] == "same")

    for stats in by_bucket.values():
        stats["precision"] = stats["n_same"] / stats["n_decided"] if stats["n_decided"] else float("nan")

    return VerificationResult(
        n_labelled=len(labelled),
        n_same=n_same,
        n_similar=n_similar,
        n_unsure=n_unsure,
        precision=n_same / decided if decided else float("nan"),
        precision_ci=wilson_interval(n_same, decided, confidence),
        confidence=confidence,
        by_bucket=by_bucket,
    )


def apply_precision_correction(contamination_rate: float,
                               verification: VerificationResult) -> tuple[float, float]:
    """Scale a raw contamination rate by measured precision, with its interval.

    If 8% of the test set is flagged and only 70% of flags are genuine, the defensible
    claim is ~5.6% -- not 8%. Publishing the raw rate without this correction is exactly
    the overstatement that gets a contamination finding dismissed.
    """
    low, high = verification.precision_ci
    return (contamination_rate * low, contamination_rate * high)


_SHEET_TEMPLATE = """<!doctype html>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font: 14px/1.5 system-ui, sans-serif; margin: 2rem auto; max-width: 900px; color: #111; }}
  h1 {{ font-size: 1.2rem; margin-bottom: .2rem; }}
  .sub {{ color: #666; margin-bottom: 1.5rem; }}
  .bar {{ position: sticky; top: 0; background: #fff; padding: .75rem 0; border-bottom: 1px solid #ddd;
         display: flex; gap: 1rem; align-items: center; z-index: 10; }}
  button {{ font: inherit; padding: .4rem .8rem; cursor: pointer; }}
  .pair {{ display: flex; gap: 1.5rem; align-items: center; padding: .75rem 0;
          border-bottom: 1px solid #eee; }}
  .imgs {{ display: flex; gap: .5rem; }}
  figure {{ margin: 0; text-align: center; }}
  figcaption {{ font-size: 11px; color: #888; }}
  img {{ image-rendering: pixelated; border: 1px solid #ccc; }}
  .meta {{ font-size: 12px; color: #666; min-width: 190px; font-variant-numeric: tabular-nums; }}
  .verdicts {{ display: flex; flex-direction: column; gap: .15rem; font-size: 13px; }}
  .done {{ background: #f6fff6; }}
</style>
<h1>{title}</h1>
<div class="sub">{subtitle}</div>
<div class="bar">
  <span id="progress">0 labelled</span>
  <button id="download">Download CSV</button>
  <span class="sub" style="margin:0">same instance = real leakage &middot; only similar = false positive</span>
</div>
{rows}
<script>
  const pairs = [...document.querySelectorAll('.pair')];
  const progress = document.getElementById('progress');
  function update() {{
    let n = 0;
    for (const pair of pairs) {{
      const picked = pair.querySelector('input:checked');
      if (picked) {{ n++; pair.classList.add('done'); }}
    }}
    progress.textContent = n + ' / ' + pairs.length + ' labelled';
  }}
  document.addEventListener('change', update);
  document.getElementById('download').addEventListener('click', () => {{
    const lines = ['pair_id,query_index,reference_index,cosine,hamming,verdict'];
    for (const pair of pairs) {{
      const picked = pair.querySelector('input:checked');
      lines.push([pair.dataset.id, pair.dataset.q, pair.dataset.r,
                  pair.dataset.cos, pair.dataset.ham, picked ? picked.value : ''].join(','));
    }}
    const blob = new Blob([lines.join('\\n')], {{type: 'text/csv'}});
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = '{stem}.csv';
    link.click();
  }});
  update();
</script>
"""
