"""Self-contained HTML audit report.

Every contamination number this project publishes should travel with the evidence for
it. A percentage in a table is an assertion; a grid of side-by-side pairs is something
the reader can check. This renders both into one file with images inlined as data URIs,
so it can be attached to an issue or emailed without breaking.
"""

from __future__ import annotations

import html
from pathlib import Path

from .detect import AuditResult
from .evaluate import InflationReport
from .verify import _thumbnail_data_uri


def _sweep_rows(sweep, formatter) -> str:
    return "\n".join(
        f"<tr><td>{formatter(threshold)}</td><td>{rate:.2%}</td></tr>"
        for threshold, rate in sweep
    )


def _pair_rows(result: AuditResult, max_hamming, min_cosine, limit, thumbnail_size) -> str:
    blocks = []
    for pair in result.pairs(max_hamming, min_cosine, limit=limit):
        cosine = "--" if pair.cosine_similarity is None else f"{pair.cosine_similarity:.4f}"
        hamming = "--" if pair.hamming_distance is None else str(pair.hamming_distance)
        blocks.append(f"""
<div class="pair">
  <img src="{_thumbnail_data_uri(result.query_set.load(pair.query_index), thumbnail_size)}">
  <img src="{_thumbnail_data_uri(result.reference_set.load(pair.reference_index), thumbnail_size)}">
  <div class="meta">cos {cosine}<br>ham {hamming}<br>
    <span class="dim">{html.escape(result.query_set.identifier(pair.query_index)[-28:])}</span>
  </div>
</div>""")
    return "\n".join(blocks)


def write_report(
    result: AuditResult,
    path: str | Path,
    inflation: InflationReport | None = None,
    max_hamming: int | None = 8,
    min_cosine: float | None = 0.95,
    max_pairs: int = 60,
    thumbnail_size: int = 96,
) -> Path:
    """Render an audit (and optionally its accuracy-inflation result) to one HTML file."""
    path = Path(path)
    summary = result.summary(max_hamming, min_cosine)
    saturation = summary["top_k_saturation"]

    caveats = []
    if saturation["rate_is_lower_bound"]:
        caveats.append(
            f"{saturation['queries_at_limit']:,} query images "
            f"({saturation['fraction_at_limit']:.1%}) filled all {saturation['top_k']} "
            "candidate slots, so true matches may have been truncated away. "
            "The contamination rate below is a <strong>lower bound</strong>; re-run with "
            "a larger top_k and confirm it stops moving."
        )
    peak = max((rate for _, rate in result.sweep_cosine()), default=0.0)
    if summary["contamination_rate"] == 0.0 and peak > 0.0:
        caveats.append(
            f"Nothing clears the reported threshold, but the sweep peaks at {peak:.2%}. "
            "Similarity scores depend on the backbone and the dataset; a threshold tuned "
            "elsewhere does not transfer here."
        )
    caveats.append(
        "Flagged pairs are candidates, not verified leakage. Distinguishing the same "
        "object from a similar-looking one requires human review -- see "
        "<code>write_verification_sheet()</code>."
    )

    calibration_html = ""
    recommended = result.recommend_thresholds(budget=0.01)
    if recommended:
        blocks = []
        for recommendation in recommended.values():
            chosen = recommendation.threshold
            # Window the table around the recommendation, or -- when no threshold
            # qualified -- around the strictest end, which is where the reader can see how
            # far short the stage falls. The first N rows are all at a 100% predicted
            # false-positive rate and tell nobody anything.
            table = recommendation.table
            if chosen is None:
                window = table[:16] if recommendation.kind == "hamming" else table[-16:]
            else:
                position = next((i for i, row in enumerate(table) if row[0] == chosen), 0)
                start = max(0, position - 3)
                window = table[start:start + 16]
            rows = "\n".join(
                f"<tr class=\"{'chosen' if key == chosen else ''}\">"
                f"<td>{key if isinstance(key, int) else f'{key:.2f}'}</td>"
                f"<td>{upper:.2e}</td><td>{fp_rate:.2%}</td></tr>"
                for key, _point, upper, fp_rate in window
            )
            verdict = (
                f"recommended: <strong>{chosen}</strong>"
                if chosen is not None else
                "<strong>no threshold qualifies</strong> - do not use this stage here"
            )
            blocks.append(
                f"<div><div class='dim'>{html.escape(recommendation.kind)} - {verdict}</div>"
                f"<table><tr><th>thresh</th><th>P upper</th><th>pred. FP</th></tr>"
                f"{rows}</table></div>"
            )
        calibration_html = f"""
<h2>Threshold calibration</h2>
<p class="note">Each test image is compared against {summary['n_reference']:,} reference
images, so a per-pair false-match probability of even 1e-5 puts ~39% of the test set at
risk of a spurious hit. Thresholds below are chosen as the loosest whose <em>upper
confidence bound</em> on that probability keeps the predicted false-positive rate under
1%, measured from {result.null_hamming.total if result.null_hamming else 0:,} unrelated
comparisons.</p>
<div class="sweeps">{''.join(blocks)}</div>"""

    inflation_html = ""
    if inflation is not None:
        significance = (
            "The interval for the delta excludes zero."
            if inflation.delta_is_significant
            else "The interval for the delta <strong>includes zero</strong>: contamination "
                 "was detected, but this evaluation does not show it inflating the score."
        )
        inflation_html = f"""
<h2>Accuracy inflation</h2>
<table class="kv">
  <tr><td>metric</td><td>{html.escape(inflation.metric_name)}</td></tr>
  <tr><td>reported</td><td><strong>{inflation.score_reported:.2%}</strong>
      <span class="dim">[{inflation.ci_reported[0]:.2%}, {inflation.ci_reported[1]:.2%}]</span></td></tr>
  <tr><td>corrected</td><td><strong>{inflation.score_corrected:.2%}</strong>
      <span class="dim">[{inflation.ci_corrected[0]:.2%}, {inflation.ci_corrected[1]:.2%}]</span></td></tr>
  <tr><td>delta</td><td><strong>{inflation.delta * 100:+.2f} pts</strong>
      <span class="dim">[{inflation.ci_delta[0] * 100:+.2f}, {inflation.ci_delta[1] * 100:+.2f}]</span></td></tr>
  <tr><td>score on contaminated subset</td><td>{inflation.score_on_contaminated:.2%}</td></tr>
</table>
<p class="note">{significance} Intervals are {inflation.confidence:.0%} paired bootstrap over
{inflation.n_bootstrap:,} resamples; the clean set is a subset of the full set, so the two
scores are dependent and are resampled together.</p>"""

    document = _TEMPLATE.format(
        title=f"leakaudit: {html.escape(result.query_set.name)}",
        query_name=html.escape(result.query_set.name),
        reference_name=html.escape(result.reference_set.name),
        n_query=f"{summary['n_query']:,}",
        n_reference=f"{summary['n_reference']:,}",
        contaminated=f"{summary['contaminated_images']:,}",
        rate=f"{summary['contamination_rate']:.2%}",
        hash_only=f"{summary['found_by_hash_only']:,}",
        embedding_only=f"{summary['found_by_embedding_only']:,}",
        both=f"{summary['found_by_both']:,}",
        thresholds=f"hamming &le; {max_hamming}, cosine &ge; {min_cosine}",
        backbone=html.escape(str(result.config.get("backbone"))),
        hash_kind=html.escape(str(result.config.get("hash_kind"))),
        caveats="\n".join(f"<li>{c}</li>" for c in caveats),
        calibration=calibration_html,
        inflation=inflation_html,
        cosine_rows=_sweep_rows(result.sweep_cosine(), lambda t: f"{t:.2f}"),
        hamming_rows=_sweep_rows(result.sweep_hamming(), str),
        pairs=_pair_rows(result, max_hamming, min_cosine, max_pairs, thumbnail_size),
        n_shown=min(max_pairs, summary["contaminated_images"]),
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")
    return path


_TEMPLATE = """<!doctype html>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font: 14px/1.6 system-ui, sans-serif; max-width: 860px; margin: 2rem auto;
         padding: 0 1rem; color: #111; }}
  h1 {{ font-size: 1.3rem; margin-bottom: .2rem; }}
  h2 {{ font-size: 1.05rem; margin-top: 2rem; border-bottom: 1px solid #eee;
        padding-bottom: .3rem; }}
  .dim {{ color: #777; font-weight: normal; }}
  table {{ border-collapse: collapse; margin: .5rem 0; }}
  td, th {{ padding: .25rem .9rem .25rem 0; text-align: left;
            font-variant-numeric: tabular-nums; }}
  .kv td:first-child {{ color: #666; }}
  .sweeps {{ display: flex; gap: 3rem; }}
  .caveats {{ background: #fffdf3; border-left: 3px solid #e0c000; padding: .6rem 1rem;
              margin: 1rem 0; }}
  .caveats li {{ margin: .35rem 0; }}
  .note {{ color: #666; font-size: 13px; }}
  .grid {{ display: flex; flex-wrap: wrap; gap: .9rem; }}
  .pair {{ border: 1px solid #ddd; padding: .4rem; display: flex; align-items: center;
           gap: .3rem; }}
  .pair img {{ image-rendering: pixelated; border: 1px solid #ccc; }}
  .meta {{ font-size: 10px; color: #666; line-height: 1.3; max-width: 110px; }}
  tr.chosen {{ background: #eaf6ea; font-weight: 600; }}
  th {{ font-weight: 600; border-bottom: 1px solid #ddd; }}
</style>

<h1>{title}</h1>
<div class="dim">{query_name} ({n_query} images) audited against {reference_name}
  ({n_reference} images) &middot; {hash_kind} + {backbone} &middot; {thresholds}</div>

<h2>Contamination</h2>
<table class="kv">
  <tr><td>contaminated test images</td><td><strong>{contaminated}</strong> ({rate})</td></tr>
  <tr><td>found by hash only</td><td>{hash_only}</td></tr>
  <tr><td>found by embedding only</td><td>{embedding_only}</td></tr>
  <tr><td>found by both</td><td>{both}</td></tr>
</table>

<div class="caveats"><strong>Read before quoting these numbers</strong><ul>{caveats}</ul></div>
{calibration}
{inflation}

<h2>Threshold sensitivity</h2>
<p class="note">No single threshold is defensible on its own, so here is the whole curve.</p>
<div class="sweeps">
  <table><tr><th>min cosine</th><th>contamination</th></tr>{cosine_rows}</table>
  <table><tr><th>max hamming</th><th>contamination</th></tr>{hamming_rows}</table>
</div>

<h2>Flagged pairs (strongest {n_shown})</h2>
<p class="note">Left: test image. Right: the training image it matched.</p>
<div class="grid">{pairs}</div>
"""
