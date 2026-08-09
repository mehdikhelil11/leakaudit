"""leakaudit -- find train/test contamination in image datasets and measure what it costs.

    from leakaudit import load_split_pair, audit, measure_inflation

    train, test = load_split_pair("data/train", "data/test")
    result = audit(test, train)
    print(result.summary())

    # the headline: what the contamination is worth in accuracy points
    report = measure_inflation(result, predictions, labels)
    print(report)
"""

from .detect import AuditResult, DuplicatePair, audit
from .embeddings import compute_embeddings, cosine_matches
from .evaluate import InflationReport, measure_inflation, wilson_interval
from .hashing import compute_hashes, hamming_matches
from .imageset import ImageSet, load_split_pair
from .report import write_report
from .verify import (
    VerificationResult,
    apply_precision_correction,
    load_verification,
    verification_precision,
    write_verification_sheet,
)

__version__ = "0.1.0"

__all__ = [
    "AuditResult",
    "DuplicatePair",
    "ImageSet",
    "InflationReport",
    "VerificationResult",
    "__version__",
    "apply_precision_correction",
    "audit",
    "compute_embeddings",
    "compute_hashes",
    "cosine_matches",
    "hamming_matches",
    "load_split_pair",
    "load_verification",
    "measure_inflation",
    "verification_precision",
    "wilson_interval",
    "write_report",
    "write_verification_sheet",
]
