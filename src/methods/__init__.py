"""VL4 methods package.

Note:
    - ``vcd`` contains isolated tensor/math helpers ONLY (not integrated into
      a decoding loop).
    - ``margin`` implements A1 first-answer-position YES/NO logit margin.
    - ``calibration`` implements dev-only threshold fitting under an FPR cap.
    - ``crop_verify`` implements A5/A6 gated crop logic (CPU-tested; GPU
      eager-attention validation pending).
"""

from src.methods.calibration import (
    apply_frozen_threshold,
    calibrate_margin_threshold,
    compute_error_predictiveness,
    evaluate_threshold_curve,
)
from src.methods.margin import (
    MarginStats,
    compute_yes_no_margin,
    predict_from_margin,
    resolve_yes_no_token_ids,
)

__all__ = [
    "MarginStats",
    "apply_frozen_threshold",
    "calibrate_margin_threshold",
    "compute_error_predictiveness",
    "compute_yes_no_margin",
    "evaluate_threshold_curve",
    "predict_from_margin",
    "resolve_yes_no_token_ids",
]
