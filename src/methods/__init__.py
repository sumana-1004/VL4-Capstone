"""VL4 methods package.

- ``margin``: A1 first-answer-position YES/NO logit margin.
- ``calibration``: dev-only FPR-capped threshold calibration.
- ``detector_grounding``: proposed lightweight COCO-80 object-detector-assisted
  uncertainty-gated grounding with per-image caching.
- ``vcd``: VCD math helpers + dual-branch first-token VCD adaptation.
- ``crop_verify``: A5/A6 helper functions only (no completed inference pipeline).
"""

from src.methods.calibration import (
    apply_frozen_threshold,
    calibrate_margin_threshold,
    compute_error_predictiveness,
    evaluate_threshold_curve,
)
from src.methods.detector_grounding import (
    COCO_80_CLASSES,
    COCO_SYNONYMS,
    DetectionResult,
    ObjectDetector,
    TorchvisionCOCODetector,
    apply_detector_gated_rule,
    compute_detector_diagnostics,
    compute_detector_gated_score,
    extract_object_phrase,
    map_phrase_to_coco_label,
    tune_detector_gated_on_dev,
)
from src.methods.margin import (
    MarginStats,
    compute_yes_no_margin,
    predict_from_margin,
    resolve_yes_no_token_ids,
)

__all__ = [
    "COCO_80_CLASSES",
    "COCO_SYNONYMS",
    "DetectionResult",
    "MarginStats",
    "ObjectDetector",
    "TorchvisionCOCODetector",
    "apply_detector_gated_rule",
    "apply_frozen_threshold",
    "calibrate_margin_threshold",
    "compute_detector_diagnostics",
    "compute_detector_gated_score",
    "compute_error_predictiveness",
    "compute_yes_no_margin",
    "evaluate_threshold_curve",
    "extract_object_phrase",
    "map_phrase_to_coco_label",
    "predict_from_margin",
    "resolve_yes_no_token_ids",
    "tune_detector_gated_on_dev",
]
