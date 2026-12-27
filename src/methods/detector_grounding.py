"""Lightweight pretrained object-detector-assisted uncertainty-gated grounding.

Proposed VL4 training-free method (no VLM retraining, no external LLM):
    1. LLaVA-1.5-7B produces first-answer-position YES/NO logit margin ``m``.
    2. An uncertainty gate activates ONLY when ``|m - t*| < tau`` (default
       ``t*`` fitted on dev images; ``tau`` controls the latency/coverage trade-off).
    3. Only gated claims invoke a lightweight pretrained COCO object detector
       (``torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn`` by
       default; zero extra dependencies, BSD-3-Clause weights, ~19M params).
    4. Detections are cached per image (keyed by ``image_source``) so multiple
       questions about the same image reuse one forward pass.
    5. Symmetric calibrated fusion:
           g = 1 if |m - t*| < tau else 0
           s = m + g * lambda_det * (d_max - c_det)   if object is COCO-mapped
           s = m                                       otherwise
           y_hat = "yes" if s > t* else "no"

Scientific safeguards:
    - Detector non-detection (``d_max = 0.0``) does NOT prove object absence;
      it contributes only a finite calibrated offset ``-lambda_det * c_det``.
    - Reduces EXACTLY to A1 when ``lambda_det == 0`` or ``tau == 0``.
    - Unmapped object phrases (outside COCO-80 + documented synonyms) are
      explicitly logged and fall back to ``m`` without silent guessing.
    - All parameters (``lambda_det``, ``c_det``, ``tau``) are selected strictly
      on the development image partition under a predeclared FPR guardrail.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
import re
from statistics import mean
import time
from typing import Any

from PIL import Image
import torch

from src.evaluation.metrics import calculate_pope_metrics


# Official COCO-80 categories present in torchvision's 91-index detection weights.
COCO_80_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)

# Explicit, conservative synonym mapping to canonical COCO-80 names.
# Intentionally avoids ambiguous terms (e.g., "glass" -> "wine glass" omitted).
COCO_SYNONYMS: dict[str, str] = {
    # person
    "man": "person",
    "woman": "person",
    "boy": "person",
    "girl": "person",
    "child": "person",
    "kid": "person",
    "human": "person",
    "people": "person",
    "men": "person",
    "women": "person",
    "guy": "person",
    "lady": "person",
    "pedestrian": "person",
    "skier": "person",
    "surfer": "person",
    # vehicles
    "bike": "bicycle",
    "motorbike": "motorcycle",
    "plane": "airplane",
    "aeroplane": "airplane",
    "jet": "airplane",
    "automobile": "car",
    "sedan": "car",
    "van": "car",
    "lorry": "truck",
    # furniture & household
    "sofa": "couch",
    "settee": "couch",
    "plant": "potted plant",
    "houseplant": "potted plant",
    "table": "dining table",
    "television": "tv",
    "tv monitor": "tv",
    "tv set": "tv",
    "fridge": "refrigerator",
    "icebox": "refrigerator",
    "phone": "cell phone",
    "mobile phone": "cell phone",
    "smartphone": "cell phone",
    "cellphone": "cell phone",
    "hair dryer": "hair drier",
    "blow dryer": "hair drier",
    # food & sports & accessories
    "hotdog": "hot dog",
    "doughnut": "donut",
    "ski": "skis",
    "racket": "tennis racket",
    "racquet": "tennis racket",
    "bat": "baseball bat",
    "mitt": "baseball glove",
    "ball": "sports ball",
    "purse": "handbag",
    "luggage": "suitcase",
    "necktie": "tie",
    "teddy": "teddy bear",
    "traffic signal": "traffic light",
    "stoplight": "traffic light",
    "hydrant": "fire hydrant",
    "trash": "sink",
}
# Remove potentially noisy mapping ("trash" is not a sink).
del COCO_SYNONYMS["trash"]

_POPE_Q_RE = re.compile(
    r"^\s*is\s+there\s+(?:an?|the)\s+(.+?)\s+in\s+the\s+image\s*\??\s*$",
    flags=re.IGNORECASE,
)

_SUPPORTED_TORCHVISION_DETECTORS = (
    "fasterrcnn_mobilenet_v3_large_fpn",
    "ssdlite320_mobilenet_v3_large",
    "fasterrcnn_resnet50_fpn_v2",
)


def extract_object_phrase(question: str) -> str | None:
    """Extract the queried object phrase from a POPE yes/no question."""
    if not isinstance(question, str):
        return None
    match = _POPE_Q_RE.match(question.strip())
    if not match:
        return None
    phrase = re.sub(r"\s+", " ", match.group(1).strip().lower())
    return phrase if phrase else None


def map_phrase_to_coco_label(phrase: str | None) -> str | None:
    """Map an extracted object phrase to a canonical COCO-80 label.

    Checks exact match, explicit synonyms, and simple English singularization.
    Returns ``None`` if no confident match exists (never guesses silently).
    """
    if not phrase or not isinstance(phrase, str):
        return None

    clean = re.sub(r"\s+", " ", phrase.strip().lower().strip(".,!?;:\"'`()[]"))
    clean = re.sub(r"^(?:a|an|the)\s+", "", clean)
    if not clean:
        return None

    coco_set = set(COCO_80_CLASSES)
    if clean in coco_set:
        return clean
    if clean in COCO_SYNONYMS:
        return COCO_SYNONYMS[clean]

    # Simple singularization candidates for regular plurals.
    candidates: list[str] = []
    if clean.endswith("ies") and len(clean) > 3:
        candidates.append(clean[:-3] + "y")
    if clean.endswith("es") and len(clean) > 2:
        candidates.append(clean[:-2])
    if clean.endswith("s") and len(clean) > 1:
        candidates.append(clean[:-1])

    for cand in candidates:
        if cand in coco_set:
            return cand
        if cand in COCO_SYNONYMS:
            return COCO_SYNONYMS[cand]

    return None


@dataclass(frozen=True)
class DetectionResult:
    """Raw detections for one image."""

    labels: tuple[str, ...]
    scores: tuple[float, ...]
    boxes: tuple[tuple[float, float, float, float], ...]
    latency_s: float
    cache_hit: bool = False

    def max_score_for(self, coco_label: str | None) -> float:
        """Return max detection confidence for ``coco_label`` (0.0 if absent)."""
        if not coco_label:
            return 0.0
        best = 0.0
        for lbl, score in zip(self.labels, self.scores):
            if lbl == coco_label and score > best:
                best = float(score)
        return best

    def best_box_for(
        self,
        coco_label: str | None,
    ) -> tuple[float, float, float, float] | None:
        """Return the highest-scoring bounding box for ``coco_label``."""
        if not coco_label:
            return None
        best_score = -1.0
        best_box: tuple[float, float, float, float] | None = None
        for lbl, score, box in zip(self.labels, self.scores, self.boxes):
            if lbl == coco_label and score > best_score:
                best_score = float(score)
                best_box = box
        return best_box


class ObjectDetector(ABC):
    """Abstract interface for cached pretrained object detectors."""

    @abstractmethod
    def detect(
        self,
        image: Image.Image,
        cache_key: str | None = None,
    ) -> DetectionResult:
        """Return detections for ``image`` (reusing cache when ``cache_key`` matches)."""
        raise NotImplementedError

    @abstractmethod
    def get_metadata(self) -> dict[str, Any]:
        """Return reproducible detector metadata (model, weights, licence, etc.)."""
        raise NotImplementedError


class TorchvisionCOCODetector(ObjectDetector):
    """Lightweight torchvision COCO-80 object detector with per-image caching.

    Default model: ``fasterrcnn_mobilenet_v3_large_fpn``
        - Weights: ``FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT`` (COCO 2017)
        - Classes: 80 valid COCO object categories (91 raw label indices)
        - Licence: BSD-3-Clause (torchvision)
        - Preprocessing: ``PIL.Image.convert('RGB')`` -> ``weights.transforms()``
          (float tensor in ``[0, 1]``).
        - Approximate size: ~75 MB (~19.4M params); runs in ~15–30 ms/image on T4.
    """

    def __init__(
        self,
        model_name: str = "fasterrcnn_mobilenet_v3_large_fpn",
        device: str = "auto",
        min_score: float = 0.05,
        enable_cache: bool = True,
    ) -> None:
        if model_name not in _SUPPORTED_TORCHVISION_DETECTORS:
            raise ValueError(
                f"Unsupported detector {model_name!r}. "
                f"Choose from {_SUPPORTED_TORCHVISION_DETECTORS}."
            )
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be in [0, 1]")

        from torchvision.models import detection

        self.model_name = model_name
        self.min_score = float(min_score)
        self.enable_cache = bool(enable_cache)
        self._cache: dict[str, DetectionResult] = {}

        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        if model_name == "fasterrcnn_mobilenet_v3_large_fpn":
            weights = detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
            model = detection.fasterrcnn_mobilenet_v3_large_fpn(weights=weights)
        elif model_name == "ssdlite320_mobilenet_v3_large":
            weights = detection.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
            model = detection.ssdlite320_mobilenet_v3_large(weights=weights)
        else:
            weights = detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
            model = detection.fasterrcnn_resnet50_fpn_v2(weights=weights)

        self.weights_name = str(weights)
        self.categories: tuple[str, ...] = tuple(weights.meta["categories"])
        self.transform = weights.transforms()
        self.model = model.to(self.device).eval()
        self.inference_calls = 0
        self.cache_hits = 0

    def get_metadata(self) -> dict[str, Any]:
        return {
            "provider": "torchvision.models.detection",
            "model_name": self.model_name,
            "weights": self.weights_name,
            "num_raw_categories": len(self.categories),
            "num_coco_classes": len(COCO_80_CLASSES),
            "licence": "BSD-3-Clause (torchvision)",
            "preprocessing": "RGB PIL -> weights.transforms() (float tensor in [0, 1])",
            "device": str(self.device),
            "min_score": self.min_score,
            "enable_cache": self.enable_cache,
            "inference_calls": self.inference_calls,
            "cache_hits": self.cache_hits,
        }

    def detect(
        self,
        image: Image.Image,
        cache_key: str | None = None,
    ) -> DetectionResult:
        if self.enable_cache and cache_key is not None and cache_key in self._cache:
            self.cache_hits += 1
            cached = self._cache[cache_key]
            # Preserve the real uncached image inference latency in latency_s
            # so per-arm accounting can accurately charge the first gated query
            # per image without hiding detector work behind pre-caching.
            return DetectionResult(
                labels=cached.labels,
                scores=cached.scores,
                boxes=cached.boxes,
                latency_s=cached.latency_s,
                cache_hit=True,
            )

        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL Image")

        tensor = self.transform(image.convert("RGB")).to(self.device)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.inference_mode():
            outputs = self.model([tensor])[0]

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency = time.perf_counter() - start
        self.inference_calls += 1

        raw_labels = outputs["labels"].detach().cpu().tolist()
        raw_scores = outputs["scores"].detach().cpu().tolist()
        raw_boxes = outputs["boxes"].detach().cpu().tolist()

        labels: list[str] = []
        scores: list[float] = []
        boxes: list[tuple[float, float, float, float]] = []
        for lbl_idx, score, box in zip(raw_labels, raw_scores, raw_boxes):
            if float(score) < self.min_score:
                continue
            if 0 <= int(lbl_idx) < len(self.categories):
                cat = self.categories[int(lbl_idx)]
                if cat in ("__background__", "N/A"):
                    continue
                labels.append(cat)
                scores.append(float(score))
                boxes.append(
                    (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                )

        result = DetectionResult(
            labels=tuple(labels),
            scores=tuple(scores),
            boxes=tuple(boxes),
            latency_s=latency,
            cache_hit=False,
        )
        if self.enable_cache and cache_key is not None:
            self._cache[cache_key] = result
        return result


def compute_detector_gated_score(
    m_full: float,
    detector_score: float | None,
    *,
    t_star: float,
    tau: float,
    lambda_det: float,
    c_det: float,
    object_mapped: bool = True,
) -> tuple[bool, float, str]:
    """Symmetric, uncertainty-gated detector fusion rule.

    Formula:
        ``gate = |m_full - t_star| < tau``
        ``s = m_full + lambda_det * (detector_score - c_det)``
            if ``gate and object_mapped and lambda_det != 0`` else ``m_full``
        ``prediction = "yes" if s > t_star else "no"``

    Reduces EXACTLY to A1 when ``lambda_det == 0`` or ``tau == 0``.
    Non-detection (``detector_score == 0.0``) contributes only the finite
    calibrated shift ``-lambda_det * c_det``.
    """
    if not all(math.isfinite(x) for x in (m_full, t_star, lambda_det, c_det)):
        raise ValueError("m_full, t_star, lambda_det, c_det must be finite")
    if math.isnan(tau) or tau < 0.0:
        raise ValueError("tau must be non-negative (or +inf for no-gate ablation)")
    if lambda_det < 0.0:
        raise ValueError("lambda_det must be non-negative")
    if not 0.0 <= c_det <= 1.0:
        raise ValueError("c_det must be in [0, 1]")

    gated = abs(m_full - t_star) < tau
    if not gated or not object_mapped or lambda_det == 0.0:
        score = float(m_full)
    else:
        if detector_score is None or not math.isfinite(detector_score):
            raise ValueError("detector_score must be finite when gated and mapped")
        if not 0.0 <= float(detector_score) <= 1.0:
            raise ValueError("detector_score must be in [0, 1]")
        score = float(m_full) + float(lambda_det) * (float(detector_score) - float(c_det))

    pred = "yes" if score > t_star else "no"
    return gated, score, pred


def apply_detector_gated_rule(
    records: Sequence[Mapping[str, Any]],
    *,
    t_star: float,
    tau: float,
    lambda_det: float,
    c_det: float,
    method_name: str = "detector_gated",
) -> list[dict[str, Any]]:
    """Apply detector-gated decision rule to records with margin + detector score.

    Latency accounting:
        Tracks ``detected_images`` per call so that when the uncertainty gate
        fires on an image for the FIRST time, the full uncached detector
        inference time (``detector_raw_latency_s`` / ``detector_latency_s``) is
        charged to that item, even if pre-caching ran in a different order.
        Subsequent gated questions on the same image reuse the cache (0.0 s).
    """
    out: list[dict[str, Any]] = []
    detected_images: set[str] = set()
    for rec in records:
        m_full = float(rec["logit_margin"])
        a1_pred = "yes" if m_full > t_star else "no"
        obj_mapped = bool(rec.get("object_mapped", False))
        raw_det = rec.get("detector_score")
        det_score = float(raw_det) if raw_det is not None else 0.0

        gated, score, final_pred = compute_detector_gated_score(
            m_full=m_full,
            detector_score=det_score,
            t_star=t_star,
            tau=tau,
            lambda_det=lambda_det,
            c_det=c_det,
            object_mapped=obj_mapped,
        )

        # Preserve original A0 greedy prediction separately.
        new_rec = dict(rec)
        if "greedy_answer" not in new_rec:
            new_rec["greedy_answer"] = rec.get("answer")
        if "greedy_predicted_label" not in new_rec:
            new_rec["greedy_predicted_label"] = rec.get("predicted_label")

        # Charge actual detector latency ONCE per unique gated image (no hiding work).
        base_lat = float(rec.get("base_latency_s", rec.get("latency_s", 0.0)))
        raw_det_lat = float(rec.get("detector_raw_latency_s", rec.get("detector_latency_s", 0.0)))
        img_key = rec.get("image_source")
        arm_cache_hit = False
        if gated:
            if img_key is not None:
                key_str = str(img_key)
                if key_str in detected_images:
                    det_lat = 0.0
                    arm_cache_hit = True
                else:
                    detected_images.add(key_str)
                    det_lat = raw_det_lat
            else:
                det_lat = raw_det_lat
        else:
            det_lat = 0.0

        new_rec.update(
            {
                "method": method_name,
                "a1_predicted_label": a1_pred,
                "predicted_label": final_pred,
                "answer": "Yes" if final_pred == "yes" else "No",
                "gate_triggered": bool(gated),
                "intervened": bool(gated and final_pred != a1_pred),
                "detector_arm_cache_hit": arm_cache_hit,
                "combined_score": score,
                "base_latency_s": base_lat,
                "effective_detector_latency_s": det_lat,
                "latency_s": base_lat + det_lat,
                "threshold_t_star": float(t_star),
                "gate_tau": None if math.isinf(tau) else float(tau),
                "gate_unbounded": bool(math.isinf(tau)),
                "lambda_det": float(lambda_det),
                "c_det": float(c_det),
            }
        )
        out.append(new_rec)
    return out


def compute_detector_diagnostics(
    records: Iterable[Mapping[str, Any]],
    score_threshold: float = 0.3,
) -> dict[str, Any]:
    """Audit detector recall, false-negative rate, and COCO-80 label coverage."""
    total = 0
    mapped = 0
    unmapped_phrases: dict[str, int] = {}
    det_eval: list[dict[str, Any]] = []

    for rec in records:
        total += 1
        if rec.get("object_mapped"):
            mapped += 1
            score = float(rec.get("detector_score") or 0.0)
            pred = "yes" if score >= score_threshold else "no"
            det_eval.append(
                {
                    "item_id": rec.get("item_id"),
                    "ground_truth": rec["ground_truth"],
                    "predicted_label": pred,
                }
            )
        else:
            phrase = str(rec.get("object_phrase") or "<unknown>")
            unmapped_phrases[phrase] = unmapped_phrases.get(phrase, 0) + 1

    metrics_mapped = calculate_pope_metrics(det_eval) if det_eval else None
    return {
        "total": total,
        "mapped_count": mapped,
        "unmapped_count": total - mapped,
        "mapping_coverage": mapped / total if total else 0.0,
        "score_threshold": float(score_threshold),
        "detector_only_metrics_on_mapped": metrics_mapped,
        "detector_fn_rate_on_mapped": metrics_mapped["fnr"] if metrics_mapped else None,
        "detector_recall_on_mapped": metrics_mapped["recall"] if metrics_mapped else None,
        "top_unmapped_phrases": sorted(
            unmapped_phrases.items(), key=lambda kv: (-kv[1], kv[0])
        )[:20],
    }


def tune_detector_gated_on_dev(
    dev_records_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    t_star: float,
    a0_dev_mean_fpr: float,
    max_fpr_increase: float = 0.03,
    lambda_grid: Sequence[float] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0),
    c_det_grid: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
    target_gate_rates: Sequence[float] = (0.05, 0.10, 0.20, 0.30, 0.50, 1.0),
) -> dict[str, Any]:
    """Fit ``(lambda_det, c_det, tau)`` strictly on dev images with ``t*`` fixed.

    Objective: maximize mean balanced accuracy across splits subject to
    ``mean_FPR <= a0_dev_mean_fpr + max_fpr_increase``.
    Tie-break prefers lower gate rate (latency) then lower FPR then smaller
    ``lambda_det`` (closer to A1).
    """
    split_names = sorted(dev_records_by_split)
    if not split_names:
        raise ValueError("dev_records_by_split cannot be empty")
    fpr_cap = a0_dev_mean_fpr + max_fpr_increase

    all_dists = sorted(
        abs(float(r["logit_margin"]) - t_star)
        for s in split_names
        for r in dev_records_by_split[s]
    )
    if not all_dists:
        raise ValueError("No development records available")

    tau_options: list[tuple[float, float]] = []
    for rate in target_gate_rates:
        if rate >= 1.0:
            tau_options.append((1.0, float("inf")))
        else:
            k = max(1, int(round(rate * len(all_dists))))
            tau_val = all_dists[min(k - 1, len(all_dists) - 1)] + 1e-12
            tau_options.append((float(rate), tau_val))

    candidates: list[dict[str, Any]] = []
    for target_rate, tau in tau_options:
        for lam in lambda_grid:
            c_opts = (0.0,) if lam == 0.0 else tuple(float(c) for c in c_det_grid)
            for c_det in c_opts:
                per_split = {}
                total_gated = 0
                total_intervened = 0
                total_items = 0
                for s in split_names:
                    applied = apply_detector_gated_rule(
                        dev_records_by_split[s],
                        t_star=t_star,
                        tau=tau,
                        lambda_det=float(lam),
                        c_det=float(c_det),
                    )
                    per_split[s] = calculate_pope_metrics(applied)
                    total_gated += sum(1 for r in applied if r["gate_triggered"])
                    total_intervened += sum(1 for r in applied if r["intervened"])
                    total_items += len(applied)

                mean_bal_acc = mean(per_split[s]["balanced_accuracy"] for s in split_names)
                mean_fpr = mean(per_split[s]["fpr"] for s in split_names)
                mean_f1 = mean(per_split[s]["f1"] for s in split_names)
                mean_rec = mean(per_split[s]["recall"] for s in split_names)
                gate_rate = total_gated / total_items if total_items else 0.0
                candidates.append(
                    {
                        "target_gate_rate": target_rate,
                        "actual_gate_rate": gate_rate,
                        "intervention_count": total_intervened,
                        "tau": None if math.isinf(tau) else tau,
                        "gate_unbounded": bool(math.isinf(tau)),
                        "lambda_det": float(lam),
                        "c_det": float(c_det),
                        "mean_balanced_accuracy": mean_bal_acc,
                        "mean_fpr": mean_fpr,
                        "mean_f1": mean_f1,
                        "mean_recall": mean_rec,
                        "feasible": mean_fpr <= fpr_cap + 1e-12,
                        "per_split": per_split,
                    }
                )

    feasible = [c for c in candidates if c["feasible"]]
    if not feasible:
        raise ValueError(
            f"No (lambda_det, c_det, tau) satisfied mean FPR <= {fpr_cap:.4f}"
        )

    best = max(
        feasible,
        key=lambda c: (
            round(c["mean_balanced_accuracy"], 12),
            -round(c["actual_gate_rate"], 12),
            -round(c["mean_fpr"], 12),
            -round(c["lambda_det"], 12),
        ),
    )

    return {
        "t_star": float(t_star),
        "a0_dev_mean_fpr": float(a0_dev_mean_fpr),
        "max_fpr_increase": float(max_fpr_increase),
        "fpr_cap": float(fpr_cap),
        "selected": best,
        "num_candidates_evaluated": len(candidates),
        "num_feasible": len(feasible),
    }
