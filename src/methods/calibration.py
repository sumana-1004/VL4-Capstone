"""Development-only threshold calibration for A1 margin classification.

Protocol (Claude review §12.2 & §12.4):
    - Fit ``t*`` strictly on development images (never test images).
    - Objective: maximize mean balanced accuracy averaged across the three
      POPE splits, subject to mean FPR <= A0_dev_FPR + ``max_fpr_increase``.
    - Default ``max_fpr_increase = 0.03`` (3 percentage points), predeclared
      before looking at data.
    - Reports the full threshold trade-off curve and error-predictiveness
      AUROC of ``-|m - t*|`` (and ``-|m|`` for A0).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import math
from statistics import mean
from typing import Any

from src.evaluation.metrics import binary_auroc, calculate_pope_metrics


def _eval_split_at_threshold(
    records: Sequence[Mapping[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    eval_recs = []
    for rec in records:
        margin = rec.get("logit_margin")
        if margin is None or not math.isfinite(float(margin)):
            raise ValueError(
                f"Record {rec.get('item_id')} missing finite logit_margin"
            )
        pred = "yes" if float(margin) > threshold else "no"
        eval_recs.append(
            {
                "item_id": rec["item_id"],
                "ground_truth": rec["ground_truth"],
                "predicted_label": pred,
            }
        )
    return calculate_pope_metrics(eval_recs)


def build_candidate_thresholds(
    records_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    grid_points: int = 201,
    include_zero: bool = True,
) -> list[float]:
    """Generate a deterministic threshold grid spanning observed dev margins."""
    margins: list[float] = []
    for recs in records_by_split.values():
        for rec in recs:
            m = rec.get("logit_margin")
            if m is None or not math.isfinite(float(m)):
                raise ValueError(
                    f"Record {rec.get('item_id')} missing finite logit_margin"
                )
            margins.append(float(m))

    if not margins:
        raise ValueError("Cannot build thresholds from empty records")
    lo, hi = min(margins), max(margins)
    if grid_points < 2:
        raise ValueError("grid_points must be >= 2")

    if math.isclose(lo, hi):
        candidates = {lo}
    else:
        step = (hi - lo) / (grid_points - 1)
        candidates = {lo + i * step for i in range(grid_points)}
    if include_zero:
        candidates.add(0.0)
    return sorted(candidates)


def evaluate_threshold_curve(
    dev_records_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    thresholds: Sequence[float] | None = None,
    grid_points: int = 201,
) -> list[dict[str, Any]]:
    """Compute per-split and macro-averaged metrics across candidate thresholds."""
    if not dev_records_by_split:
        raise ValueError("dev_records_by_split cannot be empty")
    split_names = sorted(dev_records_by_split)
    grid = (
        sorted(float(t) for t in thresholds)
        if thresholds is not None
        else build_candidate_thresholds(dev_records_by_split, grid_points=grid_points)
    )

    curve: list[dict[str, Any]] = []
    for t in grid:
        per_split = {
            name: _eval_split_at_threshold(dev_records_by_split[name], t)
            for name in split_names
        }
        curve.append(
            {
                "threshold": t,
                "mean_balanced_accuracy": mean(
                    per_split[s]["balanced_accuracy"] for s in split_names
                ),
                "mean_accuracy": mean(per_split[s]["accuracy"] for s in split_names),
                "mean_f1": mean(per_split[s]["f1"] for s in split_names),
                "mean_precision": mean(per_split[s]["precision"] for s in split_names),
                "mean_recall": mean(per_split[s]["recall"] for s in split_names),
                "mean_fpr": mean(per_split[s]["fpr"] for s in split_names),
                "mean_fnr": mean(per_split[s]["fnr"] for s in split_names),
                "mean_yes_ratio": mean(
                    per_split[s]["yes_ratio_parsed"] for s in split_names
                ),
                "per_split": per_split,
            }
        )
    return curve


def calibrate_margin_threshold(
    dev_records_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    max_fpr_increase: float = 0.03,
    thresholds: Sequence[float] | None = None,
    grid_points: int = 201,
) -> dict[str, Any]:
    """Select frozen ``t*`` on dev data only under a predeclared FPR cap.

    Guardrail:
        ``mean_fpr(t*) <= mean_fpr(A0_dev) + max_fpr_increase``

    Returns the selected threshold, A0 dev baseline stats, feasibility flag,
    the full trade-off curve, and error-predictiveness diagnostics.
    """
    if max_fpr_increase < 0.0 or not math.isfinite(max_fpr_increase):
        raise ValueError("max_fpr_increase must be finite and >= 0")

    split_names = sorted(dev_records_by_split)
    if not split_names:
        raise ValueError("dev_records_by_split cannot be empty")

    # Compute A0 development baseline metrics from actual stored greedy labels.
    a0_per_split = {
        name: calculate_pope_metrics(dev_records_by_split[name])
        for name in split_names
    }
    a0_mean_fpr = mean(a0_per_split[s]["fpr"] for s in split_names)
    a0_mean_bal_acc = mean(a0_per_split[s]["balanced_accuracy"] for s in split_names)
    fpr_cap = a0_mean_fpr + max_fpr_increase

    curve = evaluate_threshold_curve(
        dev_records_by_split,
        thresholds=thresholds,
        grid_points=grid_points,
    )

    feasible = [row for row in curve if row["mean_fpr"] <= fpr_cap + 1e-12]
    if not feasible:
        raise ValueError(
            f"No threshold satisfied mean FPR <= {fpr_cap:.4f} "
            f"(A0 dev mean FPR={a0_mean_fpr:.4f}, cap=+{max_fpr_increase:.4f})"
        )

    # Maximize mean balanced accuracy; tie-break by lower FPR, then |t| closest to 0.
    best = max(
        feasible,
        key=lambda row: (
            round(row["mean_balanced_accuracy"], 12),
            -round(row["mean_fpr"], 12),
            -abs(row["threshold"]),
        ),
    )

    t_star = float(best["threshold"])

    # Diagnostics: does proximity to threshold predict A1 / A0 errors on dev?
    err_diag = compute_error_predictiveness(dev_records_by_split, threshold=t_star)

    return {
        "t_star": t_star,
        "max_fpr_increase": max_fpr_increase,
        "a0_dev_mean_fpr": a0_mean_fpr,
        "a0_dev_mean_balanced_accuracy": a0_mean_bal_acc,
        "fpr_cap": fpr_cap,
        "selected_dev_metrics": best,
        "a0_dev_per_split": a0_per_split,
        "error_diagnostics_dev": err_diag,
        "curve": curve,
    }


def compute_error_predictiveness(
    records_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    threshold: float,
    gate_rates: Sequence[float] = (0.05, 0.10, 0.20, 0.30),
) -> dict[str, Any]:
    """Measure whether ``-|m - t*|`` predicts A1 errors (and ``-|m|`` for A0).

    Used for the §12.5 go/no-go check before running expensive A5 crops.
    """
    result: dict[str, Any] = {"threshold": threshold, "per_split": {}}

    for split_name, recs in sorted(records_by_split.items()):
        dists: list[float] = []
        a1_errs: list[int] = []
        abs_m: list[float] = []
        a0_errs: list[int] = []
        masses: list[float] = []

        for r in recs:
            m = float(r["logit_margin"])
            gt = str(r["ground_truth"]).strip().lower()
            a1_pred = "yes" if m > threshold else "no"
            a0_pred = str(r["predicted_label"]).strip().lower()

            dists.append(abs(m - threshold))
            a1_errs.append(int(a1_pred != gt))
            abs_m.append(abs(m))
            a0_errs.append(int(a0_pred != gt))
            if r.get("yes_no_mass") is not None:
                masses.append(float(r["yes_no_mass"]))

        auroc_a1 = binary_auroc([-d for d in dists], a1_errs)
        auroc_a0 = binary_auroc([-x for x in abs_m], a0_errs)

        total = len(recs)
        total_err = sum(a1_errs)
        coverage_by_rate: dict[str, dict[str, float | None]] = {}
        sorted_dists = sorted(dists)
        for rate in gate_rates:
            if not 0.0 < rate <= 1.0:
                continue
            k = max(1, int(round(rate * total)))
            tau = sorted_dists[min(k - 1, total - 1)]
            gated = [i for i, d in enumerate(dists) if d <= tau]
            gated_errs = sum(a1_errs[i] for i in gated)
            coverage_by_rate[f"{rate:.2f}"] = {
                "tau": tau,
                "actual_gate_rate": len(gated) / total if total else 0.0,
                "error_coverage": gated_errs / total_err if total_err else None,
                "gate_precision": gated_errs / len(gated) if gated else None,
            }

        result["per_split"][split_name] = {
            "total": total,
            "a1_error_count": total_err,
            "a0_error_count": sum(a0_errs),
            "auroc_neg_dist_for_a1_errors": auroc_a1,
            "auroc_neg_abs_m_for_a0_errors": auroc_a0,
            "mean_yes_no_mass": mean(masses) if masses else None,
            "min_yes_no_mass": min(masses) if masses else None,
            "gate_coverage": coverage_by_rate,
        }
    return result


def apply_frozen_threshold(
    records: Iterable[Mapping[str, Any]],
    threshold: float,
    method_name: str = "a1_margin",
) -> list[dict[str, Any]]:
    """Apply a frozen threshold ``t*`` to produce A1 prediction records.

    Sets ``answer`` to ``"Yes"`` or ``"No"`` to match the thresholded
    ``predicted_label``, while preserving the original A0 greedy text and
    parsed label in ``greedy_answer`` and ``greedy_predicted_label``.
    """
    out: list[dict[str, Any]] = []
    for rec in records:
        margin = rec.get("logit_margin")
        if margin is None or not math.isfinite(float(margin)):
            raise ValueError(
                f"Record {rec.get('item_id')} missing finite logit_margin"
            )
        pred = "yes" if float(margin) > threshold else "no"
        new_rec = dict(rec)
        # Preserve original A0 greedy prediction separately before updating.
        if "greedy_answer" not in new_rec:
            new_rec["greedy_answer"] = rec.get("answer")
        if "greedy_predicted_label" not in new_rec:
            new_rec["greedy_predicted_label"] = rec.get("predicted_label")
        new_rec["method"] = method_name
        new_rec["predicted_label"] = pred
        new_rec["answer"] = "Yes" if pred == "yes" else "No"
        new_rec["threshold_t_star"] = float(threshold)
        out.append(new_rec)
    return out
