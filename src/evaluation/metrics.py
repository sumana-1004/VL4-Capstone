
"""Evaluation metrics for binary vision-language model benchmarks."""

from collections.abc import Callable, Iterable, Mapping
import math
from math import isfinite
import random
from statistics import mean, median
from typing import Any


def _percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile without requiring NumPy."""
    if not values:
        raise ValueError("Cannot compute percentile of an empty list")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def parse_binary_answer(raw_answer: str) -> str:
    """
    Convert a model's raw answer into 'yes', 'no', or 'unparsed'.

    The original answer must always be stored separately.
    This function only produces an evaluation label.
    """
    if not isinstance(raw_answer, str):
        raise TypeError("raw_answer must be a string")

    text = raw_answer.strip().lower()

    if not text:
        return "unparsed"

    # Remove common leading formatting and punctuation.
    text = text.lstrip(" \t\r\n:;,-*\"'`()[]{}")

    if not text:
        return "unparsed"

    parts = text.split(maxsplit=1)
    if not parts:
        return "unparsed"

    first_word = parts[0].strip(".,!?;:\"'`()[]{*}")

    if not first_word:
        return "unparsed"

    if first_word == "yes":
        return "yes"

    if first_word == "no":
        return "no"

    return "unparsed"


def calculate_pope_metrics(records: Iterable[Mapping]) -> dict:
    """
    Calculate POPE metrics from prediction records.

    Required fields:
        ground_truth: Ground-truth yes/no answer.
        predicted_label: Parsed yes/no/unparsed prediction.
        latency_s: Optional generation latency in seconds.

    Unparsed answers are excluded from parsed-only classification
    metrics, but count as incorrect in strict all-record accuracy.
    """
    records = list(records)

    if not records:
        raise ValueError("Cannot calculate metrics on an empty dataset")

    true_positive = 0
    true_negative = 0
    false_positive = 0
    false_negative = 0
    unparsed = 0

    yes_predictions = 0
    total_positive = 0
    latencies = []

    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"Record {index} must be a mapping")

        if "ground_truth" not in record or "predicted_label" not in record:
            raise ValueError(
                f"Record {index} must contain ground_truth and predicted_label"
            )

        actual = str(record["ground_truth"]).strip().lower()
        if actual == "yes":
            total_positive += 1
        predicted = str(record["predicted_label"]).strip().lower()

        if actual not in {"yes", "no"}:
            raise ValueError(f"Record {index} has invalid answer: {actual}")

        if predicted not in {"yes", "no", "unparsed"}:
            raise ValueError(
                f"Record {index} has invalid predicted label: {predicted}"
            )

        if predicted == "unparsed":
            unparsed += 1
        else:
            if predicted == "yes":
                yes_predictions += 1

            if actual == "yes" and predicted == "yes":
                true_positive += 1
            elif actual == "no" and predicted == "no":
                true_negative += 1
            elif actual == "no" and predicted == "yes":
                false_positive += 1
            elif actual == "yes" and predicted == "no":
                false_negative += 1

        if "latency_s" in record and record["latency_s"] is not None:
            latency = record["latency_s"]

            if isinstance(latency, bool) or not isinstance(latency, (int, float)):
                raise ValueError(f"Record {index} has invalid latency")

            if not isfinite(latency) or latency < 0:
                raise ValueError(f"Record {index} has invalid latency")

            latencies.append(float(latency))

    total = len(records)
    parsed = total - unparsed

    correct = true_positive + true_negative

    accuracy = correct / parsed if parsed else 0.0
    strict_accuracy = correct / total

    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative

    precision = (
        true_positive / precision_denominator
        if precision_denominator
        else 0.0
    )

    recall = (
        true_positive / recall_denominator
        if recall_denominator
        else 0.0
    )

    recall_all = (
        true_positive / total_positive
        if total_positive
        else 0.0
    )

    f1_denominator = precision + recall

    f1 = (
        2 * precision * recall / f1_denominator
        if f1_denominator
        else 0.0
    )

    total_negative = total - total_positive
    fpr_denominator = false_positive + true_negative
    fpr = false_positive / fpr_denominator if fpr_denominator else 0.0
    fnr = false_negative / recall_denominator if recall_denominator else 0.0
    specificity = true_negative / fpr_denominator if fpr_denominator else 0.0
    balanced_accuracy = 0.5 * (recall + specificity)

    strict_recall = true_positive / total_positive if total_positive else 0.0
    strict_specificity = true_negative / total_negative if total_negative else 0.0
    strict_balanced_accuracy = 0.5 * (strict_recall + strict_specificity)

    yes_ratio_parsed = yes_predictions / parsed if parsed else 0.0
    gt_yes_ratio = total_positive / total

    return {
        "total": total,
        "parsed": parsed,
        "unparsed": unparsed,
        "parse_rate": parsed / total,
        "accuracy": accuracy,
        "strict_accuracy": strict_accuracy,
        "precision": precision,
        "recall": recall,
        "recall_all": recall_all,
        "strict_recall": strict_recall,
        "specificity": specificity,
        "strict_specificity": strict_specificity,
        "balanced_accuracy": balanced_accuracy,
        "strict_balanced_accuracy": strict_balanced_accuracy,
        "fpr": fpr,
        "fnr": fnr,
        "f1": f1,
        "yes_ratio_parsed": yes_ratio_parsed,
        "yes_ratio_all": yes_predictions / total,
        "yes_ratio_bias": yes_ratio_parsed - gt_yes_ratio,
        "true_positive": true_positive,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "mean_latency_s": mean(latencies) if latencies else None,
        "median_latency_s": median(latencies) if latencies else None,
        "p95_latency_s": _percentile(latencies, 95.0) if latencies else None,
        "total_latency_s": sum(latencies) if latencies else None,
        "latency_count": len(latencies),
    }


def compute_flip_summary(
    base_records: Iterable[Mapping[str, Any]],
    cand_records: Iterable[Mapping[str, Any]],
) -> dict[str, int]:
    """Compare paired records and count flips by direction and correctness."""
    base_map = {str(r["item_id"]): r for r in base_records}
    cand_map = {str(r["item_id"]): r for r in cand_records}
    if set(base_map) != set(cand_map):
        raise ValueError("base_records and cand_records must contain identical item_ids")

    summary = {
        "total": len(base_map),
        "unchanged": 0,
        "wrong_to_right": 0,
        "right_to_wrong": 0,
        "wrong_to_wrong": 0,
        "fp_to_tn": 0,
        "fn_to_tp": 0,
        "tn_to_fp": 0,
        "tp_to_fn": 0,
        "unparsed_to_right": 0,
        "right_to_unparsed": 0,
    }

    for item_id, base_r in base_map.items():
        cand_r = cand_map[item_id]
        gt = str(base_r["ground_truth"]).strip().lower()
        cand_gt = str(cand_r["ground_truth"]).strip().lower()
        if gt != cand_gt:
            raise ValueError(f"Ground-truth mismatch for {item_id}: {gt} vs {cand_gt}")
        b_pred = str(base_r["predicted_label"]).strip().lower()
        c_pred = str(cand_r["predicted_label"]).strip().lower()

        if b_pred == c_pred:
            summary["unchanged"] += 1
            continue

        b_ok = b_pred == gt
        c_ok = c_pred == gt
        if not b_ok and c_ok:
            summary["wrong_to_right"] += 1
            if b_pred == "yes" and c_pred == "no":
                summary["fp_to_tn"] += 1
            elif b_pred == "no" and c_pred == "yes":
                summary["fn_to_tp"] += 1
            elif b_pred == "unparsed":
                summary["unparsed_to_right"] += 1
        elif b_ok and not c_ok:
            summary["right_to_wrong"] += 1
            if b_pred == "no" and c_pred == "yes":
                summary["tn_to_fp"] += 1
            elif b_pred == "yes" and c_pred == "no":
                summary["tp_to_fn"] += 1
            elif c_pred == "unparsed":
                summary["right_to_unparsed"] += 1
        else:
            summary["wrong_to_wrong"] += 1

    return summary


def exact_mcnemar_test(
    base_records: Iterable[Mapping[str, Any]],
    cand_records: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Two-sided exact McNemar binomial test on paired predictions.

    Note: McNemar treats questions as independent and ignores image clustering.
    Use image-clustered paired bootstrap as the primary uncertainty interval.
    """
    flips = compute_flip_summary(base_records, cand_records)
    b = flips["right_to_wrong"]
    c = flips["wrong_to_right"]
    n = b + c
    if n == 0:
        return {"b_right_to_wrong": 0, "c_wrong_to_right": 0, "n_discordant": 0, "p_value": 1.0}

    k = min(b, c)
    # Exact two-sided binomial p-value for p=0.5 using log-factorials for stability.
    log_denom = n * math.log(2.0)
    tail = sum(
        math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_denom)
        for i in range(k + 1)
    )
    p_value = min(1.0, 2.0 * tail)
    return {
        "b_right_to_wrong": b,
        "c_wrong_to_right": c,
        "n_discordant": n,
        "p_value": p_value,
    }


def paired_image_bootstrap(
    base_records: Iterable[Mapping[str, Any]],
    cand_records: Iterable[Mapping[str, Any]],
    metric_key: str = "balanced_accuracy",
    n_resamples: int = 10000,
    seed: int = 42,
    ci_level: float = 0.95,
) -> dict[str, Any]:
    """Paired bootstrap resampling whole images (clusters) for difference CIs."""
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    if not 0.0 < ci_level < 1.0:
        raise ValueError("ci_level must be in (0, 1)")

    base_map = {str(r["item_id"]): r for r in base_records}
    cand_map = {str(r["item_id"]): r for r in cand_records}
    if set(base_map) != set(cand_map):
        raise ValueError("base_records and cand_records must have identical item_ids")

    groups_base: dict[str, list[Mapping[str, Any]]] = {}
    groups_cand: dict[str, list[Mapping[str, Any]]] = {}
    for item_id, base_r in base_map.items():
        img = base_r.get("image_source")
        if not img:
            raise ValueError(f"Record {item_id} missing image_source for clustered bootstrap")
        key = str(img)
        groups_base.setdefault(key, []).append(base_r)
        groups_cand.setdefault(key, []).append(cand_map[item_id])

    image_keys = sorted(groups_base)
    n_images = len(image_keys)

    base_obs = float(calculate_pope_metrics(base_map.values())[metric_key])
    cand_obs = float(calculate_pope_metrics(cand_map.values())[metric_key])
    delta_obs = cand_obs - base_obs

    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(n_resamples):
        sampled_base: list[Mapping[str, Any]] = []
        sampled_cand: list[Mapping[str, Any]] = []
        for _idx in range(n_images):
            key = image_keys[rng.randrange(n_images)]
            sampled_base.extend(groups_base[key])
            sampled_cand.extend(groups_cand[key])
        b_val = float(calculate_pope_metrics(sampled_base)[metric_key])
        c_val = float(calculate_pope_metrics(sampled_cand)[metric_key])
        deltas.append(c_val - b_val)

    alpha = 1.0 - ci_level
    ci_low = _percentile(deltas, 100.0 * (alpha / 2.0))
    ci_high = _percentile(deltas, 100.0 * (1.0 - alpha / 2.0))

    return {
        "metric": metric_key,
        "n_images": n_images,
        "n_resamples": n_resamples,
        "seed": seed,
        "base": base_obs,
        "candidate": cand_obs,
        "delta": delta_obs,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_level": ci_level,
    }


def compute_latency_overhead(
    base_records: Iterable[Mapping[str, Any]],
    cand_records: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute paired latency statistics and relative overhead vs baseline."""
    base_map = {str(r["item_id"]): r for r in base_records}
    cand_map = {str(r["item_id"]): r for r in cand_records}
    if set(base_map) != set(cand_map):
        raise ValueError("base_records and cand_records must have identical item_ids")

    base_lat = [float(base_map[i]["latency_s"]) for i in sorted(base_map)]
    cand_lat = [float(cand_map[i]["latency_s"]) for i in sorted(cand_map)]
    base_mean = mean(base_lat)
    cand_mean = mean(cand_lat)
    overhead_pct = ((cand_mean - base_mean) / base_mean * 100.0) if base_mean > 0 else None

    return {
        "base_mean_s": base_mean,
        "base_median_s": median(base_lat),
        "base_p95_s": _percentile(base_lat, 95.0),
        "cand_mean_s": cand_mean,
        "cand_median_s": median(cand_lat),
        "cand_p95_s": _percentile(cand_lat, 95.0),
        "delta_mean_s": cand_mean - base_mean,
        "overhead_pct": overhead_pct,
    }


def binary_auroc(scores: Iterable[float], labels: Iterable[int]) -> float | None:
    """Compute exact Mann-Whitney U AUROC without external dependencies.

    Returns ``None`` if labels contain only one class.
    """
    score_list = [float(s) for s in scores]
    label_list = [int(y) for y in labels]
    if len(score_list) != len(label_list):
        raise ValueError("scores and labels must have equal length")
    if not score_list:
        raise ValueError("scores and labels cannot be empty")
    if any(not isfinite(s) for s in score_list):
        raise ValueError("scores must all be finite")
    if any(y not in (0, 1) for y in label_list):
        raise ValueError("labels must be binary (0 or 1)")

    n_pos = sum(label_list)
    n_neg = len(label_list) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    # Sort by score ascending and assign average ranks for ties.
    indexed = sorted(enumerate(score_list), key=lambda pair: pair[1])
    ranks = [0.0] * len(score_list)
    i = 0
    while i < len(indexed):
        j = i
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j

    pos_rank_sum = sum(r for r, y in zip(ranks, label_list) if y == 1)
    u_stat = pos_rank_sum - (n_pos * (n_pos + 1)) / 2.0
    return u_stat / (n_pos * n_neg)
