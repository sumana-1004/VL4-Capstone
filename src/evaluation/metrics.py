
"""Evaluation metrics for binary vision-language model benchmarks."""

from collections.abc import Iterable, Mapping
from math import isfinite
from statistics import mean, median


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
    text = text.lstrip(" \t\r\n:;,-")

    first_word = text.split(maxsplit=1)[0].strip(".,!?;:\"'`()[]{}")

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
        "f1": f1,
        "yes_ratio_parsed": yes_predictions / parsed if parsed else 0.0,
        "yes_ratio_all": yes_predictions / total,
        "true_positive": true_positive,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "mean_latency_s": mean(latencies) if latencies else None,
        "median_latency_s": median(latencies) if latencies else None,
        "latency_count": len(latencies),
    }
