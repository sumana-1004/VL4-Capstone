import pytest
from src.evaluation.metrics import (
    parse_binary_answer,
    calculate_pope_metrics,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Yes", "yes"),
        ("No", "no"),
        ("YES, there is a dog.", "yes"),
        ("No, there is no dog.", "no"),
        (" yes ", "yes"),
        ("No.", "no"),
        ("", "unparsed"),
        ("Maybe", "unparsed"),
        ("I can see a dog.", "unparsed"),
    ],
)
def test_parse_binary_answer(raw, expected):
    assert parse_binary_answer(raw) == expected


def test_parse_rejects_non_string():
    with pytest.raises(TypeError):
        parse_binary_answer(None)


def test_calculate_pope_metrics():
    records = [
        {"ground_truth": "yes", "predicted_label": "yes", "latency_s": 1.0},
        {"ground_truth": "yes", "predicted_label": "no", "latency_s": 2.0},
        {"ground_truth": "no", "predicted_label": "no", "latency_s": 3.0},
        {"ground_truth": "no", "predicted_label": "yes", "latency_s": 4.0},
        {"ground_truth": "yes", "predicted_label": "unparsed", "latency_s": 5.0},
    ]
    result = calculate_pope_metrics(records)
    assert result["total"] == 5
    assert result["parsed"] == 4
    assert result["unparsed"] == 1
    assert result["true_positive"] == 1
    assert result["true_negative"] == 1
    assert result["false_positive"] == 1
    assert result["false_negative"] == 1
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["strict_accuracy"] == pytest.approx(0.4)
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["recall_all"] == pytest.approx(1 / 3)
    assert result["f1"] == pytest.approx(0.5)
    assert result["parse_rate"] == pytest.approx(0.8)
    assert result["yes_ratio_parsed"] == pytest.approx(0.5)
    assert result["yes_ratio_all"] == pytest.approx(0.4)
    assert result["mean_latency_s"] == pytest.approx(3.0)
    assert result["median_latency_s"] == pytest.approx(3.0)


def test_empty_records_are_rejected():
    with pytest.raises(ValueError):
        calculate_pope_metrics([])


def test_invalid_ground_truth_is_rejected():
    records = [{"ground_truth": "maybe", "predicted_label": "yes"}]
    with pytest.raises(ValueError):
        calculate_pope_metrics(records)


def test_invalid_prediction_is_rejected():
    records = [{"ground_truth": "yes", "predicted_label": "maybe"}]
    with pytest.raises(ValueError):
        calculate_pope_metrics(records)


def test_missing_latency_is_allowed():
    records = [
        {"ground_truth": "yes", "predicted_label": "yes"},
        {"ground_truth": "no", "predicted_label": "no"},
    ]
    result = calculate_pope_metrics(records)
    assert result["latency_count"] == 0
    assert result["mean_latency_s"] is None


def test_invalid_latency_is_rejected():
    records = [{"ground_truth": "yes", "predicted_label": "yes", "latency_s": -1}]
    with pytest.raises(ValueError):
        calculate_pope_metrics(records)
