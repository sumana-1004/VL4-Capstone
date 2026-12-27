
import json

import pytest

from src.evaluation.predictions import (
    PredictionStore,
    load_prediction_records,
    validate_prediction,
)


def make_record(item_id="item_1", **overrides):
    record = {
        "item_id": item_id,
        "model": "llava-1.5-7b",
        "method": "baseline",
        "dataset": "POPE",
        "category": "random",
        "seed": 42,
        "answer": "Yes, there is a dog.",
        "predicted_label": "yes",
        "ground_truth": "yes",
        "latency_s": 1.25,
    }

    record.update(overrides)
    return record


def test_valid_prediction_is_accepted():
    validate_prediction(make_record())


def test_missing_required_field_is_rejected():
    record = make_record()
    del record["item_id"]

    with pytest.raises(ValueError, match="missing required fields"):
        validate_prediction(record)


def test_invalid_prediction_label_is_rejected():
    record = make_record(predicted_label="maybe")

    with pytest.raises(ValueError, match="predicted_label"):
        validate_prediction(record)


def test_invalid_ground_truth_is_rejected():
    record = make_record(ground_truth="maybe")

    with pytest.raises(ValueError, match="ground_truth"):
        validate_prediction(record)


@pytest.mark.parametrize("latency", [-1, float("inf"), float("nan"), True])
def test_invalid_latency_is_rejected(latency):
    record = make_record(latency_s=latency)

    with pytest.raises(ValueError, match="latency_s"):
        validate_prediction(record)


def test_new_store_starts_empty(tmp_path):
    path = tmp_path / "predictions.jsonl"

    store = PredictionStore(path)

    assert store.completed_count == 0
    assert store.records == []
    assert not path.exists()


def test_append_creates_file_and_saves_record(tmp_path):
    path = tmp_path / "predictions.jsonl"
    store = PredictionStore(path)
    record = make_record()

    store.append(record)

    saved = load_prediction_records(path)

    assert len(saved) == 1
    assert saved[0] == record
    assert store.completed_count == 1


def test_duplicate_prediction_is_rejected(tmp_path):
    store = PredictionStore(tmp_path / "predictions.jsonl")
    record = make_record()

    store.append(record)

    with pytest.raises(ValueError, match="already exists"):
        store.append(record)


def test_store_can_resume_existing_file(tmp_path):
    path = tmp_path / "predictions.jsonl"

    first_store = PredictionStore(path)
    first_store.append(make_record("item_1"))
    first_store.append(make_record("item_2"))

    resumed_store = PredictionStore(path)

    assert resumed_store.completed_count == 2
    assert resumed_store.contains("item_1")
    assert resumed_store.contains("item_2")


def test_missing_item_ids_identifies_unfinished_examples(tmp_path):
    store = PredictionStore(tmp_path / "predictions.jsonl")
    store.append(make_record("item_1"))
    store.append(make_record("item_3"))

    missing = store.missing_item_ids(
        ["item_1", "item_2", "item_3", "item_4"]
    )

    assert missing == ["item_2", "item_4"]


def test_duplicate_dataset_ids_are_rejected(tmp_path):
    store = PredictionStore(tmp_path / "predictions.jsonl")

    with pytest.raises(ValueError, match="Duplicate dataset item_id"):
        store.missing_item_ids(["item_1", "item_1"])


def test_different_experiment_cannot_be_appended(tmp_path):
    store = PredictionStore(tmp_path / "predictions.jsonl")
    store.append(make_record("item_1"))

    different_experiment = make_record(
        "item_2",
        method="vcd",
    )

    with pytest.raises(ValueError, match="different experiment"):
        store.append(different_experiment)


def test_duplicate_ids_in_existing_file_are_detected(tmp_path):
    path = tmp_path / "predictions.jsonl"
    record = make_record()

    path.write_text(
        json.dumps(record) + "\n" + json.dumps(record) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate item_id"):
        PredictionStore(path)


def test_corrupted_jsonl_is_detected(tmp_path):
    path = tmp_path / "predictions.jsonl"
    path.write_text('{"item_id": "broken"\n', encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        load_prediction_records(path)
