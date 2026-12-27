
"""Safe JSONL storage and resumption for model predictions."""

import json
import os
from math import isfinite
from pathlib import Path
from collections.abc import Iterable, Mapping


REQUIRED_FIELDS = {
    "item_id",
    "model",
    "method",
    "answer",
    "predicted_label",
    "ground_truth",
    "latency_s",
}

IDENTITY_FIELDS = (
    "model",
    "method",
    "dataset",
    "category",
    "seed",
)


def validate_prediction(record: Mapping) -> None:
    """Validate one prediction record before it is stored."""
    if not isinstance(record, Mapping):
        raise TypeError("Prediction record must be a mapping")

    missing = REQUIRED_FIELDS - record.keys()

    if missing:
        raise ValueError(
            f"Prediction is missing required fields: {sorted(missing)}"
        )

    if not isinstance(record["item_id"], str) or not record["item_id"].strip():
        raise ValueError("item_id must be a non-empty string")

    for field in ("model", "method", "answer"):
        if not isinstance(record[field], str):
            raise ValueError(f"{field} must be a string")

    if record["ground_truth"] not in {"yes", "no"}:
        raise ValueError("ground_truth must be 'yes' or 'no'")

    if record["predicted_label"] not in {"yes", "no", "unparsed"}:
        raise ValueError(
            "predicted_label must be 'yes', 'no', or 'unparsed'"
        )

    latency = record["latency_s"]

    if isinstance(latency, bool) or not isinstance(latency, (int, float)):
        raise ValueError("latency_s must be a number")

    if not isfinite(latency) or latency < 0:
        raise ValueError("latency_s must be finite and non-negative")


def load_prediction_records(path: str | Path) -> list[dict]:
    """Load and validate all records from a JSONL prediction file."""
    path = Path(path)

    if not path.exists():
        return []

    records = []
    seen_ids = set()

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {path}"
                ) from exc

            validate_prediction(record)

            item_id = record["item_id"]

            if item_id in seen_ids:
                raise ValueError(
                    f"Duplicate item_id {item_id!r} on line {line_number}"
                )

            seen_ids.add(item_id)
            records.append(record)

    return records


class PredictionStore:
    """
    Append-only JSONL prediction store.

    A store represents one experiment. Model, method, dataset,
    category and seed must remain consistent within the file.

    Use one writer per prediction file.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.records = load_prediction_records(self.path)
        self.seen_ids = {record["item_id"] for record in self.records}

        self.identity = self._get_identity(self.records[0]) if self.records else None

    @staticmethod
    def _get_identity(record: Mapping) -> dict:
        return {
            field: record.get(field)
            for field in IDENTITY_FIELDS
        }

    @property
    def completed_count(self) -> int:
        """Number of examples already stored."""
        return len(self.seen_ids)

    def contains(self, item_id: str) -> bool:
        """Check whether an example has already been processed."""
        return item_id in self.seen_ids

    def missing_item_ids(self, item_ids: Iterable[str]) -> list[str]:
        """Return dataset IDs that do not yet have predictions."""
        missing = []
        requested_ids = set()

        for item_id in item_ids:
            if item_id in requested_ids:
                raise ValueError(f"Duplicate dataset item_id: {item_id!r}")

            requested_ids.add(item_id)

            if item_id not in self.seen_ids:
                missing.append(item_id)

        return missing

    def append(self, record: Mapping) -> None:
        """Validate and safely append one new prediction."""
        validate_prediction(record)

        item_id = record["item_id"]

        if item_id in self.seen_ids:
            raise ValueError(f"Prediction already exists for {item_id!r}")

        new_identity = self._get_identity(record)

        if self.identity is not None and new_identity != self.identity:
            raise ValueError(
                "Prediction belongs to a different experiment. "
                f"Expected {self.identity}, received {new_identity}"
            )

        self.path.parent.mkdir(parents=True, exist_ok=True)

        serialized = json.dumps(
            dict(record),
            ensure_ascii=False,
            allow_nan=False,
        )

        with self.path.open("a", encoding="utf-8") as file:
            file.write(serialized + "\n")
            file.flush()
            os.fsync(file.fileno())

        self.seen_ids.add(item_id)
        self.records.append(dict(record))

        if self.identity is None:
            self.identity = new_identity
