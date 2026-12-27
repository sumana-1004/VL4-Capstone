
"""Safe JSONL storage and resumption for model predictions."""

import json
import os
from math import isfinite
from pathlib import Path
from collections.abc import Iterable, Mapping
from typing import Any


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

OPTIONAL_FLOAT_FIELDS = (
    "yes_logit",
    "no_logit",
    "logit_margin",
    "margin_max_diff",
    "yes_no_mass",
    "restricted_p_yes",
    "restricted_entropy",
    "scores_vs_logits_max_diff",
    "crop_margin",
    "combined_score",
)

OPTIONAL_UNIT_INTERVAL_FIELDS = (
    "yes_no_mass",
    "restricted_p_yes",
    "restricted_entropy",
)

OPTIONAL_BOOL_FIELDS = (
    "used_raw_logits",
    "crop_triggered",
    "crop_out_of_visible_square",
    "object_span_found",
)


def validate_optional_telemetry(record: Mapping) -> None:
    """Validate optional A1/A5/A6 telemetry fields if present and not None."""
    for field in OPTIONAL_FLOAT_FIELDS:
        if field not in record or record[field] is None:
            continue
        val = record[field]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"{field} must be a finite number or None")
        if not isfinite(val):
            raise ValueError(f"{field} must be finite")
        if field in OPTIONAL_UNIT_INTERVAL_FIELDS and not 0.0 <= float(val) <= 1.0:
            raise ValueError(f"{field} must be in [0, 1]")

    for field in OPTIONAL_BOOL_FIELDS:
        if field not in record or record[field] is None:
            continue
        if not isinstance(record[field], bool):
            raise ValueError(f"{field} must be a bool or None")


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

    validate_optional_telemetry(record)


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

    def __init__(self, path: str | Path, fsync_every: int = 1):
        if isinstance(fsync_every, bool) or not isinstance(fsync_every, int) or fsync_every < 1:
            raise ValueError("fsync_every must be a positive integer")
        self.path = Path(path)
        self.fsync_every = fsync_every
        self._writes_since_fsync = 0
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
            self._writes_since_fsync += 1
            if self._writes_since_fsync >= self.fsync_every:
                os.fsync(file.fileno())
                self._writes_since_fsync = 0

        self.seen_ids.add(item_id)
        self.records.append(dict(record))

        if self.identity is None:
            self.identity = new_identity


def read_legacy_predictions(path: str | Path) -> dict[str, Any]:
    """Read-only audit loader for legacy baseline JSONLs without modifying them.

    Unlike ``PredictionStore``, this never appends or rewrites files, and
    reports missing provenance fields and duplicate/invalid lines cleanly.
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Legacy prediction file not found: {target}")

    records: list[dict] = []
    invalid_lines: list[dict] = []
    duplicate_ids: list[str] = []
    seen_ids: set[str] = set()
    missing_provenance: dict[str, int] = {
        field: 0 for field in ("dataset", "category", "seed", "image_source", "model_revision")
    }
    models: set[str] = set()
    methods: set[str] = set()

    with target.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                invalid_lines.append({"line": line_number, "error": str(exc)})
                continue
            try:
                validate_prediction(rec)
            except (TypeError, ValueError) as exc:
                invalid_lines.append({"line": line_number, "error": str(exc)})
                continue

            item_id = rec["item_id"]
            if item_id in seen_ids:
                duplicate_ids.append(item_id)
            else:
                seen_ids.add(item_id)
                records.append(rec)

            models.add(rec["model"])
            methods.add(rec["method"])
            for field in missing_provenance:
                if field not in rec or rec[field] is None:
                    missing_provenance[field] += 1

    return {
        "path": str(target),
        "valid_records": len(records),
        "unique_item_ids": len(seen_ids),
        "invalid_lines": invalid_lines,
        "duplicate_ids": duplicate_ids,
        "models": sorted(models),
        "methods": sorted(methods),
        "missing_provenance_counts": missing_provenance,
        "records": records,
    }
