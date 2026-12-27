
"""POPE dataset loader for the VL4 capstone."""

import json
from pathlib import Path
from typing import Any

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]

POPE_SPLITS = ("random", "popular", "adversarial")


class POPEDataset:
    """Load POPE questions and their corresponding images."""

    def __init__(
        self,
        category: str,
        project_dir: str | Path = PROJECT_ROOT,
    ) -> None:
        if category not in POPE_SPLITS:
            raise ValueError(
                f"Invalid POPE category: {category}. "
                f"Choose from {POPE_SPLITS}."
            )

        self.category = category
        self.project_dir = Path(project_dir).resolve()

        self.data_file = (
            self.project_dir
            / "data"
            / "processed"
            / "POPE"
            / f"{category}.jsonl"
        )

        if not self.data_file.is_file():
            raise FileNotFoundError(
                f"POPE data file not found: {self.data_file}"
            )

        self.records = self._load_records()

        if not self.records:
            raise ValueError(
                f"The {category} POPE split contains no records."
            )

    def _load_records(self) -> list[dict[str, Any]]:
        """Read and validate the JSONL dataset."""

        records = []
        seen_ids = set()

        with self.data_file.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON at line {line_number}: {error}"
                    ) from error

                required_fields = {
                    "item_id",
                    "question",
                    "answer",
                    "image_path",
                }

                missing = required_fields - record.keys()

                if missing:
                    raise ValueError(
                        f"Missing fields at line {line_number}: {missing}"
                    )

                item_id = str(record["item_id"])

                if item_id in seen_ids:
                    raise ValueError(
                        f"Duplicate item ID: {item_id}"
                    )

                answer = str(record["answer"]).strip().lower()

                if answer not in {"yes", "no"}:
                    raise ValueError(
                        f"Invalid answer for {item_id}: {answer}"
                    )

                if record.get("category", self.category) != self.category:
                    raise ValueError(
                        f"Category mismatch for {item_id}"
                    )

                record["item_id"] = item_id
                record["answer"] = answer

                seen_ids.add(item_id)
                records.append(record)

        return records

    def __len__(self) -> int:
        """Return the number of questions in this split."""
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return one question together with its loaded image."""

        record = self.records[index]

        image_path = Path(record["image_path"])

        if not image_path.is_absolute():
            image_path = self.project_dir / image_path

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found for {record['item_id']}: "
                f"{image_path}"
            )

        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")

        return {
            "item_id": record["item_id"],
            "question": record["question"],
            "answer": record["answer"],
            "image": image,
            "image_path": str(image_path),
            "category": self.category,
            "image_source": record.get("image_source"),
            "question_id": record.get("question_id"),
        }
