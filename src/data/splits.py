"""Deterministic image-grouped POPE splits and unique-pair deduplication."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def normalize_image_key(image_source: str) -> str:
    """Return canonical image stem without a trailing .jpg extension."""
    if not isinstance(image_source, str) or not image_source.strip():
        raise ValueError("image_source must be a non-empty string")
    name = image_source.strip()
    if name.lower().endswith(".jpg"):
        name = name[:-4]
    if not name:
        raise ValueError("image_source cannot be empty after stripping .jpg")
    return name


def hash_image_key(image_source: str, seed_prefix: str = "vl4-42:") -> str:
    """Hash an image name reproducibly (matches review §12.4 protocol)."""
    stem = normalize_image_key(image_source)
    return hashlib.sha256((seed_prefix + stem + ".jpg").encode("utf-8")).hexdigest()


def make_image_grouped_split(
    image_sources: Iterable[str],
    dev_count: int = 100,
    seed_prefix: str = "vl4-42:",
) -> dict[str, Any]:
    """Deterministically partition unique images into dev and test sets.

    All questions sharing an ``image_source`` stay in the same partition.
    """
    unique_images = sorted({normalize_image_key(img) for img in image_sources})
    if not unique_images:
        raise ValueError("Cannot split an empty collection of image sources")
    if dev_count <= 0 or dev_count >= len(unique_images):
        raise ValueError(
            f"dev_count ({dev_count}) must be between 1 and {len(unique_images) - 1}"
        )

    ordered = sorted(
        unique_images,
        key=lambda img: hash_image_key(img, seed_prefix=seed_prefix),
    )
    dev_images = sorted(ordered[:dev_count])
    test_images = sorted(ordered[dev_count:])

    overlap = set(dev_images) & set(test_images)
    if overlap:
        raise RuntimeError(f"Image overlap detected between dev and test: {overlap}")

    return {
        "seed_prefix": seed_prefix,
        "total_images": len(unique_images),
        "dev_count": len(dev_images),
        "test_count": len(test_images),
        "dev_images": dev_images,
        "test_images": test_images,
    }


def assign_split(records: Iterable[Mapping[str, Any]], split_manifest: Mapping[str, Any]) -> tuple[list[dict], list[dict]]:
    """Partition prediction/dataset records strictly by ``image_source``."""
    dev_set = {normalize_image_key(img) for img in split_manifest["dev_images"]}
    test_set = {normalize_image_key(img) for img in split_manifest["test_images"]}
    if dev_set & test_set:
        raise ValueError("split_manifest has overlapping dev and test images")

    dev_records: list[dict] = []
    test_records: list[dict] = []
    for index, record in enumerate(records):
        if "image_source" not in record or not record["image_source"]:
            raise ValueError(
                f"Record {index} ({record.get('item_id')}) is missing image_source"
            )
        key = normalize_image_key(str(record["image_source"]))
        if key in dev_set:
            dev_records.append(dict(record))
        elif key in test_set:
            test_records.append(dict(record))
        else:
            raise ValueError(
                f"Record {record.get('item_id')} has unknown image_source {key!r}"
            )
    return dev_records, test_records


def build_unique_pope_pairs(
    records_by_split: Mapping[str, Iterable[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Deduplicate ``(image_source, question)`` pairs across POPE splits.

    Verifies that every duplicate pair carries a consistent ground-truth label.
    Returns ``unique_pairs`` (each with ``pair_id``, ``members`` listing
    ``(split, item_id)``) and per-split statistics.
    """
    pair_map: dict[tuple[str, str], dict[str, Any]] = {}
    split_counts: dict[str, int] = {}
    all_images: set[str] = set()

    for split_name, records in records_by_split.items():
        count = 0
        for rec in records:
            image_source = rec.get("image_source")
            if not image_source:
                raise ValueError(
                    f"Record {rec.get('item_id')} in split {split_name} lacks image_source"
                )
            img_key = normalize_image_key(str(image_source))
            question = str(rec["question"]).strip()
            answer = str(rec["answer"]).strip().lower()
            if answer not in {"yes", "no"}:
                raise ValueError(f"Invalid answer {answer!r} for {rec.get('item_id')}")

            key = (img_key, question)
            all_images.add(img_key)
            count += 1

            if key not in pair_map:
                pair_hash = hashlib.sha256(
                    f"{img_key}\t{question}".encode("utf-8")
                ).hexdigest()[:16]
                pair_map[key] = {
                    "pair_id": f"pair_{pair_hash}",
                    "image_source": img_key,
                    "image_path": rec.get("image_path"),
                    "question": question,
                    "answer": answer,
                    "members": [],
                }
            elif pair_map[key]["answer"] != answer:
                raise ValueError(
                    f"Inconsistent ground truth for ({img_key}, {question!r}): "
                    f"{pair_map[key]['answer']} vs {answer}"
                )

            pair_map[key]["members"].append(
                {
                    "split": split_name,
                    "item_id": str(rec["item_id"]),
                    "question_id": rec.get("question_id"),
                }
            )
        split_counts[split_name] = count

    unique_pairs = sorted(
        pair_map.values(),
        key=lambda item: (item["image_source"], item["question"]),
    )
    return {
        "unique_pairs": unique_pairs,
        "total_images": len(all_images),
        "total_unique_pairs": len(unique_pairs),
        "split_counts": split_counts,
    }


def save_split_manifest(path: str | Path, split_manifest: Mapping[str, Any]) -> Path:
    """Atomically save a split manifest JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    payload = json.dumps(dict(split_manifest), indent=2, ensure_ascii=False, allow_nan=False)
    with tmp_path.open("w", encoding="utf-8") as handle:
        handle.write(payload + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, target)
    return target


def load_split_manifest(path: str | Path) -> dict[str, Any]:
    """Load and validate a saved image-grouped split manifest."""
    target = Path(path)
    with target.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    required = {"seed_prefix", "dev_images", "test_images"}
    missing = required - data.keys()
    if missing:
        raise ValueError(f"Split manifest missing keys: {sorted(missing)}")

    dev_set = {normalize_image_key(x) for x in data["dev_images"]}
    test_set = {normalize_image_key(x) for x in data["test_images"]}
    if dev_set & test_set:
        raise ValueError("Loaded split manifest contains overlapping dev/test images")
    return data


def summarize_split_counts(
    records_by_split: Mapping[str, Iterable[Mapping[str, Any]]],
    split_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute exact image, unique-pair, and per-split label counts."""
    dev_images = {normalize_image_key(x) for x in split_manifest["dev_images"]}
    summary: dict[str, Any] = {"dev": {}, "test": {}}
    seen_pairs: dict[str, set[tuple[str, str]]] = {"dev": set(), "test": set()}
    seen_imgs: dict[str, set[str]] = {"dev": set(), "test": set()}

    for split_name, records in records_by_split.items():
        buckets: dict[str, dict[str, int]] = {
            "dev": defaultdict(int),
            "test": defaultdict(int),
        }
        for rec in records:
            img = normalize_image_key(str(rec["image_source"]))
            part = "dev" if img in dev_images else "test"
            label = str(rec["answer"]).strip().lower()
            buckets[part]["total"] += 1
            buckets[part][label] += 1
            seen_imgs[part].add(img)
            seen_pairs[part].add((img, str(rec["question"]).strip()))

        for part in ("dev", "test"):
            summary[part][split_name] = dict(buckets[part])

    summary["dev_images"] = len(seen_imgs["dev"])
    summary["test_images"] = len(seen_imgs["test"])
    summary["dev_unique_pairs"] = len(seen_pairs["dev"])
    summary["test_unique_pairs"] = len(seen_pairs["test"])
    return summary
