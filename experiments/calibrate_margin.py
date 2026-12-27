"""Build image-grouped split, calibrate A1 threshold on dev only, and evaluate.

Modes:
    1. Calibration mode (default, without ``--evaluate-test``):
       - Verifies dataset completeness (defaults: 500 images, 100 dev images,
         3,000 unique records per split).
       - Fits ``t*`` strictly on DEVELOPMENT images.
       - Writes ``dev_threshold_curve.csv`` and ``frozen_a1_threshold.json``.
       - Refuses to overwrite an existing frozen file unless ``--overwrite-frozen``.
       - Never opens or reports test metrics.

    2. Test evaluation mode (``--evaluate-test``):
       - NEVER refits or overwrites ``frozen_a1_threshold.json``.
       - Loads the frozen threshold file, verifies split manifest SHA-256,
         input file SHA-256 hashes, and ``max_fpr_increase``.
       - Evaluates A0 vs A1 on the TEST partition only.
       - Exports per-split test JSONLs (``exports/a0_{split}_test.jsonl`` and
         ``exports/a1_{split}_test.jsonl``) where A1's ``answer`` matches its
         thresholded ``predicted_label`` while preserving ``greedy_answer``.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.pope_data import POPE_SPLITS
from src.data.splits import (
    assign_split,
    load_split_manifest,
    make_image_grouped_split,
    normalize_image_key,
    save_split_manifest,
)
from src.evaluation.metrics import (
    calculate_pope_metrics,
    compute_flip_summary,
    exact_mcnemar_test,
    paired_image_bootstrap,
)
from src.evaluation.predictions import PredictionStore, load_prediction_records
from src.methods.calibration import apply_frozen_threshold, calibrate_margin_threshold
from src.utils.repro import get_git_commit, load_manifest, sha256_file, write_manifest


def _expand_unique_pairs(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_split: dict[str, list[dict[str, Any]]] = {sp: [] for sp in POPE_SPLITS}
    seen_ids: dict[str, set[str]] = {sp: set() for sp in POPE_SPLITS}
    for rec in records:
        members = rec.get("members")
        if not members:
            raise ValueError("unique-pairs JSONL records must contain 'members'")
        for m in members:
            sp = m["split"]
            item_id = str(m["item_id"])
            if item_id in seen_ids[sp]:
                raise ValueError(f"Duplicate item_id {item_id!r} expanded into split {sp!r}")
            seen_ids[sp].add(item_id)
            expanded = dict(rec)
            expanded["item_id"] = item_id
            expanded["category"] = sp
            expanded.pop("members", None)
            by_split[sp].append(expanded)
    return by_split


def _validate_completeness(
    by_split: dict[str, list[dict[str, Any]]],
    *,
    expected_images: int,
    expected_per_split: int,
) -> list[str]:
    """Validate that all three POPE splits are complete before splitting/fitting."""
    all_images: set[str] = set()
    for sp in POPE_SPLITS:
        recs = by_split.get(sp, [])
        if len(recs) != expected_per_split:
            raise ValueError(
                f"Incomplete split {sp!r}: expected {expected_per_split} records, "
                f"found {len(recs)}. Refusing to calibrate on partial data."
            )
        ids = [str(r["item_id"]) for r in recs]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate item_ids found in split {sp!r}")
        for r in recs:
            img = r.get("image_source")
            if not img:
                raise ValueError(f"Record {r.get('item_id')} in {sp!r} lacks image_source")
            all_images.add(normalize_image_key(str(img)))

    if len(all_images) != expected_images:
        raise ValueError(
            f"Incomplete image set: expected {expected_images} unique images, "
            f"found {len(all_images)}. Refusing to calibrate on partial data."
        )
    return sorted(all_images)


def _write_curve_csv(path: Path, curve: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "threshold",
        "mean_balanced_accuracy",
        "mean_accuracy",
        "mean_f1",
        "mean_precision",
        "mean_recall",
        "mean_fpr",
        "mean_fnr",
        "mean_yes_ratio",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in curve:
            writer.writerow({k: row[k] for k in fields})


def _export_records_jsonl(path: Path, records: list[dict[str, Any]]) -> str:
    """Write validated prediction records to a fresh JSONL file and return SHA-256."""
    if path.exists():
        path.unlink()
    store = PredictionStore(path, fsync_every=100)
    for rec in records:
        store.append(rec)
    return sha256_file(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Image-grouped A1 margin calibration.")
    parser.add_argument("--unique-pairs-file", type=Path, default=None)
    parser.add_argument("--random-file", type=Path, default=None)
    parser.add_argument("--popular-file", type=Path, default=None)
    parser.add_argument("--adversarial-file", type=Path, default=None)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--dev-count", type=int, default=100)
    parser.add_argument("--seed-prefix", type=str, default="vl4-42:")
    parser.add_argument("--max-fpr-increase", type=float, default=None)
    parser.add_argument("--grid-points", type=int, default=201)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--frozen-file", type=Path, default=None)
    parser.add_argument("--overwrite-frozen", action="store_true")
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    # Strict POPE defaults; override ONLY for unit tests on small fixtures.
    parser.add_argument("--expected-images", type=int, default=500)
    parser.add_argument("--expected-dev-images", type=int, default=100)
    parser.add_argument("--expected-per-split", type=int, default=3000)
    args = parser.parse_args(argv)

    input_hashes: dict[str, str] = {}
    if args.unique_pairs_file is not None:
        raw_unique = load_prediction_records(args.unique_pairs_file)
        input_hashes["unique_pairs"] = sha256_file(args.unique_pairs_file)
        by_split = _expand_unique_pairs(raw_unique)
    else:
        by_split = {}
        for sp, fp in (
            ("random", args.random_file),
            ("popular", args.popular_file),
            ("adversarial", args.adversarial_file),
        ):
            if fp is None:
                raise ValueError(
                    "Provide either --unique-pairs-file or all three split files."
                )
            by_split[sp] = load_prediction_records(fp)
            input_hashes[sp] = sha256_file(fp)

    all_images = _validate_completeness(
        by_split,
        expected_images=args.expected_images,
        expected_per_split=args.expected_per_split,
    )

    frozen_path = args.frozen_file or (args.out_dir / "frozen_a1_threshold.json")

    if args.evaluate_test:
        # P0-4: NEVER refit or overwrite frozen calibration in test mode.
        if not frozen_path.is_file():
            raise FileNotFoundError(
                f"Frozen calibration file not found: {frozen_path}. "
                "Run calibration on dev first without --evaluate-test."
            )
        if not args.split_manifest.is_file():
            raise FileNotFoundError(
                f"Split manifest not found: {args.split_manifest}. "
                "Test mode never builds a new split manifest."
            )
        frozen = load_manifest(frozen_path)

        actual_split_hash = sha256_file(args.split_manifest)
        if frozen.get("split_manifest_sha256") != actual_split_hash:
            raise ValueError(
                "Split manifest SHA-256 mismatch against frozen calibration file."
            )
        if frozen.get("input_hashes") != input_hashes:
            raise ValueError(
                "Input prediction file SHA-256 mismatch against frozen calibration file."
            )
        if args.max_fpr_increase is not None and (
            abs(float(args.max_fpr_increase) - float(frozen["max_fpr_increase"])) > 1e-12
        ):
            raise ValueError(
                f"--max-fpr-increase ({args.max_fpr_increase}) conflicts with "
                f"frozen value ({frozen['max_fpr_increase']}). Refusing to evaluate test."
            )

        split_manifest = load_split_manifest(args.split_manifest)
        if len(split_manifest["dev_images"]) != args.expected_dev_images:
            raise ValueError(
                f"Split manifest has {len(split_manifest['dev_images'])} dev images; "
                f"expected {args.expected_dev_images}."
            )

        t_star = float(frozen["t_star"])
        exports_dir = args.out_dir / "exports"
        export_hashes: dict[str, str] = {}
        test_report: dict[str, Any] = {
            "t_star": t_star,
            "frozen_file": str(frozen_path),
            "frozen_sha256": sha256_file(frozen_path),
            "split_manifest": str(args.split_manifest),
            "split_manifest_sha256": actual_split_hash,
            "per_split": {},
            "exports": export_hashes,
            "note": (
                "Full POPE-random A0 results were inspected before split creation; "
                "therefore test is not fully blind (review §12.4)."
            ),
        }
        for sp in POPE_SPLITS:
            _dev_test, a0_test = assign_split(by_split[sp], split_manifest)
            a1_test = apply_frozen_threshold(a0_test, threshold=t_star)

            a0_out = exports_dir / f"a0_{sp}_test.jsonl"
            a1_out = exports_dir / f"a1_{sp}_test.jsonl"
            export_hashes[f"a0_{sp}_test"] = _export_records_jsonl(a0_out, a0_test)
            export_hashes[f"a1_{sp}_test"] = _export_records_jsonl(a1_out, a1_test)

            test_report["per_split"][sp] = {
                "a0": calculate_pope_metrics(a0_test),
                "a1": calculate_pope_metrics(a1_test),
                "flips_a1_vs_a0": compute_flip_summary(a0_test, a1_test),
                "mcnemar_a1_vs_a0": exact_mcnemar_test(a0_test, a1_test),
                "bootstrap_bal_acc_a1_minus_a0": paired_image_bootstrap(
                    a0_test,
                    a1_test,
                    metric_key="balanced_accuracy",
                    n_resamples=args.bootstrap_resamples,
                    seed=42,
                ),
            }
        write_manifest(args.out_dir / "a1_vs_a0_test_report.json", test_report)
        print(f"Test evaluation written to {args.out_dir / 'a1_vs_a0_test_report.json'}")
        print(f"Per-split A0/A1 test JSONLs exported to {exports_dir}")
        return 0

    # Calibration mode (dev only).
    if frozen_path.is_file() and not args.overwrite_frozen:
        raise FileExistsError(
            f"Frozen calibration file already exists: {frozen_path}. "
            "Refusing to overwrite (pass --overwrite-frozen only intentionally)."
        )

    max_fpr_increase = 0.03 if args.max_fpr_increase is None else float(args.max_fpr_increase)

    if args.split_manifest.is_file():
        split_manifest = load_split_manifest(args.split_manifest)
    else:
        if args.dev_count != args.expected_dev_images:
            raise ValueError(
                f"--dev-count ({args.dev_count}) does not match "
                f"--expected-dev-images ({args.expected_dev_images})."
            )
        split_manifest = make_image_grouped_split(
            all_images,
            dev_count=args.dev_count,
            seed_prefix=args.seed_prefix,
        )
        save_split_manifest(args.split_manifest, split_manifest)

    if len(split_manifest["dev_images"]) != args.expected_dev_images:
        raise ValueError(
            f"Split manifest has {len(split_manifest['dev_images'])} dev images; "
            f"expected {args.expected_dev_images}."
        )
    if len(split_manifest["dev_images"]) + len(split_manifest["test_images"]) != args.expected_images:
        raise ValueError(
            "Split manifest total images does not match expected_images "
            f"({args.expected_images})."
        )

    dev_by_split: dict[str, list[dict[str, Any]]] = {}
    for sp in POPE_SPLITS:
        dev_recs, _test_recs = assign_split(by_split[sp], split_manifest)
        dev_by_split[sp] = dev_recs

    cal = calibrate_margin_threshold(
        dev_by_split,
        max_fpr_increase=max_fpr_increase,
        grid_points=args.grid_points,
    )
    t_star = cal["t_star"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_curve_csv(args.out_dir / "dev_threshold_curve.csv", cal["curve"])

    frozen = {
        "t_star": t_star,
        "max_fpr_increase": max_fpr_increase,
        "a0_dev_mean_fpr": cal["a0_dev_mean_fpr"],
        "a0_dev_mean_balanced_accuracy": cal["a0_dev_mean_balanced_accuracy"],
        "fpr_cap": cal["fpr_cap"],
        "selected_dev_metrics": cal["selected_dev_metrics"],
        "error_diagnostics_dev": cal["error_diagnostics_dev"],
        "split_manifest": str(args.split_manifest),
        "split_manifest_sha256": sha256_file(args.split_manifest),
        "input_hashes": input_hashes,
        "expected_images": args.expected_images,
        "expected_dev_images": args.expected_dev_images,
        "expected_per_split": args.expected_per_split,
        "git": get_git_commit(PROJECT_ROOT),
    }
    write_manifest(frozen_path, frozen)
    print(f"Frozen dev t* = {t_star:.6f} (FPR cap = {cal['fpr_cap']:.4f})")
    print("Test partition NOT opened (pass --evaluate-test after freezing config).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
