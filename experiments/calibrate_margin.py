"""Build image-grouped split, calibrate A1 threshold on dev only, and evaluate.

By default this script calibrates ``t*`` strictly on DEVELOPMENT images and
saves the frozen threshold artifact + full trade-off curve. Test metrics are
computed ONLY when ``--evaluate-test`` is passed explicitly.
"""

from __future__ import annotations

import argparse
import csv
import json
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
    save_split_manifest,
)
from src.evaluation.metrics import (
    calculate_pope_metrics,
    compute_flip_summary,
    exact_mcnemar_test,
    paired_image_bootstrap,
)
from src.evaluation.predictions import load_prediction_records
from src.methods.calibration import apply_frozen_threshold, calibrate_margin_threshold
from src.utils.repro import get_git_commit, sha256_file, write_manifest


def _expand_unique_pairs(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_split: dict[str, list[dict[str, Any]]] = {sp: [] for sp in POPE_SPLITS}
    for rec in records:
        members = rec.get("members")
        if not members:
            raise ValueError("unique-pairs JSONL records must contain 'members'")
        for m in members:
            sp = m["split"]
            expanded = dict(rec)
            expanded["item_id"] = m["item_id"]
            expanded["category"] = sp
            expanded.pop("members", None)
            by_split[sp].append(expanded)
    return by_split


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Image-grouped A1 margin calibration.")
    parser.add_argument("--unique-pairs-file", type=Path, default=None)
    parser.add_argument("--random-file", type=Path, default=None)
    parser.add_argument("--popular-file", type=Path, default=None)
    parser.add_argument("--adversarial-file", type=Path, default=None)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--dev-count", type=int, default=100)
    parser.add_argument("--seed-prefix", type=str, default="vl4-42:")
    parser.add_argument("--max-fpr-increase", type=float, default=0.03)
    parser.add_argument("--grid-points", type=int, default=201)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    args = parser.parse_args()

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

    if args.split_manifest.is_file():
        split_manifest = load_split_manifest(args.split_manifest)
    else:
        all_images = [
            rec["image_source"]
            for sp in POPE_SPLITS
            for rec in by_split[sp]
        ]
        split_manifest = make_image_grouped_split(
            all_images,
            dev_count=args.dev_count,
            seed_prefix=args.seed_prefix,
        )
        save_split_manifest(args.split_manifest, split_manifest)

    dev_by_split: dict[str, list[dict[str, Any]]] = {}
    test_by_split: dict[str, list[dict[str, Any]]] = {}
    for sp in POPE_SPLITS:
        dev_recs, test_recs = assign_split(by_split[sp], split_manifest)
        dev_by_split[sp] = dev_recs
        test_by_split[sp] = test_recs

    cal = calibrate_margin_threshold(
        dev_by_split,
        max_fpr_increase=args.max_fpr_increase,
        grid_points=args.grid_points,
    )
    t_star = cal["t_star"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_curve_csv(args.out_dir / "dev_threshold_curve.csv", cal["curve"])

    frozen = {
        "t_star": t_star,
        "max_fpr_increase": args.max_fpr_increase,
        "a0_dev_mean_fpr": cal["a0_dev_mean_fpr"],
        "a0_dev_mean_balanced_accuracy": cal["a0_dev_mean_balanced_accuracy"],
        "fpr_cap": cal["fpr_cap"],
        "selected_dev_metrics": cal["selected_dev_metrics"],
        "error_diagnostics_dev": cal["error_diagnostics_dev"],
        "split_manifest": str(args.split_manifest),
        "split_manifest_sha256": sha256_file(args.split_manifest),
        "input_hashes": input_hashes,
        "git": get_git_commit(PROJECT_ROOT),
    }
    write_manifest(args.out_dir / "frozen_a1_threshold.json", frozen)
    print(f"Frozen dev t* = {t_star:.6f} (FPR cap = {cal['fpr_cap']:.4f})")

    if args.evaluate_test:
        test_report: dict[str, Any] = {
            "t_star": t_star,
            "per_split": {},
            "note": (
                "Full POPE-random A0 results were inspected before split creation; "
                "therefore test is not fully blind (review §12.4)."
            ),
        }
        for sp in POPE_SPLITS:
            a0_test = test_by_split[sp]
            a1_test = apply_frozen_threshold(a0_test, threshold=t_star)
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
    else:
        print("Test partition NOT opened (pass --evaluate-test after freezing config).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
