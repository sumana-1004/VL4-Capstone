"""Generate metric tables and paired comparisons directly from prediction JSONLs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.splits import assign_split, load_split_manifest
from src.evaluation.metrics import (
    calculate_pope_metrics,
    compute_flip_summary,
    compute_latency_overhead,
    exact_mcnemar_test,
    paired_image_bootstrap,
)
from src.evaluation.predictions import load_prediction_records
from src.utils.repro import sha256_file, write_manifest


def _fmt_pct(val: float | None) -> str:
    return "N/A" if val is None else f"{val * 100:.2f}%"


def _fmt_s(val: float | None) -> str:
    return "N/A" if val is None else f"{val:.4f}s"


def _filter_by_partition(
    records: list[dict],
    split_manifest: dict | None,
    partition: str,
) -> list[dict]:
    if split_manifest is None or partition == "all":
        return records
    dev_recs, test_recs = assign_split(records, split_manifest)
    return test_recs if partition == "test" else dev_recs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate saved JSONL prediction files.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, action="append", default=[])
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--partition", choices=("test", "dev", "all"), default="test")
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    split_manifest = None
    split_manifest_sha256 = None
    if args.split_manifest is not None:
        split_manifest = load_split_manifest(args.split_manifest)
        split_manifest_sha256 = sha256_file(args.split_manifest)
    else:
        print(
            "WARNING: --split-manifest not provided; records are NOT filtered by "
            "dev/test partition and may mix development and test images.",
            file=sys.stderr,
        )

    base_records = _filter_by_partition(
        load_prediction_records(args.baseline),
        split_manifest,
        args.partition,
    )
    base_metrics = calculate_pope_metrics(base_records)

    report = {
        "split_filtered": split_manifest is not None and args.partition != "all",
        "partition": args.partition if split_manifest is not None else "unfiltered",
        "split_manifest": str(args.split_manifest) if args.split_manifest else None,
        "split_manifest_sha256": split_manifest_sha256,
        "baseline": {
            "path": str(args.baseline),
            "sha256": sha256_file(args.baseline),
            "metrics": base_metrics,
        },
        "candidates": [],
    }

    md_lines = [
        "# VL4 Evaluation Summary",
        "",
        f"**Partition:** `{report['partition']}` | **Split filtered:** `{report['split_filtered']}`",
        "",
        "| Run | N | Parse | Acc (strict) | Bal Acc | Prec | Recall | F1 | FPR | FNR | Yes-Ratio | Mean Lat | p95 Lat |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| `{args.baseline.name}` | {base_metrics['total']} | {_fmt_pct(base_metrics['parse_rate'])} "
        f"| {_fmt_pct(base_metrics['strict_accuracy'])} | {_fmt_pct(base_metrics['balanced_accuracy'])} "
        f"| {_fmt_pct(base_metrics['precision'])} | {_fmt_pct(base_metrics['recall'])} "
        f"| {_fmt_pct(base_metrics['f1'])} | {_fmt_pct(base_metrics['fpr'])} "
        f"| {_fmt_pct(base_metrics['fnr'])} | {_fmt_pct(base_metrics['yes_ratio_parsed'])} "
        f"| {_fmt_s(base_metrics['mean_latency_s'])} | {_fmt_s(base_metrics['p95_latency_s'])} |",
    ]

    for cand_path in args.candidate:
        cand_records = _filter_by_partition(
            load_prediction_records(cand_path),
            split_manifest,
            args.partition,
        )
        cand_metrics = calculate_pope_metrics(cand_records)
        flips = compute_flip_summary(base_records, cand_records)
        mcnemar = exact_mcnemar_test(base_records, cand_records)
        latency = compute_latency_overhead(base_records, cand_records)
        boot = (
            paired_image_bootstrap(
                base_records,
                cand_records,
                metric_key="balanced_accuracy",
                n_resamples=args.bootstrap_resamples,
                seed=args.seed,
            )
            if all(r.get("image_source") for r in base_records)
            else None
        )
        report["candidates"].append(
            {
                "path": str(cand_path),
                "sha256": sha256_file(cand_path),
                "metrics": cand_metrics,
                "flips_vs_baseline": flips,
                "mcnemar_vs_baseline": mcnemar,
                "bootstrap_bal_acc_vs_baseline": boot,
                "latency_overhead_vs_baseline": latency,
            }
        )
        md_lines.append(
            f"| `{cand_path.name}` | {cand_metrics['total']} | {_fmt_pct(cand_metrics['parse_rate'])} "
            f"| {_fmt_pct(cand_metrics['strict_accuracy'])} | {_fmt_pct(cand_metrics['balanced_accuracy'])} "
            f"| {_fmt_pct(cand_metrics['precision'])} | {_fmt_pct(cand_metrics['recall'])} "
            f"| {_fmt_pct(cand_metrics['f1'])} | {_fmt_pct(cand_metrics['fpr'])} "
            f"| {_fmt_pct(cand_metrics['fnr'])} | {_fmt_pct(cand_metrics['yes_ratio_parsed'])} "
            f"| {_fmt_s(cand_metrics['mean_latency_s'])} | {_fmt_s(cand_metrics['p95_latency_s'])} |"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(args.output_dir / "evaluation_report.json", report)
    (args.output_dir / "evaluation_summary.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )
    print("\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
