"""Generate metric tables and paired comparisons directly from prediction JSONLs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate saved JSONL prediction files.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, action="append", default=[])
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    base_records = load_prediction_records(args.baseline)
    base_metrics = calculate_pope_metrics(base_records)

    report = {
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
        cand_records = load_prediction_records(cand_path)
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
