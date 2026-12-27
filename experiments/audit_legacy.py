"""Read-only audit script for legacy POPE baseline JSONL files.

Never modifies, overwrites, or appends to input prediction files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import calculate_pope_metrics, parse_binary_answer
from src.evaluation.predictions import read_legacy_predictions
from src.utils.repro import sha256_file


def _parse_startswith(raw: str) -> str:
    norm = raw.strip().lower().strip(" \t\n.,!?")
    if norm.startswith("yes"):
        return "yes"
    if norm.startswith("no"):
        return "no"
    return "unparsed"


def _parse_cell64(raw: str) -> str:
    text = raw.strip().lower()
    first = text.split()[0].strip(".,!?;:") if text else ""
    if first == "yes":
        return "yes"
    if first == "no":
        return "no"
    return "unparsed"


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only audit of legacy JSONL predictions.")
    parser.add_argument("prediction_file", type=Path, help="Path to legacy JSONL file")
    parser.add_argument("--expected-count", type=int, default=3000)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    audit = read_legacy_predictions(args.prediction_file)
    records = audit.pop("records")
    digest = sha256_file(args.prediction_file)

    parser_diffs = {
        "stored_vs_canonical": 0,
        "stored_vs_startswith": 0,
        "stored_vs_cell64": 0,
    }
    canonical_records = []
    for rec in records:
        raw = rec["answer"]
        stored = rec["predicted_label"]
        p_canon = parse_binary_answer(raw)
        p_sw = _parse_startswith(raw)
        p_c64 = _parse_cell64(raw)
        if stored != p_canon:
            parser_diffs["stored_vs_canonical"] += 1
        if stored != p_sw:
            parser_diffs["stored_vs_startswith"] += 1
        if stored != p_c64:
            parser_diffs["stored_vs_cell64"] += 1
        c_rec = dict(rec)
        c_rec["predicted_label"] = p_canon
        canonical_records.append(c_rec)

    metrics = calculate_pope_metrics(canonical_records) if canonical_records else None
    report = {
        **audit,
        "sha256": digest,
        "expected_count": args.expected_count,
        "missing_count": args.expected_count - audit["unique_item_ids"],
        "parser_diffs": parser_diffs,
        "metrics_canonical_parser": metrics,
    }

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
