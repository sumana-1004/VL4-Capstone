"""Side-by-side CLI demo comparing A0, A1, A5, and A6 outputs from JSONL files.

Works entirely on CPU from saved prediction files (never fabricates missing
arms — explicitly prints 'NOT RUN' for any arm whose JSONL is not provided).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.predictions import load_prediction_records


def main() -> int:
    parser = argparse.ArgumentParser(description="Side-by-side VL4 output viewer.")
    parser.add_argument("--a0", type=Path, required=True, help="A0 baseline JSONL")
    parser.add_argument("--a1", type=Path, default=None, help="A1 margin JSONL")
    parser.add_argument("--a5", type=Path, default=None, help="A5 local-crop JSONL")
    parser.add_argument("--a6", type=Path, default=None, help="A6 random-crop JSONL")
    parser.add_argument("--only-disagreements", action="store_true")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()

    arms = {"A0": {r["item_id"]: r for r in load_prediction_records(args.a0)}}
    for label, path in (("A1", args.a1), ("A5", args.a5), ("A6", args.a6)):
        arms[label] = (
            {r["item_id"]: r for r in load_prediction_records(path)}
            if path is not None
            else None
        )

    shown = 0
    for item_id, base_r in arms["A0"].items():
        preds = {
            name: (data[item_id]["predicted_label"] if data and item_id in data else "NOT RUN")
            for name, data in arms.items()
        }
        active_preds = {v for v in preds.values() if v != "NOT RUN"}
        if args.only_disagreements and len(active_preds) <= 1:
            continue

        print("=" * 72)
        print(f"Item: {item_id} | Image: {base_r.get('image_source', 'unknown')}")
        print(f"Question: {base_r.get('question', '(not stored in legacy record)')}")
        print(f"Ground truth: {base_r['ground_truth']}")
        for name in ("A0", "A1", "A5", "A6"):
            data = arms[name]
            if data is None:
                print(f"  {name}: NOT RUN")
                continue
            r = data.get(item_id)
            if r is None:
                print(f"  {name}: MISSING")
                continue
            margin = r.get("logit_margin")
            m_str = f" | margin={margin:.3f}" if isinstance(margin, (int, float)) else ""
            gate = r.get("crop_triggered")
            g_str = f" | gated={gate}" if gate is not None else ""
            score = r.get("combined_score")
            s_str = f" | s={score:.3f}" if isinstance(score, (int, float)) else ""
            print(
                f"  {name}: {r['predicted_label']:8s} | raw={r['answer']!r} "
                f"| lat={r['latency_s']:.3f}s{m_str}{g_str}{s_str}"
            )

        shown += 1
        if shown >= args.limit:
            break

    print("=" * 72)
    print(f"Displayed {shown} example(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
