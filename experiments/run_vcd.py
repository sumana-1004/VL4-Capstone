"""Resumable dual-branch first-token VCD adaptation runner for POPE.

Note:
    Implements the VCD contrastive logit rule at the first answer position
    using standard ``model(**inputs)`` forward passes without monkey-patching
    ``transformers`` internals. Labelled as ``vcd_sampled`` / ``vcd_greedy``
    adaptation (NOT an exact run of the official DAMO-NLP-SG/VCD codebase).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.pope_data import POPE_SPLITS, POPEDataset
from src.evaluation.metrics import calculate_pope_metrics, parse_binary_answer
from src.evaluation.predictions import PredictionStore
from src.methods.vcd import generate_vcd_binary
from src.models.llava import Llava15
from src.utils.repro import (
    collect_environment_info,
    get_git_commit,
    set_seed,
    sha256_file,
    write_manifest,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resumable first-token VCD POPE runner.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--split", choices=POPE_SPLITS, default="random")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    with args.config.open("r", encoding="utf-8") as handle:
        cfg = json.load(handle)

    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    alpha = float(cfg.get("alpha", 1.0))
    beta = float(cfg.get("beta", 0.1))
    noise_step = int(cfg.get("noise_step", 500))
    do_sample = bool(cfg.get("do_sample", True))
    temperature = float(cfg.get("temperature", 1.0))
    method = "vcd_sampled" if do_sample else "vcd_greedy"
    model_id = cfg.get("model_id", Llava15.MODEL_ID)
    model_revision = cfg.get("model_revision")

    set_seed(seed)
    ds = POPEDataset(args.split, project_dir=args.project_dir)
    records = ds.records[: args.limit] if args.limit is not None else ds.records

    store = PredictionStore(args.output, fsync_every=10)
    if store.completed_count > 0 and not args.resume:
        raise RuntimeError(f"Output {args.output} already has records; pass --resume.")

    pending = [r for r in records if not store.contains(r["item_id"])]
    print(f"VCD ({method}) | split={args.split} | seed={seed} | pending={len(pending)}/{len(records)}")
    if args.dry_run or not pending:
        return 0

    model = Llava15.from_pretrained(
        model_id=model_id,
        load_in_4bit=bool(cfg.get("load_in_4bit", True)),
        revision=model_revision,
    )
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest: dict[str, Any] = {
        "status": "running",
        "method": method,
        "fidelity_note": "First-token dual-branch VCD adaptation (not exact official script).",
        "config": cfg,
        "model_id": model_id,
        "model_revision": model_revision,
        "processor_revision": model_revision,
        "split": args.split,
        "seed": seed,
        "dataset_sha256": sha256_file(ds.data_file),
        "environment": collect_environment_info(),
        "git": get_git_commit(args.project_dir),
    }
    write_manifest(manifest_path, manifest)

    start_wall = time.perf_counter()
    for idx, rec in enumerate(pending, start=1):
        img_path = Path(rec["image_path"])
        if not img_path.is_absolute():
            img_path = args.project_dir / img_path
        with Image.open(img_path) as src_img:
            image = src_img.convert("RGB")
        out = generate_vcd_binary(
            model,
            image=image,
            question=rec["question"],
            alpha=alpha,
            beta=beta,
            noise_step=noise_step,
            do_sample=do_sample,
            temperature=temperature,
            seed=seed + idx,
        )
        store.append(
            {
                "item_id": rec["item_id"],
                "model": model.model_name,
                "model_revision": model_revision,
                "method": method,
                "dataset": "POPE",
                "category": args.split,
                "seed": seed,
                "image_source": rec.get("image_source"),
                "question": rec["question"],
                "answer": out["answer"],
                "predicted_label": parse_binary_answer(out["answer"]),
                "ground_truth": rec["answer"],
                "latency_s": float(out["latency_s"]),
                "orig_top_token_id": out["orig_top_token_id"],
                "vcd_token_id": out["token_id"],
            }
        )
        if idx % 25 == 0 or idx == len(pending):
            print(
                f"Progress: {idx}/{len(pending)} | Elapsed: {(time.perf_counter() - start_wall)/60:.1f} min",
                flush=True,
            )

    manifest["status"] = "completed"
    manifest["completed_count"] = store.completed_count
    manifest["output_sha256"] = sha256_file(args.output)
    manifest["metrics"] = calculate_pope_metrics(store.records)
    write_manifest(manifest_path, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
