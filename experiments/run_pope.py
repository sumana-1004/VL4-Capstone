"""Reproducible, resumable POPE runner for A0 (greedy baseline) and A1 (margins).

Usage examples:
    # Dry-run check on CPU (validates config, dataset, and split mapping):
    python experiments/run_pope.py --config configs/pope_llava_a1.json --unique-pairs --dry-run

    # Run all 5,127 unique POPE pairs once on a CUDA GPU and save manifest:
    python experiments/run_pope.py --config configs/pope_llava_a1.json --unique-pairs --resume

    # Run one split directly:
    python experiments/run_pope.py --config configs/pope_llava_a0.json --split random --resume

Never writes into legacy baseline JSONLs. Output paths are explicitly configured.
Only methods in ``SUPPORTED_METHODS`` (``baseline``, ``a1_margin``) are accepted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.pope_data import POPE_SPLITS, POPEDataset
from src.data.splits import build_unique_pope_pairs
from src.evaluation.metrics import calculate_pope_metrics, parse_binary_answer
from src.evaluation.predictions import PredictionStore
from src.models.llava import Llava15
from src.utils.repro import (
    collect_environment_info,
    get_git_commit,
    load_manifest,
    set_seed,
    sha256_file,
    write_manifest,
)


SUPPORTED_METHODS = ("baseline", "a1_margin")


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        cfg = json.load(handle)
    return cfg


def _validate_resume_provenance(
    existing_manifest: dict[str, Any],
    *,
    method: str,
    model_id: str,
    model_revision: str | None,
    load_in_4bit: bool,
    max_new_tokens: int,
    seed: int,
    extract_margin: bool,
    use_generate: bool,
    attn_implementation: str | None,
    data_meta: dict[str, Any],
    current_env: dict[str, Any],
) -> None:
    """Refuse to resume if experiment provenance or critical env differs."""
    checks = [
        ("method", existing_manifest.get("method"), method),
        ("model_id", existing_manifest.get("model_id"), model_id),
        ("model_revision", existing_manifest.get("model_revision"), model_revision),
        ("load_in_4bit", existing_manifest.get("load_in_4bit"), load_in_4bit),
        ("max_new_tokens", existing_manifest.get("max_new_tokens"), max_new_tokens),
        ("seed", existing_manifest.get("seed"), seed),
        ("extract_margin", existing_manifest.get("extract_margin"), extract_margin),
        ("use_generate", existing_manifest.get("use_generate"), use_generate),
        (
            "attn_implementation",
            (existing_manifest.get("config") or {}).get("attn_implementation"),
            attn_implementation,
        ),
        (
            "data.mode",
            (existing_manifest.get("data") or {}).get("mode"),
            data_meta.get("mode"),
        ),
        (
            "data.dataset_sha256",
            (existing_manifest.get("data") or {}).get("dataset_sha256"),
            data_meta.get("dataset_sha256"),
        ),
    ]
    mismatches = [
        f"{name}: existing={old!r} != current={new!r}"
        for name, old, new in checks
        if old != new
    ]

    old_pkgs = (existing_manifest.get("environment") or {}).get("packages") or {}
    new_pkgs = current_env.get("packages") or {}
    for pkg in ("torch", "transformers", "bitsandbytes"):
        if pkg in old_pkgs and pkg in new_pkgs and old_pkgs[pkg] != new_pkgs[pkg]:
            mismatches.append(
                f"environment.packages.{pkg}: existing={old_pkgs[pkg]!r} != current={new_pkgs[pkg]!r}"
            )

    if mismatches:
        raise ValueError(
            "Refusing to resume: provenance mismatch detected:\n  - "
            + "\n  - ".join(mismatches)
        )


def _load_items(
    project_dir: Path,
    split: str,
    unique_pairs: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if unique_pairs:
        records_by_split = {}
        dataset_hashes = {}
        for sp in POPE_SPLITS:
            ds = POPEDataset(sp, project_dir=project_dir)
            records_by_split[sp] = [
                {
                    **rec,
                    "image_path": str(
                        Path(rec["image_path"])
                        if Path(rec["image_path"]).is_absolute()
                        else project_dir / rec["image_path"]
                    ),
                }
                for rec in ds.records
            ]
            dataset_hashes[sp] = sha256_file(ds.data_file)
        dedup = build_unique_pope_pairs(records_by_split)
        items = [
            {
                "item_id": p["pair_id"],
                "image_source": p["image_source"],
                "image_path": p["image_path"],
                "question": p["question"],
                "answer": p["answer"],
                "category": "unique_all_splits",
                "members": p["members"],
            }
            for p in dedup["unique_pairs"]
        ]
        meta = {
            "mode": "unique_pairs",
            "total_images": dedup["total_images"],
            "total_items": dedup["total_unique_pairs"],
            "split_counts": dedup["split_counts"],
            "dataset_sha256": dataset_hashes,
        }
        return items, meta

    ds = POPEDataset(split, project_dir=project_dir)
    items = []
    for rec in ds.records:
        img_path = Path(rec["image_path"])
        if not img_path.is_absolute():
            img_path = project_dir / img_path
        items.append(
            {
                "item_id": rec["item_id"],
                "image_source": rec.get("image_source"),
                "question_id": rec.get("question_id"),
                "image_path": str(img_path),
                "question": rec["question"],
                "answer": rec["answer"],
                "category": split,
            }
        )
    meta = {
        "mode": "single_split",
        "split": split,
        "total_items": len(items),
        "dataset_sha256": {split: sha256_file(ds.data_file)},
    }
    return items, meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resumable POPE runner (A0 / A1).")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--split", choices=POPE_SPLITS, default=None)
    parser.add_argument("--unique-pairs", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fsync-every", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    cfg = _load_config(args.config)
    method = cfg.get("method")
    if method not in SUPPORTED_METHODS:
        raise ValueError(
            f"Unsupported method {method!r} in {args.config}. "
            f"run_pope.py supports only {SUPPORTED_METHODS}. "
            "A5/A6, VCD, and OPERA inference pipelines are not implemented."
        )

    extract_margin = bool(cfg.get("extract_margin", method != "baseline"))
    use_generate = bool(cfg.get("use_generate", True))
    model_id = cfg.get("model_id", Llava15.MODEL_ID)
    model_revision = cfg.get("model_revision")
    load_in_4bit = bool(cfg.get("load_in_4bit", True))
    max_new_tokens = int(cfg.get("max_new_tokens", 32))
    seed = int(cfg.get("seed", 42))
    attn_implementation = cfg.get("attn_implementation")
    split = args.split or cfg.get("split", "random")
    unique_pairs = args.unique_pairs or bool(cfg.get("unique_pairs", False))

    default_out = (
        args.project_dir
        / "predictions"
        / "runs"
        / method
        / (
            f"llava_unique_pairs_seed{seed}.jsonl"
            if unique_pairs
            else f"llava_{split}_seed{seed}.jsonl"
        )
    )
    output_path = Path(args.output or cfg.get("output") or default_out)
    manifest_path = output_path.with_suffix(".manifest.json")

    set_seed(seed)
    items, data_meta = _load_items(args.project_dir, split=split, unique_pairs=unique_pairs)
    if args.limit is not None:
        items = items[: args.limit]

    store = PredictionStore(output_path, fsync_every=args.fsync_every)
    if store.completed_count > 0 and not args.resume:
        raise RuntimeError(
            f"Output {output_path} already has {store.completed_count} records. "
            "Pass --resume to continue or choose a new --output path."
        )

    current_env = collect_environment_info()
    existing_manifest: dict[str, Any] | None = None
    if store.completed_count > 0 and args.resume:
        if not manifest_path.is_file():
            raise RuntimeError(
                f"Cannot safely resume {output_path}: missing manifest {manifest_path}."
            )
        existing_manifest = load_manifest(manifest_path)
        _validate_resume_provenance(
            existing_manifest,
            method=method,
            model_id=model_id,
            model_revision=model_revision,
            load_in_4bit=load_in_4bit,
            max_new_tokens=max_new_tokens,
            seed=seed,
            extract_margin=extract_margin,
            use_generate=use_generate,
            attn_implementation=attn_implementation,
            data_meta=data_meta,
            current_env=current_env,
        )

    pending = [item for item in items if not store.contains(item["item_id"])]
    print(
        f"Config: {args.config} | Method: {method} | Items: {len(items)} | "
        f"Completed: {store.completed_count} | Pending: {len(pending)}"
    )

    if args.dry_run:
        dry_manifest = {
            "status": "dry_run",
            "command": " ".join(sys.argv if argv is None else ["run_pope.py", *argv]),
            "config": cfg,
            "git": get_git_commit(args.project_dir),
            "data": data_meta,
            "output_path": str(output_path),
            "completed": store.completed_count,
            "pending": len(pending),
        }
        print(json.dumps(dry_manifest, indent=2))
        return 0

    if not pending:
        print("All requested items already completed.")
        return 0

    from PIL import Image

    model = Llava15.from_pretrained(
        model_id=model_id,
        load_in_4bit=load_in_4bit,
        max_new_tokens=max_new_tokens,
        revision=model_revision,
        attn_implementation=attn_implementation,
    )

    token_info = model.resolve_yes_no_tokens(run_vocab_audit=True) if extract_margin else None
    img_proc_info = model.get_image_processor_info()

    if existing_manifest is not None:
        manifest = dict(existing_manifest)
        manifest["status"] = "running"
        resume_events = list(manifest.get("resume_events", []))
        resume_events.append(
            {
                "timestamp_utc": current_env["timestamp_utc"],
                "completed_before_resume": store.completed_count,
                "pending_on_resume": len(pending),
                "git": get_git_commit(args.project_dir),
            }
        )
        manifest["resume_events"] = resume_events
    else:
        manifest = {
            "status": "running",
            "command": " ".join(sys.argv if argv is None else ["run_pope.py", *argv]),
            "config": cfg,
            "model_id": model_id,
            "model_revision": model_revision,
            "processor_revision": model_revision,
            "load_in_4bit": load_in_4bit,
            "prompt_template": Llava15.build_prompt("{question}"),
            "max_new_tokens": max_new_tokens,
            "seed": seed,
            "extract_margin": extract_margin,
            "use_generate": use_generate,
            "git": get_git_commit(args.project_dir),
            "environment": current_env,
            "data": data_meta,
            "image_processor": img_proc_info,
            "resolved_yes_no_tokens": token_info,
            "output_path": str(output_path),
        }
    write_manifest(manifest_path, manifest)

    start_wall = time.perf_counter()
    for idx, item in enumerate(pending, start=1):
        with Image.open(item["image_path"]) as src_img:
            image = src_img.convert("RGB")

        if extract_margin:
            res = model.generate_with_margin(
                image=image,
                question=item["question"],
                yes_ids=token_info["yes_ids"],
                no_ids=token_info["no_ids"],
                use_generate=use_generate,
            )
        else:
            res = model.generate(image=image, question=item["question"])

        record: dict[str, Any] = {
            "item_id": item["item_id"],
            "model": model.model_name,
            "model_revision": model_revision,
            "method": method,
            "dataset": "POPE",
            "category": item["category"],
            "seed": seed,
            "image_source": item.get("image_source"),
            "question": item["question"],
            "answer": res.answer,
            "predicted_label": parse_binary_answer(res.answer),
            "ground_truth": item["answer"],
            "latency_s": float(res.latency_s),
        }
        if "members" in item:
            record["members"] = item["members"]

        if extract_margin:
            record.update(
                {
                    "first_token_id": res.first_token_id,
                    "first_token_text": res.first_token_text,
                    "yes_logit": res.yes_logit,
                    "no_logit": res.no_logit,
                    "logit_margin": res.logit_margin,
                    "margin_max_diff": res.margin_max_diff,
                    "yes_no_mass": res.yes_no_mass,
                    "restricted_p_yes": res.restricted_p_yes,
                    "restricted_entropy": res.restricted_entropy,
                    "scores_vs_logits_max_diff": res.scores_vs_logits_max_diff,
                    "used_raw_logits": res.used_raw_logits,
                    "raw_yes_logits": res.raw_yes_logits,
                    "raw_no_logits": res.raw_no_logits,
                }
            )

        store.append(record)
        if idx % 25 == 0 or idx == len(pending):
            elapsed_min = (time.perf_counter() - start_wall) / 60.0
            print(
                f"Progress: {idx}/{len(pending)} | Total: {store.completed_count}/{len(items)} "
                f"| Elapsed: {elapsed_min:.1f} min",
                flush=True,
            )

    manifest["status"] = "completed"
    manifest["completed_count"] = store.completed_count
    manifest["output_sha256"] = sha256_file(output_path)
    manifest["wall_time_s"] = time.perf_counter() - start_wall
    if not unique_pairs and store.records:
        manifest["metrics"] = calculate_pope_metrics(store.records)
    write_manifest(manifest_path, manifest)

    print(f"Finished. Output: {output_path} | Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
