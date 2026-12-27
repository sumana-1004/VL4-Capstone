"""End-to-end detector-assisted uncertainty-gated grounding runner & ablations.

Runs the proposed lightweight COCO-80 object-detector verification method on top
of a completed A1 unique-pairs JSONL (so LLaVA does not have to be rerun),
caches detections per ``image_source``, fits ``(lambda_det, c_det, tau)``
strictly on the 100 dev images, and evaluates on the 400 test images ONLY when
``--evaluate-test`` is passed explicitly.

Exports:
    - ``frozen_detector_params.json`` (immutable in ``--evaluate-test`` mode)
    - ``detector_error_analysis.json`` (detector recall, FNR, unmapped phrases)
    - ``exports/{a0,a1,det_gated,det_no_gate}_{split}_test.jsonl``
    - ``ablation_table.csv`` and ``ablation_table.md``
    - ``detector_gated_test_report.json`` (metrics, flips, McNemar, bootstrap CIs,
      latency overhead, gate rate, intervention count)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.pope_data import POPE_SPLITS
from src.data.splits import assign_split, load_split_manifest, normalize_image_key
from src.evaluation.metrics import (
    calculate_pope_metrics,
    compute_flip_summary,
    compute_latency_overhead,
    exact_mcnemar_test,
    paired_image_bootstrap,
)
from src.evaluation.predictions import PredictionStore, load_prediction_records
from src.methods.calibration import apply_frozen_threshold
from src.methods.detector_grounding import (
    ObjectDetector,
    TorchvisionCOCODetector,
    apply_detector_gated_rule,
    compute_detector_diagnostics,
    extract_object_phrase,
    map_phrase_to_coco_label,
    tune_detector_gated_on_dev,
)
from src.utils.repro import (
    collect_environment_info,
    get_git_commit,
    load_manifest,
    sha256_file,
    write_manifest,
)


def _expand_unique_pairs(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_split: dict[str, list[dict[str, Any]]] = {sp: [] for sp in POPE_SPLITS}
    seen: dict[str, set[str]] = {sp: set() for sp in POPE_SPLITS}
    for rec in records:
        members = rec.get("members")
        if not members:
            raise ValueError("unique-pairs JSONL records must contain 'members'")
        for m in members:
            sp = m["split"]
            item_id = str(m["item_id"])
            if item_id in seen[sp]:
                raise ValueError(f"Duplicate item_id {item_id!r} in split {sp!r}")
            seen[sp].add(item_id)
            expanded = dict(rec)
            expanded["item_id"] = item_id
            expanded["category"] = sp
            expanded.pop("members", None)
            by_split[sp].append(expanded)
    return by_split


def _resolve_image_path(project_dir: Path, image_source: str, explicit_path: str | None) -> Path:
    if explicit_path:
        p = Path(explicit_path)
        if not p.is_absolute():
            p = project_dir / p
        if p.is_file():
            return p
    stem = normalize_image_key(image_source)
    fallback = project_dir / "data" / "raw" / "POPE" / "images" / f"{stem}.jpg"
    return fallback


def _annotate_with_detector(
    records: list[dict[str, Any]],
    detector: ObjectDetector,
    project_dir: Path,
) -> list[dict[str, Any]]:
    """Run cached detector once per unique image and attach object-level scores."""
    annotated: list[dict[str, Any]] = []
    for rec in records:
        img_source = normalize_image_key(str(rec["image_source"]))
        img_path = _resolve_image_path(project_dir, img_source, rec.get("image_path"))
        if not img_path.is_file():
            raise FileNotFoundError(
                f"Image not found for {rec.get('item_id')} ({img_source}): {img_path}"
            )
        phrase = extract_object_phrase(rec["question"])
        coco_label = map_phrase_to_coco_label(phrase)
        obj_mapped = coco_label is not None

        with Image.open(img_path) as src_img:
            det = detector.detect(src_img.convert("RGB"), cache_key=img_source)

        score = det.max_score_for(coco_label) if obj_mapped else None
        best_box = det.best_box_for(coco_label) if obj_mapped else None

        enriched = dict(rec)
        enriched.update(
            {
                "object_phrase": phrase,
                "coco_label": coco_label,
                "object_mapped": obj_mapped,
                "detector_score": score,
                "detector_best_box": list(best_box) if best_box is not None else None,
                "detector_cache_hit": det.cache_hit,
                "detector_raw_latency_s": float(det.latency_s),
                "detector_latency_s": float(det.latency_s),
                "base_latency_s": float(rec["latency_s"]),
            }
        )
        annotated.append(enriched)
    return annotated


def _export_jsonl(path: Path, records: list[dict[str, Any]]) -> str:
    if path.exists():
        path.unlink()
    store = PredictionStore(path, fsync_every=100)
    for rec in records:
        store.append(rec)
    return sha256_file(path)


def _write_ablation_tables(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = [
        "split", "arm", "n", "accuracy_strict", "balanced_accuracy",
        "precision", "recall", "f1", "fpr", "fnr", "yes_ratio",
        "gate_rate", "intervention_count", "mean_latency_s",
        "overhead_pct_vs_a0", "wrong_to_right_vs_a1", "right_to_wrong_vs_a1",
    ]
    csv_path = out_dir / "ablation_table.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fields})

    md_lines = [
        "# VL4 Detector-Gated Ablation Table (Test Partition)",
        "",
        "| Split | Arm | N | Acc (strict) | Bal Acc | Prec | Rec | F1 | FPR | FNR | Yes-Ratio | Gate | Interv | Mean Lat | Overhead% | W->R vs A1 | R->W vs A1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        ov = "N/A" if r["overhead_pct_vs_a0"] is None else f"{r['overhead_pct_vs_a0']:+.2f}%"
        md_lines.append(
            f"| {r['split']} | `{r['arm']}` | {r['n']} "
            f"| {r['accuracy_strict']*100:.2f}% | {r['balanced_accuracy']*100:.2f}% "
            f"| {r['precision']*100:.2f}% | {r['recall']*100:.2f}% "
            f"| {r['f1']*100:.2f}% | {r['fpr']*100:.2f}% | {r['fnr']*100:.2f}% "
            f"| {r['yes_ratio']*100:.2f}% | {r['gate_rate']*100:.1f}% "
            f"| {r['intervention_count']} | {r['mean_latency_s']:.4f}s "
            f"| {ov} | {r['wrong_to_right_vs_a1']} | {r['right_to_wrong_vs_a1']} |"
        )
    (out_dir / "ablation_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def main(
    argv: list[str] | None = None,
    detector_override: ObjectDetector | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        description="Proposed detector-assisted uncertainty-gated POPE runner."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--project-dir", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--unique-pairs-file", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--frozen-a1-file", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--overwrite-frozen", action="store_true")
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args(argv)

    with args.config.open("r", encoding="utf-8") as handle:
        cfg = json.load(handle)

    frozen_a1 = load_manifest(args.frozen_a1_file)
    t_star = float(frozen_a1["t_star"])
    a0_dev_mean_fpr = float(frozen_a1["a0_dev_mean_fpr"])
    max_fpr_increase = float(cfg.get("max_fpr_increase", frozen_a1["max_fpr_increase"]))

    split_manifest = load_split_manifest(args.split_manifest)
    split_hash = sha256_file(args.split_manifest)
    if frozen_a1.get("split_manifest_sha256") != split_hash:
        raise ValueError("split_manifest SHA-256 mismatch vs frozen_a1_file")

    input_hash = sha256_file(args.unique_pairs_file)
    if (frozen_a1.get("input_hashes") or {}).get("unique_pairs") != input_hash:
        raise ValueError("unique_pairs_file SHA-256 mismatch vs frozen_a1_file")

    raw_unique = load_prediction_records(args.unique_pairs_file)

    detector: ObjectDetector
    if detector_override is not None:
        detector = detector_override
    else:
        detector = TorchvisionCOCODetector(
            model_name=cfg.get("detector_model", "fasterrcnn_mobilenet_v3_large_fpn"),
            device="auto",
            min_score=float(cfg.get("detector_min_score", 0.05)),
            enable_cache=True,
        )

    # Run cached detector once per unique image (never reads test labels for tuning).
    annotated_unique = _annotate_with_detector(raw_unique, detector, args.project_dir)
    by_split = _expand_unique_pairs(annotated_unique)

    dev_by_split: dict[str, list[dict[str, Any]]] = {}
    test_by_split: dict[str, list[dict[str, Any]]] = {}
    for sp in POPE_SPLITS:
        dev_r, test_r = assign_split(by_split[sp], split_manifest)
        dev_by_split[sp] = dev_r
        test_by_split[sp] = test_r

    frozen_det_path = args.out_dir / "frozen_detector_params.json"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Save detector error analysis (recall/FNR/unmapped phrases) on dev always.
    dev_diag = {
        sp: compute_detector_diagnostics(dev_by_split[sp], score_threshold=0.3)
        for sp in POPE_SPLITS
    }

    if not args.evaluate_test:
        if frozen_det_path.is_file() and not args.overwrite_frozen:
            raise FileExistsError(
                f"Frozen detector params already exist: {frozen_det_path}. "
                "Refusing to overwrite."
            )
        tuned = tune_detector_gated_on_dev(
            dev_by_split,
            t_star=t_star,
            a0_dev_mean_fpr=a0_dev_mean_fpr,
            max_fpr_increase=max_fpr_increase,
            lambda_grid=cfg.get("lambda_grid", [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]),
            c_det_grid=cfg.get("c_det_grid", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
            target_gate_rates=cfg.get("target_gate_rates", [0.05, 0.10, 0.20, 0.30, 0.50, 1.0]),
        )
        frozen_det = {
            "method": "detector_gated",
            "t_star": t_star,
            "a0_dev_mean_fpr": a0_dev_mean_fpr,
            "max_fpr_increase": max_fpr_increase,
            "selected": tuned["selected"],
            "num_candidates_evaluated": tuned["num_candidates_evaluated"],
            "num_feasible": tuned["num_feasible"],
            "detector": detector.get_metadata(),
            "frozen_a1_sha256": sha256_file(args.frozen_a1_file),
            "split_manifest_sha256": split_hash,
            "unique_pairs_sha256": input_hash,
            "seeds_note": (
                f"Seeds {args.seeds} recorded; greedy LLaVA + deterministic detector "
                "yield identical predictions across seeds (zero stochastic variance)."
            ),
            "environment": collect_environment_info(),
            "git": get_git_commit(PROJECT_ROOT),
        }
        write_manifest(frozen_det_path, frozen_det)
        write_manifest(args.out_dir / "detector_error_analysis_dev.json", dev_diag)
        sel = tuned["selected"]
        print(
            f"Frozen dev detector params: lambda={sel['lambda_det']}, "
            f"c_det={sel['c_det']}, tau={sel['tau']}, "
            f"gate_rate={sel['actual_gate_rate']:.3f}, "
            f"mean_bal_acc={sel['mean_balanced_accuracy']:.4f}, "
            f"mean_fpr={sel['mean_fpr']:.4f}"
        )
        print("Test partition NOT opened (pass --evaluate-test after reviewing dev params).")
        return 0

    # Frozen test evaluation mode — NEVER refits or overwrites frozen_detector_params.json.
    if not frozen_det_path.is_file():
        raise FileNotFoundError(
            f"Missing frozen detector params: {frozen_det_path}. Run dev tuning first."
        )
    frozen_det = load_manifest(frozen_det_path)
    if frozen_det.get("frozen_a1_sha256") != sha256_file(args.frozen_a1_file):
        raise ValueError("frozen_a1_file SHA-256 mismatch vs frozen_detector_params.json")
    if frozen_det.get("split_manifest_sha256") != split_hash:
        raise ValueError("split_manifest SHA-256 mismatch vs frozen_detector_params.json")
    if frozen_det.get("unique_pairs_sha256") != input_hash:
        raise ValueError("unique_pairs_file SHA-256 mismatch vs frozen_detector_params.json")

    sel = frozen_det["selected"]
    lam = float(sel["lambda_det"])
    c_det = float(sel["c_det"])
    tau = float("inf") if sel.get("gate_unbounded") else float(sel["tau"])

    exports_dir = args.out_dir / "exports"
    ablation_rows: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "frozen_detector_file": str(frozen_det_path),
        "frozen_detector_sha256": sha256_file(frozen_det_path),
        "detector_metadata": detector.get_metadata(),
        "seeds": list(args.seeds),
        "seeds_note": frozen_det.get("seeds_note"),
        "per_split": {},
        "exports": {},
    }

    for sp in POPE_SPLITS:
        a0_test = test_by_split[sp]
        a1_test = apply_frozen_threshold(a0_test, threshold=t_star)
        det_gated_test = apply_detector_gated_rule(
            a0_test,
            t_star=t_star,
            tau=tau,
            lambda_det=lam,
            c_det=c_det,
            method_name="detector_gated",
        )
        det_no_gate_test = apply_detector_gated_rule(
            a0_test,
            t_star=t_star,
            tau=float("inf"),
            lambda_det=lam,
            c_det=c_det,
            method_name="det_no_gate",
        )

        # Export per-split JSONLs
        report["exports"][f"a0_{sp}_test"] = _export_jsonl(exports_dir / f"a0_{sp}_test.jsonl", a0_test)
        report["exports"][f"a1_{sp}_test"] = _export_jsonl(exports_dir / f"a1_{sp}_test.jsonl", a1_test)
        report["exports"][f"det_gated_{sp}_test"] = _export_jsonl(
            exports_dir / f"det_gated_{sp}_test.jsonl", det_gated_test
        )
        report["exports"][f"det_no_gate_{sp}_test"] = _export_jsonl(
            exports_dir / f"det_no_gate_{sp}_test.jsonl", det_no_gate_test
        )

        arms = [
            ("A0_greedy", a0_test, 0.0, 0),
            (
                "A1_margin_only",
                a1_test,
                0.0,
                sum(1 for a, b in zip(a0_test, a1_test) if a["predicted_label"] != b["predicted_label"]),
            ),
            (
                "det_gated",
                det_gated_test,
                sum(1 for r in det_gated_test if r["gate_triggered"]) / len(det_gated_test),
                sum(1 for r in det_gated_test if r["intervened"]),
            ),
            (
                "det_no_gate",
                det_no_gate_test,
                1.0,
                sum(1 for r in det_no_gate_test if r["intervened"]),
            ),
        ]

        for arm_name, recs, gate_rate, interv in arms:
            m = calculate_pope_metrics(recs)
            flips_a1 = compute_flip_summary(a1_test, recs)
            lat = compute_latency_overhead(a0_test, recs)
            ablation_rows.append(
                {
                    "split": sp,
                    "arm": arm_name,
                    "n": m["total"],
                    "accuracy_strict": m["strict_accuracy"],
                    "balanced_accuracy": m["balanced_accuracy"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "fpr": m["fpr"],
                    "fnr": m["fnr"],
                    "yes_ratio": m["yes_ratio_parsed"],
                    "gate_rate": gate_rate,
                    "intervention_count": interv,
                    "mean_latency_s": m["mean_latency_s"],
                    "overhead_pct_vs_a0": lat["overhead_pct"],
                    "wrong_to_right_vs_a1": flips_a1["wrong_to_right"],
                    "right_to_wrong_vs_a1": flips_a1["right_to_wrong"],
                }
            )

        # Tau-sweep ablation on test (reporting curve only — never used to retune!)
        dev_dists = sorted(abs(float(r["logit_margin"]) - t_star) for s in POPE_SPLITS for r in dev_by_split[s])
        for rate in (0.05, 0.10, 0.20, 0.30, 0.50):
            k = max(1, int(round(rate * len(dev_dists))))
            tau_r = dev_dists[min(k - 1, len(dev_dists) - 1)] + 1e-12
            sw = apply_detector_gated_rule(
                a0_test, t_star=t_star, tau=tau_r, lambda_det=lam, c_det=c_det, method_name=f"det_tau_{int(rate*100)}pct"
            )
            ms = calculate_pope_metrics(sw)
            fl_s = compute_flip_summary(a1_test, sw)
            lt_s = compute_latency_overhead(a0_test, sw)
            ablation_rows.append(
                {
                    "split": sp,
                    "arm": f"det_tau_{int(rate*100)}pct",
                    "n": ms["total"],
                    "accuracy_strict": ms["strict_accuracy"],
                    "balanced_accuracy": ms["balanced_accuracy"],
                    "precision": ms["precision"],
                    "recall": ms["recall"],
                    "f1": ms["f1"],
                    "fpr": ms["fpr"],
                    "fnr": ms["fnr"],
                    "yes_ratio": ms["yes_ratio_parsed"],
                    "gate_rate": sum(1 for r in sw if r["gate_triggered"]) / len(sw),
                    "intervention_count": sum(1 for r in sw if r["intervened"]),
                    "mean_latency_s": ms["mean_latency_s"],
                    "overhead_pct_vs_a0": lt_s["overhead_pct"],
                    "wrong_to_right_vs_a1": fl_s["wrong_to_right"],
                    "right_to_wrong_vs_a1": fl_s["right_to_wrong"],
                }
            )

        report["per_split"][sp] = {
            "a0": calculate_pope_metrics(a0_test),
            "a1": calculate_pope_metrics(a1_test),
            "det_gated": calculate_pope_metrics(det_gated_test),
            "det_no_gate": calculate_pope_metrics(det_no_gate_test),
            "flips_det_vs_a0": compute_flip_summary(a0_test, det_gated_test),
            "flips_det_vs_a1": compute_flip_summary(a1_test, det_gated_test),
            "mcnemar_det_vs_a1": exact_mcnemar_test(a1_test, det_gated_test),
            "bootstrap_bal_acc_det_minus_a1": paired_image_bootstrap(
                a1_test,
                det_gated_test,
                metric_key="balanced_accuracy",
                n_resamples=args.bootstrap_resamples,
                seed=42,
            ),
            "bootstrap_bal_acc_det_minus_a0": paired_image_bootstrap(
                a0_test,
                det_gated_test,
                metric_key="balanced_accuracy",
                n_resamples=args.bootstrap_resamples,
                seed=42,
            ),
            "latency_overhead_det_vs_a0": compute_latency_overhead(a0_test, det_gated_test),
            "detector_diagnostics_test": compute_detector_diagnostics(test_by_split[sp], score_threshold=0.3),
        }

    _write_ablation_tables(args.out_dir, ablation_rows)
    write_manifest(args.out_dir / "detector_gated_test_report.json", report)
    write_manifest(
        args.out_dir / "detector_error_analysis_test.json",
        {sp: report["per_split"][sp]["detector_diagnostics_test"] for sp in POPE_SPLITS},
    )
    print(f"Test evaluation written to {args.out_dir / 'detector_gated_test_report.json'}")
    print(f"Ablation tables written to {args.out_dir / 'ablation_table.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
