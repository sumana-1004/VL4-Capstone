"""Unit and end-to-end tests for detector-gated grounding and VCD decoding."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from experiments import calibrate_margin, run_detector_gated
from src.evaluation.predictions import load_prediction_records
from src.methods.detector_grounding import (
    DetectionResult,
    ObjectDetector,
    apply_detector_gated_rule,
    compute_detector_diagnostics,
    compute_detector_gated_score,
    extract_object_phrase,
    map_phrase_to_coco_label,
    tune_detector_gated_on_dev,
)
from src.methods.vcd import add_diffusion_noise, compute_vcd_logits, generate_vcd_binary


class _FakeDetector(ObjectDetector):
    """Deterministic fake detector counting real invocations vs cache hits."""

    def __init__(self, scores_by_img_and_label: dict[tuple[str, str], float]):
        self.scores = scores_by_img_and_label
        self._cache: dict[str, DetectionResult] = {}
        self.real_calls = 0
        self.cache_hits = 0

    def detect(self, image: Image.Image, cache_key: str | None = None) -> DetectionResult:
        if cache_key is not None and cache_key in self._cache:
            self.cache_hits += 1
            cached = self._cache[cache_key]
            return DetectionResult(
                labels=cached.labels,
                scores=cached.scores,
                boxes=cached.boxes,
                latency_s=0.0,
                cache_hit=True,
            )
        self.real_calls += 1
        labels = []
        scores = []
        boxes = []
        for (img_k, lbl), sc in self.scores.items():
            if img_k == cache_key:
                labels.append(lbl)
                scores.append(sc)
                boxes.append((1.0, 2.0, 10.0, 12.0))
        res = DetectionResult(
            labels=tuple(labels),
            scores=tuple(scores),
            boxes=tuple(boxes),
            latency_s=0.02,
            cache_hit=False,
        )
        if cache_key is not None:
            self._cache[cache_key] = res
        return res

    def get_metadata(self):
        return {
            "provider": "fake",
            "model_name": "fake_detector",
            "real_calls": self.real_calls,
            "cache_hits": self.cache_hits,
        }


def test_coco_object_phrase_and_synonym_mapping():
    assert extract_object_phrase("Is there a snowboard in the image?") == "snowboard"
    assert map_phrase_to_coco_label("snowboard") == "snowboard"
    assert map_phrase_to_coco_label("sofa") == "couch"
    assert map_phrase_to_coco_label("television") == "tv"
    assert map_phrase_to_coco_label("dogs") == "dog"
    assert map_phrase_to_coco_label("man") == "person"
    assert map_phrase_to_coco_label("fire hydrants") == "fire hydrant"
    assert map_phrase_to_coco_label("unicorn") is None
    assert map_phrase_to_coco_label("chandelier") is None


def test_detector_gated_reduces_to_a1_and_handles_nondetection():
    # lambda_det == 0 -> exact A1
    g, s, pred = compute_detector_gated_score(
        m_full=-0.2, detector_score=0.99, t_star=-0.1, tau=1.0, lambda_det=0.0, c_det=0.3
    )
    assert g is True and s == -0.2 and pred == "no"

    # tau == 0 -> never gated -> exact A1
    g, s, pred = compute_detector_gated_score(
        m_full=-0.2, detector_score=0.99, t_star=-0.1, tau=0.0, lambda_det=3.0, c_det=0.3
    )
    assert g is False and s == -0.2 and pred == "no"

    # Non-detection (score=0.0) applies only finite shift, does NOT hard-override high margin.
    g, s, pred = compute_detector_gated_score(
        m_full=0.4, detector_score=0.0, t_star=0.0, tau=1.0, lambda_det=1.0, c_det=0.2
    )
    assert g is True and s == pytest.approx(0.2) and pred == "yes"

    # Unmapped object falls back to m_full even when gated.
    g, s, pred = compute_detector_gated_score(
        m_full=-0.2, detector_score=None, t_star=0.0, tau=1.0, lambda_det=2.0, c_det=0.3, object_mapped=False
    )
    assert g is True and s == -0.2 and pred == "no"


def test_latency_accounting_only_counts_gated_items():
    # Three questions on the same image: Q1 ungated, Q2 gated (first real run -> charged!),
    # Q3 gated (reuses cache -> 0.0s). Ensures work is NEVER hidden behind pre-caching.
    recs = [
        {"item_id": "1", "image_source": "imgA", "logit_margin": -2.0, "ground_truth": "no",
         "answer": "No", "predicted_label": "no", "object_mapped": True, "detector_score": 0.1,
         "detector_raw_latency_s": 0.05, "detector_latency_s": 0.05, "base_latency_s": 0.70},
        {"item_id": "2", "image_source": "imgA", "logit_margin": 0.05, "ground_truth": "yes",
         "answer": "Yes", "predicted_label": "yes", "object_mapped": True, "detector_score": 0.9,
         "detector_raw_latency_s": 0.05, "detector_latency_s": 0.0, "base_latency_s": 0.70},
        {"item_id": "3", "image_source": "imgA", "logit_margin": -0.05, "ground_truth": "yes",
         "answer": "No", "predicted_label": "no", "object_mapped": True, "detector_score": 0.85,
         "detector_raw_latency_s": 0.05, "detector_latency_s": 0.0, "base_latency_s": 0.70},
    ]
    out = apply_detector_gated_rule(recs, t_star=0.0, tau=0.2, lambda_det=1.0, c_det=0.3)
    assert out[0]["gate_triggered"] is False and out[0]["latency_s"] == pytest.approx(0.70)
    assert out[1]["gate_triggered"] is True and out[1]["detector_arm_cache_hit"] is False
    assert out[1]["effective_detector_latency_s"] == pytest.approx(0.05)
    assert out[1]["latency_s"] == pytest.approx(0.75)
    assert out[2]["gate_triggered"] is True and out[2]["detector_arm_cache_hit"] is True
    assert out[2]["effective_detector_latency_s"] == pytest.approx(0.0)
    assert out[2]["latency_s"] == pytest.approx(0.70)


def test_end_to_end_detector_gated_runner_cache_and_ablations(tmp_path):
    img_dir = tmp_path / "data" / "raw" / "POPE" / "images"
    img_dir.mkdir(parents=True)
    n_images = 10
    scores: dict[tuple[str, str], float] = {}
    uniq_rows = []
    for i in range(n_images):
        img = f"COCO_val2014_{i:012d}"
        Image.new("RGB", (32, 32), "white").save(img_dir / f"{img}.jpg")
        # Positive "dog" strongly detected; negative "cat" low score.
        scores[(img, "dog")] = 0.92
        scores[(img, "cat")] = 0.02
        m_pos = -0.15 if i % 2 == 0 else 0.6
        m_neg = 0.10 if i % 3 == 0 else -0.8
        uniq_rows.append({
            "item_id": f"pair_p_{i}",
            "model": "llava-hf/llava-1.5-7b-hf",
            "method": "a1_margin",
            "dataset": "POPE",
            "category": "unique_all_splits",
            "seed": 42,
            "image_source": img,
            "image_path": f"data/raw/POPE/images/{img}.jpg",
            "question": "Is there a dog in the image?",
            "answer": "Yes" if m_pos > 0 else "No",
            "predicted_label": "yes" if m_pos > 0 else "no",
            "ground_truth": "yes",
            "latency_s": 0.70,
            "logit_margin": m_pos,
            "yes_no_mass": 0.95,
            "members": [{"split": sp, "item_id": f"{sp}_p_{i}", "question_id": 1} for sp in ("random", "popular", "adversarial")],
        })
        uniq_rows.append({
            "item_id": f"pair_n_{i}",
            "model": "llava-hf/llava-1.5-7b-hf",
            "method": "a1_margin",
            "dataset": "POPE",
            "category": "unique_all_splits",
            "seed": 42,
            "image_source": img,
            "image_path": f"data/raw/POPE/images/{img}.jpg",
            "question": "Is there a cat in the image?",
            "answer": "Yes" if m_neg > 0 else "No",
            "predicted_label": "yes" if m_neg > 0 else "no",
            "ground_truth": "no",
            "latency_s": 0.70,
            "logit_margin": m_neg,
            "yes_no_mass": 0.95,
            "members": [{"split": sp, "item_id": f"{sp}_n_{i}", "question_id": 2} for sp in ("random", "popular", "adversarial")],
        })

    uniq_path = tmp_path / "uniq.jsonl"
    uniq_path.write_text("\n".join(json.dumps(r) for r in uniq_rows) + "\n", encoding="utf-8")
    split_path = tmp_path / "split.json"
    cal_dir = tmp_path / "cal"

    calibrate_margin.main([
        "--unique-pairs-file", str(uniq_path),
        "--split-manifest", str(split_path),
        "--dev-count", "4",
        "--max-fpr-increase", "0.05",
        "--grid-points", "21",
        "--out-dir", str(cal_dir),
        "--expected-images", "10",
        "--expected-dev-images", "4",
        "--expected-per-split", "20",
    ])

    cfg_path = tmp_path / "det.json"
    cfg_path.write_text(json.dumps({
        "detector_model": "fasterrcnn_mobilenet_v3_large_fpn",
        "max_fpr_increase": 0.05,
        "lambda_grid": [0.0, 1.0, 2.0],
        "c_det_grid": [0.3, 0.5],
        "target_gate_rates": [0.2, 0.5, 1.0],
    }), encoding="utf-8")

    det_out = tmp_path / "det_out"
    fake_det = _FakeDetector(scores)
    rc = run_detector_gated.main([
        "--config", str(cfg_path),
        "--project-dir", str(tmp_path),
        "--unique-pairs-file", str(uniq_path),
        "--split-manifest", str(split_path),
        "--frozen-a1-file", str(cal_dir / "frozen_a1_threshold.json"),
        "--out-dir", str(det_out),
    ], detector_override=fake_det)
    assert rc == 0
    # 20 unique pairs across 10 images -> cache MUST limit detector to exactly 10 real calls!
    assert fake_det.real_calls == 10
    assert fake_det.cache_hits == 10

    frozen_path = det_out / "frozen_detector_params.json"
    frozen_bytes = frozen_path.read_bytes()

    rc = run_detector_gated.main([
        "--config", str(cfg_path),
        "--project-dir", str(tmp_path),
        "--unique-pairs-file", str(uniq_path),
        "--split-manifest", str(split_path),
        "--frozen-a1-file", str(cal_dir / "frozen_a1_threshold.json"),
        "--out-dir", str(det_out),
        "--evaluate-test",
        "--bootstrap-resamples", "30",
    ], detector_override=_FakeDetector(scores))
    assert rc == 0
    assert frozen_path.read_bytes() == frozen_bytes
    assert (det_out / "ablation_table.csv").is_file()
    assert (det_out / "ablation_table.md").is_file()
    assert (det_out / "detector_error_analysis_test.json").is_file()

    exported = load_prediction_records(det_out / "exports" / "det_gated_random_test.jsonl")
    assert len(exported) == 12
    for r in exported:
        assert {"item_id", "model", "method", "answer", "latency_s"} <= r.keys()
        assert r["answer"].lower() == r["predicted_label"]
        assert "greedy_answer" in r and "a1_predicted_label" in r


def test_vcd_seeded_noise_and_dual_branch_generation():
    img = torch.rand(3, 16, 16)
    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    assert torch.equal(
        add_diffusion_noise(img, noise_step=500, generator=g1),
        add_diffusion_noise(img, noise_step=500, generator=g2),
    )

    class _FakeVCDModel:
        def __call__(self, pixel_values, **kw):
            # Clean image favors token 10 ("Yes"); noisy image shifts slightly.
            logits = torch.full((1, 1, 20), -3.0)
            if pixel_values.std() > 0.1:
                logits[0, 0, 10] = 2.0
                logits[0, 0, 11] = 2.5
            else:
                logits[0, 0, 10] = 3.0
                logits[0, 0, 11] = 1.5
            return SimpleNamespace(logits=logits)

    class _FakeVCDAdapter:
        def __init__(self):
            self.model = _FakeVCDModel()
            self.processor = self

        def _prepare_inputs(self, image, question):
            return {"input_ids": torch.tensor([[1, 2]]), "pixel_values": torch.zeros(1, 3, 8, 8)}, "p"

        def batch_decode(self, tokens, skip_special_tokens=True):
            return ["Yes" if int(tokens[0, 0].item()) == 10 else "No"]

    out_g = generate_vcd_binary(
        _FakeVCDAdapter(), Image.new("RGB", (8, 8)), "Is there a dog?", do_sample=False, seed=42
    )
    assert out_g["answer"] == "Yes"
    assert out_g["token_id"] == 10

    out_s1 = generate_vcd_binary(
        _FakeVCDAdapter(), Image.new("RGB", (8, 8)), "Is there a dog?", do_sample=True, seed=42
    )
    out_s2 = generate_vcd_binary(
        _FakeVCDAdapter(), Image.new("RGB", (8, 8)), "Is there a dog?", do_sample=True, seed=42
    )
    assert out_s1["token_id"] == out_s2["token_id"]


def test_detector_diagnostics_reports_fnr_and_unmapped():
    recs = [
        {"item_id": "1", "ground_truth": "yes", "object_mapped": True, "detector_score": 0.8},
        {"item_id": "2", "ground_truth": "yes", "object_mapped": True, "detector_score": 0.1},
        {"item_id": "3", "ground_truth": "no", "object_mapped": True, "detector_score": 0.05},
        {"item_id": "4", "ground_truth": "yes", "object_mapped": False, "object_phrase": "unicorn"},
    ]
    diag = compute_detector_diagnostics(recs, score_threshold=0.3)
    assert diag["mapped_count"] == 3
    assert diag["unmapped_count"] == 1
    assert diag["detector_recall_on_mapped"] == pytest.approx(0.5)
    assert diag["detector_fn_rate_on_mapped"] == pytest.approx(0.5)
    assert diag["top_unmapped_phrases"] == [("unicorn", 1)]
