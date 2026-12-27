import json
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from src.data.pope_data import POPEDataset
from src.evaluation.metrics import (
    binary_auroc,
    calculate_pope_metrics,
    compute_flip_summary,
    compute_latency_overhead,
    exact_mcnemar_test,
    paired_image_bootstrap,
    parse_binary_answer,
)
from src.evaluation.predictions import PredictionStore, read_legacy_predictions
from src.models.base import GenerationResult
from src.models.llava import Llava15


class FakeMarginProcessor:
    def __init__(self):
        self.tokenizer = self

    def __call__(self, images=None, text=None, return_tensors=None, add_special_tokens=False):
        return {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "pixel_values": torch.zeros((1, 3, 8, 8)),
        }

    def batch_decode(self, tokens, skip_special_tokens=True):
        tid = int(tokens[0, 0].item())
        return ["Yes" if tid == 10 else "No"]

    def convert_ids_to_tokens(self, ids):
        return ["▁Yes" if i == 10 else "▁No" for i in ids]


class FakeMarginModel:
    device = torch.device("cpu")

    def __init__(self, raw_logits, scores=None):
        self.raw_logits = raw_logits
        self.scores = scores if scores is not None else raw_logits

    def generate(self, **kwargs):
        if kwargs.get("return_dict_in_generate"):
            first_tok = int(self.scores.argmax().item())
            return SimpleNamespace(
                sequences=torch.tensor([[1, 2, 3, first_tok]]),
                logits=(self.raw_logits.unsqueeze(0),),
                scores=(self.scores.unsqueeze(0),),
            )
        first_tok = int(self.scores.argmax().item())
        return torch.tensor([[1, 2, 3, first_tok]])

    def __call__(self, **kwargs):
        return SimpleNamespace(logits=self.raw_logits.view(1, 1, -1))


def test_generation_result_optional_telemetry_backwards_compat():
    basic = GenerationResult("Yes", 0.5)
    assert basic.logit_margin is None
    assert basic.yes_no_mass is None

    rich = GenerationResult(
        answer="Yes",
        latency_s=0.5,
        first_token_id=10,
        first_token_text="▁Yes",
        yes_logit=3.0,
        no_logit=1.0,
        logit_margin=2.0,
        margin_max_diff=2.0,
        yes_no_mass=0.95,
        restricted_p_yes=0.88,
        restricted_entropy=0.5,
        scores_vs_logits_max_diff=0.0,
        used_raw_logits=True,
    )
    assert rich.logit_margin == 2.0

    with pytest.raises(ValueError, match="yes_no_mass"):
        GenerationResult("Yes", 0.5, yes_no_mass=1.2)
    with pytest.raises(ValueError, match="logit_margin"):
        GenerationResult("Yes", 0.5, logit_margin=float("nan"))


def test_llava_generate_with_margin_matches_generate():
    logits = torch.full((20,), -2.0)
    logits[10] = 4.0  # YES
    logits[11] = 1.0  # NO

    llava = Llava15(FakeMarginModel(logits), FakeMarginProcessor())
    img = Image.new("RGB", (32, 32), "white")

    plain = llava.generate(img, "Is there a cat?")
    with_m = llava.generate_with_margin(img, "Is there a cat?", yes_ids=[10], no_ids=[11])

    assert with_m.answer == plain.answer == "Yes"
    assert with_m.first_token_id == 10
    assert with_m.logit_margin == pytest.approx(3.0)
    assert with_m.used_raw_logits is True
    assert with_m.scores_vs_logits_max_diff == pytest.approx(0.0)


def test_pope_dataset_exposes_image_source_when_present(tmp_path):
    data_dir = tmp_path / "data" / "processed" / "POPE"
    img_dir = tmp_path / "data" / "raw" / "POPE" / "images"
    data_dir.mkdir(parents=True)
    img_dir.mkdir(parents=True)
    Image.new("RGB", (16, 16), "black").save(img_dir / "COCO_val2014_1.jpg")
    rec = {
        "item_id": "random_1",
        "question": "Is there a dog?",
        "answer": "yes",
        "image_source": "COCO_val2014_1",
        "image_path": "data/raw/POPE/images/COCO_val2014_1.jpg",
        "category": "random",
    }
    (data_dir / "random.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    ds = POPEDataset("random", tmp_path)
    assert ds[0]["image_source"] == "COCO_val2014_1"


def test_prediction_store_telemetry_round_trip_and_legacy_audit(tmp_path):
    path = tmp_path / "a1.jsonl"
    store = PredictionStore(path, fsync_every=2)
    rec = {
        "item_id": "random_1",
        "model": "llava-hf/llava-1.5-7b-hf",
        "method": "a1_margin",
        "dataset": "POPE",
        "category": "random",
        "seed": 42,
        "image_source": "img1",
        "answer": "Yes",
        "predicted_label": "yes",
        "ground_truth": "yes",
        "latency_s": 0.5,
        "logit_margin": 1.25,
        "yes_no_mass": 0.96,
        "crop_triggered": False,
    }
    store.append(rec)
    resumed = PredictionStore(path)
    assert resumed.records[0]["logit_margin"] == 1.25
    assert resumed.records[0]["crop_triggered"] is False

    # Legacy file missing dataset/category/seed loads cleanly without mutation.
    legacy = tmp_path / "legacy.jsonl"
    legacy.write_text(
        json.dumps(
            {
                "item_id": "random_1",
                "model": "llava-1.5-7b",
                "method": "baseline",
                "answer": "Yes",
                "predicted_label": "yes",
                "ground_truth": "yes",
                "latency_s": 0.7,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    audit = read_legacy_predictions(legacy)
    assert audit["valid_records"] == 1
    assert audit["missing_provenance_counts"]["dataset"] == 1
    assert audit["missing_provenance_counts"]["seed"] == 1


def test_metrics_extended_flips_mcnemar_bootstrap_and_auroc():
    assert parse_binary_answer("**Yes**") == "yes"
    base = [
        {"item_id": "1", "image_source": "a", "ground_truth": "yes", "predicted_label": "no", "latency_s": 1.0},
        {"item_id": "2", "image_source": "a", "ground_truth": "no", "predicted_label": "yes", "latency_s": 1.0},
        {"item_id": "3", "image_source": "b", "ground_truth": "yes", "predicted_label": "yes", "latency_s": 1.0},
        {"item_id": "4", "image_source": "b", "ground_truth": "no", "predicted_label": "no", "latency_s": 2.0},
    ]
    cand = [
        {"item_id": "1", "image_source": "a", "ground_truth": "yes", "predicted_label": "yes", "latency_s": 1.2},
        {"item_id": "2", "image_source": "a", "ground_truth": "no", "predicted_label": "no", "latency_s": 1.2},
        {"item_id": "3", "image_source": "b", "ground_truth": "yes", "predicted_label": "yes", "latency_s": 1.2},
        {"item_id": "4", "image_source": "b", "ground_truth": "no", "predicted_label": "no", "latency_s": 2.4},
    ]

    m_base = calculate_pope_metrics(base)
    assert m_base["fpr"] == pytest.approx(0.5)
    assert m_base["fnr"] == pytest.approx(0.5)
    assert m_base["balanced_accuracy"] == pytest.approx(0.5)
    assert m_base["p95_latency_s"] == pytest.approx(1.85)

    flips = compute_flip_summary(base, cand)
    assert flips["fn_to_tp"] == 1
    assert flips["fp_to_tn"] == 1
    assert flips["wrong_to_right"] == 2
    assert flips["right_to_wrong"] == 0

    mcn = exact_mcnemar_test(base, cand)
    assert mcn["p_value"] == pytest.approx(0.5)

    boot = paired_image_bootstrap(base, cand, metric_key="balanced_accuracy", n_resamples=200, seed=42)
    assert boot["delta"] == pytest.approx(0.5)
    assert boot["ci_low"] <= boot["delta"] <= boot["ci_high"]

    lat = compute_latency_overhead(base, cand)
    assert lat["overhead_pct"] == pytest.approx(20.0)

    assert binary_auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == pytest.approx(1.0)
    assert binary_auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == pytest.approx(0.0)
    assert binary_auroc([0.1, 0.2], [0, 0]) is None
