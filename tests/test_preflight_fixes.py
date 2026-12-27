"""Regression tests for Claude audit preflight fixes (branch: fix/preflight)."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from experiments import calibrate_margin, evaluate_runs, run_pope
from src.evaluation.metrics import parse_binary_answer
from src.evaluation.predictions import load_prediction_records
from src.methods.calibration import apply_frozen_threshold
from src.models.llava import Llava15
from src.utils.repro import write_manifest


class _FakeResample(Enum):
    BICUBIC = 3


class _FakeSizeDict(Mapping):
    """Mimics transformers 5.x SizeDict (mapping, not a plain dict)."""

    def __init__(self, height=None, width=None, shortest_edge=None):
        self._data = {
            "height": height,
            "width": width,
            "shortest_edge": shortest_edge,
        }

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)


def test_image_processor_info_serializes_sizedict_and_enum():
    fake_img_proc = SimpleNamespace(
        do_resize=True,
        size=_FakeSizeDict(shortest_edge=336),
        resample=_FakeResample.BICUBIC,
        do_center_crop=True,
        crop_size=_FakeSizeDict(height=336, width=336),
        image_mean=(0.481, 0.457, 0.408),
        image_std=(0.268, 0.261, 0.275),
    )
    llava = Llava15(model=SimpleNamespace(), processor=SimpleNamespace(image_processor=fake_img_proc))
    info = llava.get_image_processor_info()
    serialized = json.dumps(info)
    parsed = json.loads(serialized)

    assert parsed["available"] is True
    assert parsed["size"] == {"shortest_edge": 336}
    assert parsed["crop_size"] == {"height": 336, "width": 336}
    assert parsed["resample"] == 3


@pytest.mark.parametrize(
    "raw",
    ["", "   ", "-", "--", "**", ":::", "***", "()", '""', ".,!?", " - * : "],
)
def test_parse_binary_answer_punctuation_edge_cases(raw):
    assert parse_binary_answer(raw) == "unparsed"


def test_run_pope_rejects_a5_a6_config(tmp_path):
    cfg_path = tmp_path / "a5.json"
    cfg_path.write_text(json.dumps({"method": "a5_local_crop"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported method"):
        run_pope.main(["--config", str(cfg_path), "--project-dir", str(tmp_path)])


def _build_mini_pope_project(root: Path, n_images: int = 6):
    img_dir = root / "data" / "raw" / "POPE" / "images"
    data_dir = root / "data" / "processed" / "POPE"
    img_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)

    for i in range(n_images):
        img_name = f"COCO_val2014_{i:012d}"
        Image.new("RGB", (32, 32), "white").save(img_dir / f"{img_name}.jpg")

    for sp in ("random", "popular", "adversarial"):
        rows = []
        for i in range(n_images):
            img_name = f"COCO_val2014_{i:012d}"
            # 1 positive + 1 negative per image per split.
            rows.append(
                {
                    "id": f"p_{i}",
                    "item_id": f"{sp}_p_{i}",
                    "question_id": i * 2 + 1,
                    "question": f"Is there a cat_{i} in the image?",
                    "answer": "yes",
                    "image_source": img_name,
                    "image_path": f"data/raw/POPE/images/{img_name}.jpg",
                    "category": sp,
                }
            )
            rows.append(
                {
                    "id": f"n_{sp}_{i}",
                    "item_id": f"{sp}_n_{i}",
                    "question_id": i * 2 + 2,
                    "question": f"Is there a ghost_{sp}_{i} in the image?",
                    "answer": "no",
                    "image_source": img_name,
                    "image_path": f"data/raw/POPE/images/{img_name}.jpg",
                    "category": sp,
                }
            )
        (data_dir / f"{sp}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )


class _FakeRunnerProcessor:
    def __init__(self):
        self.tokenizer = self
        self.image_processor = SimpleNamespace(
            size=_FakeSizeDict(shortest_edge=336),
            crop_size=_FakeSizeDict(height=336, width=336),
            resample=_FakeResample.BICUBIC,
            do_center_crop=True,
        )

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


class _FakeRunnerModel:
    device = torch.device("cpu")

    def __init__(self):
        self.calls = 0

    def generate(self, **kwargs):
        self.calls += 1
        logits = torch.full((1, 20), -2.0)
        # Alternate yes/no slightly so both labels appear.
        if self.calls % 2 == 1:
            logits[0, 10] = 3.0
            logits[0, 11] = 1.0
            tok = 10
        else:
            logits[0, 10] = 0.5
            logits[0, 11] = 2.5
            tok = 11
        return SimpleNamespace(
            sequences=torch.tensor([[1, 2, 3, tok]]),
            logits=(logits,),
            scores=(logits,),
        )


def test_run_pope_end_to_end_manifest_and_resume_provenance(tmp_path, monkeypatch):
    _build_mini_pope_project(tmp_path, n_images=4)
    fake_llava = Llava15(_FakeRunnerModel(), _FakeRunnerProcessor(), model_revision="rev-aaa")
    monkeypatch.setattr(Llava15, "from_pretrained", classmethod(lambda cls, **kw: fake_llava))
    monkeypatch.setattr(
        Llava15,
        "resolve_yes_no_tokens",
        lambda self, run_vocab_audit=True: {
            "yes_ids": [10],
            "no_ids": [11],
            "yes_tokens": ["▁Yes"],
            "no_tokens": ["▁No"],
        },
    )

    cfg_path = tmp_path / "a1.json"
    cfg_path.write_text(
        json.dumps(
            {
                "method": "a1_margin",
                "model_id": Llava15.MODEL_ID,
                "model_revision": "rev-aaa",
                "load_in_4bit": False,
                "max_new_tokens": 8,
                "seed": 42,
                "extract_margin": True,
                "use_generate": True,
                "unique_pairs": False,
            }
        ),
        encoding="utf-8",
    )
    out_jsonl = tmp_path / "out" / "a1_random.jsonl"
    rc = run_pope.main(
        [
            "--config",
            str(cfg_path),
            "--project-dir",
            str(tmp_path),
            "--split",
            "random",
            "--limit",
            "4",
            "--output",
            str(out_jsonl),
        ]
    )
    assert rc == 0
    manifest_path = out_jsonl.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["completed_count"] == 4
    assert manifest["image_processor"]["size"] == {"shortest_edge": 336}
    assert manifest["image_processor"]["resample"] == 3
    assert len(load_prediction_records(out_jsonl)) == 4

    # Resuming with a different model_revision MUST fail!
    bad_cfg = tmp_path / "a1_bad_rev.json"
    bad_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    bad_data["model_revision"] = "rev-bbb"
    bad_cfg.write_text(json.dumps(bad_data), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance mismatch"):
        run_pope.main(
            [
                "--config",
                str(bad_cfg),
                "--project-dir",
                str(tmp_path),
                "--split",
                "random",
                "--limit",
                "6",
                "--resume",
                "--output",
                str(out_jsonl),
            ]
        )


def _write_synthetic_unique_pairs(path: Path, n_images: int = 10):
    rows = []
    for i in range(n_images):
        img = f"COCO_val2014_{i:012d}"
        m_pos = -0.3 + 0.2 * i  # first few positives wrongly predicted 'no'
        rows.append(
            {
                "item_id": f"pair_p_{i}",
                "model": Llava15.MODEL_ID,
                "method": "a1_margin",
                "dataset": "POPE",
                "category": "unique_all_splits",
                "seed": 42,
                "image_source": img,
                "question": f"Is there a cat_{i}?",
                "answer": "Yes" if m_pos > 0 else "No",
                "predicted_label": "yes" if m_pos > 0 else "no",
                "ground_truth": "yes",
                "latency_s": 0.5,
                "logit_margin": m_pos,
                "yes_no_mass": 0.95,
                "members": [
                    {"split": sp, "item_id": f"{sp}_p_{i}", "question_id": i * 2 + 1}
                    for sp in ("random", "popular", "adversarial")
                ],
            }
        )
        m_neg = -1.0 + 0.05 * i
        for sp in ("random", "popular", "adversarial"):
            rows.append(
                {
                    "item_id": f"pair_n_{sp}_{i}",
                    "model": Llava15.MODEL_ID,
                    "method": "a1_margin",
                    "dataset": "POPE",
                    "category": "unique_all_splits",
                    "seed": 42,
                    "image_source": img,
                    "question": f"Is there a ghost_{sp}_{i}?",
                    "answer": "Yes" if m_neg > 0 else "No",
                    "predicted_label": "yes" if m_neg > 0 else "no",
                    "ground_truth": "no",
                    "latency_s": 0.5,
                    "logit_margin": m_neg,
                    "yes_no_mass": 0.94,
                    "members": [{"split": sp, "item_id": f"{sp}_n_{i}", "question_id": i * 2 + 2}],
                }
            )
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_calibrate_rejects_incomplete_data_by_default(tmp_path):
    uniq = tmp_path / "uniq.jsonl"
    _write_synthetic_unique_pairs(uniq, n_images=10)
    split_path = tmp_path / "split.json"
    with pytest.raises(ValueError, match="Incomplete split"):
        calibrate_margin.main(
            [
                "--unique-pairs-file",
                str(uniq),
                "--split-manifest",
                str(split_path),
                "--out-dir",
                str(tmp_path / "cal"),
            ]
        )
    # Must NOT persist a split manifest from partial data.
    assert not split_path.exists()


def test_frozen_test_eval_preserves_frozen_file_and_exports_consistent_a1(tmp_path):
    uniq = tmp_path / "uniq.jsonl"
    _write_synthetic_unique_pairs(uniq, n_images=10)
    split_path = tmp_path / "split.json"
    out_dir = tmp_path / "cal"

    # Step 1: Fit on dev only (explicit test-fixture overrides).
    rc = calibrate_margin.main(
        [
            "--unique-pairs-file",
            str(uniq),
            "--split-manifest",
            str(split_path),
            "--dev-count",
            "4",
            "--max-fpr-increase",
            "0.05",
            "--grid-points",
            "21",
            "--out-dir",
            str(out_dir),
            "--expected-images",
            "10",
            "--expected-dev-images",
            "4",
            "--expected-per-split",
            "20",
        ]
    )
    assert rc == 0
    frozen_path = out_dir / "frozen_a1_threshold.json"
    frozen_bytes_before = frozen_path.read_bytes()

    # Step 2: Conflicting FPR cap in --evaluate-test MUST be rejected.
    with pytest.raises(ValueError, match="conflicts with frozen"):
        calibrate_margin.main(
            [
                "--unique-pairs-file",
                str(uniq),
                "--split-manifest",
                str(split_path),
                "--max-fpr-increase",
                "0.99",
                "--out-dir",
                str(out_dir),
                "--evaluate-test",
                "--expected-images",
                "10",
                "--expected-dev-images",
                "4",
                "--expected-per-split",
                "20",
            ]
        )

    # Step 3: Valid --evaluate-test leaves frozen file byte-identical & exports JSONLs.
    rc = calibrate_margin.main(
        [
            "--unique-pairs-file",
            str(uniq),
            "--split-manifest",
            str(split_path),
            "--out-dir",
            str(out_dir),
            "--evaluate-test",
            "--bootstrap-resamples",
            "50",
            "--expected-images",
            "10",
            "--expected-dev-images",
            "4",
            "--expected-per-split",
            "20",
        ]
    )
    assert rc == 0
    assert frozen_path.read_bytes() == frozen_bytes_before

    a1_exported = load_prediction_records(out_dir / "exports" / "a1_random_test.jsonl")
    assert len(a1_exported) == 12  # 6 test images * 2 items
    for rec in a1_exported:
        assert rec["answer"].lower() == rec["predicted_label"]
        assert "greedy_answer" in rec
        assert "greedy_predicted_label" in rec


def test_apply_frozen_threshold_preserves_greedy_answer():
    records = [
        {
            "item_id": "1",
            "answer": "No, not visible.",
            "predicted_label": "no",
            "logit_margin": -0.2,
        }
    ]
    out = apply_frozen_threshold(records, threshold=-0.5)
    assert out[0]["predicted_label"] == "yes"
    assert out[0]["answer"] == "Yes"
    assert out[0]["greedy_answer"] == "No, not visible."
    assert out[0]["greedy_predicted_label"] == "no"


def test_evaluate_runs_isolates_dev_and_test_partitions(tmp_path):
    uniq = tmp_path / "uniq.jsonl"
    _write_synthetic_unique_pairs(uniq, n_images=10)
    split_path = tmp_path / "split.json"
    cal_dir = tmp_path / "cal"

    calibrate_margin.main(
        [
            "--unique-pairs-file",
            str(uniq),
            "--split-manifest",
            str(split_path),
            "--dev-count",
            "4",
            "--out-dir",
            str(cal_dir),
            "--expected-images",
            "10",
            "--expected-dev-images",
            "4",
            "--expected-per-split",
            "20",
        ]
    )
    calibrate_margin.main(
        [
            "--unique-pairs-file",
            str(uniq),
            "--split-manifest",
            str(split_path),
            "--out-dir",
            str(cal_dir),
            "--evaluate-test",
            "--bootstrap-resamples",
            "20",
            "--expected-images",
            "10",
            "--expected-dev-images",
            "4",
            "--expected-per-split",
            "20",
        ]
    )
    eval_dir = tmp_path / "eval"
    rc = evaluate_runs.main(
        [
            "--baseline",
            str(cal_dir / "exports" / "a0_random_test.jsonl"),
            "--candidate",
            str(cal_dir / "exports" / "a1_random_test.jsonl"),
            "--split-manifest",
            str(split_path),
            "--partition",
            "test",
            "--bootstrap-resamples",
            "20",
            "--output-dir",
            str(eval_dir),
        ]
    )
    assert rc == 0
    rep = json.loads((eval_dir / "evaluation_report.json").read_text(encoding="utf-8"))
    assert rep["split_filtered"] is True
    assert rep["partition"] == "test"
    assert rep["baseline"]["metrics"]["total"] == 12
