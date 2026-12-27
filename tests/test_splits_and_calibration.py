import pytest

from src.data.splits import (
    assign_split,
    build_unique_pope_pairs,
    load_split_manifest,
    make_image_grouped_split,
    save_split_manifest,
    summarize_split_counts,
)
from src.methods.calibration import (
    apply_frozen_threshold,
    calibrate_margin_threshold,
    compute_error_predictiveness,
)


def _make_synthetic_splits():
    images = [f"COCO_val2014_{i:012d}" for i in range(1, 21)]
    by_split = {"random": [], "popular": [], "adversarial": []}
    for img in images:
        for q_idx in range(3):
            pos_q = f"Is there a pos_obj_{q_idx} in the image?"
            for sp in by_split:
                by_split[sp].append(
                    {
                        "item_id": f"{sp}_{img}_p{q_idx}",
                        "image_source": img,
                        "image_path": f"data/raw/POPE/images/{img}.jpg",
                        "question": pos_q,
                        "answer": "yes",
                        "ground_truth": "yes",
                        "logit_margin": 0.4 + 0.1 * q_idx,
                        "predicted_label": "yes" if (0.4 + 0.1 * q_idx) > 0.0 else "no",
                        "yes_no_mass": 0.95,
                    }
                )
        for q_idx in range(3):
            for sp_i, sp in enumerate(by_split):
                neg_q = f"Is there a neg_{sp}_{q_idx} in the image?"
                m = -1.0 + 0.5 * q_idx - 0.1 * sp_i
                by_split[sp].append(
                    {
                        "item_id": f"{sp}_{img}_n{q_idx}",
                        "image_source": img,
                        "image_path": f"data/raw/POPE/images/{img}.jpg",
                        "question": neg_q,
                        "answer": "no",
                        "ground_truth": "no",
                        "logit_margin": m,
                        "predicted_label": "yes" if m > 0.0 else "no",
                        "yes_no_mass": 0.92,
                    }
                )
    return images, by_split


def test_image_grouped_split_deterministic_and_disjoint(tmp_path):
    images, by_split = _make_synthetic_splits()
    split_a = make_image_grouped_split(images, dev_count=5, seed_prefix="vl4-42:")
    split_b = make_image_grouped_split(images, dev_count=5, seed_prefix="vl4-42:")

    assert split_a == split_b
    assert split_a["dev_count"] == 5
    assert split_a["test_count"] == 15
    assert set(split_a["dev_images"]).isdisjoint(set(split_a["test_images"]))

    manifest_path = tmp_path / "split.json"
    save_split_manifest(manifest_path, split_a)
    loaded = load_split_manifest(manifest_path)
    assert loaded == split_a

    dev_r, test_r = assign_split(by_split["random"], loaded)
    assert len(dev_r) == 30
    assert len(test_r) == 90
    dev_imgs = {r["image_source"] for r in dev_r}
    test_imgs = {r["image_source"] for r in test_r}
    assert dev_imgs.isdisjoint(test_imgs)

    summary = summarize_split_counts(by_split, loaded)
    assert summary["dev_images"] == 5
    assert summary["test_images"] == 15


def test_build_unique_pope_pairs_deduplicates_positives():
    _images, by_split = _make_synthetic_splits()
    dedup = build_unique_pope_pairs(by_split)
    # 20 images * (3 shared pos + 3*3 split-specific neg) = 240 unique pairs.
    assert dedup["total_images"] == 20
    assert dedup["total_unique_pairs"] == 240
    assert all(v == 120 for v in dedup["split_counts"].values())


def test_build_unique_pope_pairs_rejects_inconsistent_labels():
    bad = {
        "random": [
            {"item_id": "r1", "image_source": "img1", "question": "Is there a cat?", "answer": "yes"}
        ],
        "popular": [
            {"item_id": "p1", "image_source": "img1", "question": "Is there a cat?", "answer": "no"}
        ],
    }
    with pytest.raises(ValueError, match="Inconsistent ground truth"):
        build_unique_pope_pairs(bad)


def test_calibrate_margin_threshold_enforces_fpr_cap():
    dev = {
        "random": [
            {"item_id": "1", "ground_truth": "yes", "predicted_label": "no", "logit_margin": -0.4, "yes_no_mass": 0.9},
            {"item_id": "2", "ground_truth": "yes", "predicted_label": "no", "logit_margin": -0.1, "yes_no_mass": 0.9},
            {"item_id": "3", "ground_truth": "yes", "predicted_label": "yes", "logit_margin": 1.0, "yes_no_mass": 0.95},
            {"item_id": "4", "ground_truth": "no", "predicted_label": "no", "logit_margin": -1.5, "yes_no_mass": 0.98},
            {"item_id": "5", "ground_truth": "no", "predicted_label": "no", "logit_margin": -0.8, "yes_no_mass": 0.94},
            {"item_id": "6", "ground_truth": "no", "predicted_label": "no", "logit_margin": -0.2, "yes_no_mass": 0.9},
        ]
    }
    # At -0.5, item 6 flips to FP (FPR=1/3=0.33 > cap=0.05) -> MUST be rejected.
    # At -0.15, item 2 flips to TP while item 6 stays TN (FPR=0.0 <= 0.05) -> MUST be selected.
    cal = calibrate_margin_threshold(
        dev,
        max_fpr_increase=0.05,
        thresholds=[-1.0, -0.5, -0.25, -0.15, 0.0],
    )
    assert cal["t_star"] == pytest.approx(-0.15)
    assert cal["selected_dev_metrics"]["mean_fpr"] <= cal["fpr_cap"] + 1e-12

    applied = apply_frozen_threshold(dev["random"], threshold=cal["t_star"])
    assert len(applied) == 6
    assert all(r["method"] == "a1_margin" for r in applied)

    diag = compute_error_predictiveness(dev, threshold=cal["t_star"])
    assert diag["per_split"]["random"]["a1_error_count"] == 1
    assert diag["per_split"]["random"]["auroc_neg_dist_for_a1_errors"] is not None
