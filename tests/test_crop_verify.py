from PIL import Image
import pytest
import torch

from src.methods.crop_verify import (
    apply_crop_rule,
    compute_crop_score,
    compute_patch_attention_grid,
    extract_pope_object_phrase,
    patch_window_to_image_box,
    save_crop_inspection_image,
    select_max_attention_window,
    select_random_crop_box,
    tune_a5_on_dev,
)


def test_extract_pope_object_phrase():
    assert extract_pope_object_phrase("Is there a snowboard in the image?") == "snowboard"
    assert extract_pope_object_phrase("Is there an elephant in the image?") == "elephant"
    assert extract_pope_object_phrase("What color is the dog?") is None


def test_attention_grid_and_window_selection():
    # 1 batch, 2 heads, seq_len = 580, visual tokens start at index 2 (576 patches).
    attn = torch.zeros(1, 2, 580, 580)
    # Plant strong attention in bottom-right patch (row 20, col 20 -> idx 20*24+20=500).
    attn[:, :, 578, 2 + 500] = 10.0

    grid = compute_patch_attention_grid(attn, query_positions=[578], image_token_start=2, grid_size=24)
    assert grid.shape == (24, 24)

    r0, c0, r1, c1, w_sum = select_max_attention_window(grid, window_fraction=0.5)
    assert (r1 - r0, c1 - c0) == (12, 12)
    assert r0 <= 20 < r1 and c0 <= 20 < c1
    assert w_sum == pytest.approx(10.0)


def test_patch_window_mapping_reports_center_crop_visible_square():
    info = patch_window_to_image_box(
        patch_box=(0, 0, 12, 12),
        image_size=(640, 480),
        grid_size=24,
        do_center_crop=True,
    )
    assert info["visible_square"] == (80, 0, 560, 480)
    assert info["box"] == (80, 0, 320, 240)
    assert info["crop_size"] == (240, 240)
    assert info["full_image_has_unseen_edges"] is True
    assert info["out_of_visible_square"] is False


def test_a5_reduces_exactly_to_a1_when_lambda_zero():
    for m_full in (-2.0, -0.3, 0.0, 0.25, 1.5):
        for m_crop in (-5.0, 0.0, 5.0):
            g, score, pred = compute_crop_score(
                m_full=m_full, m_crop=m_crop, t_star=-0.2, tau=1.0, lam=0.0
            )
            assert score == m_full
            assert pred == ("yes" if m_full > -0.2 else "no")
            assert g in (0, 1)


def test_a6_uses_identical_gated_items_and_crop_dimensions():
    local_info = patch_window_to_image_box((0, 0, 12, 12), (640, 427), grid_size=24, do_center_crop=True)
    rand_a = select_random_crop_box((640, 427), local_info["crop_size"], "random_1", seed=42)
    rand_b = select_random_crop_box((640, 427), local_info["crop_size"], "random_1", seed=42)
    assert rand_a == rand_b
    assert (rand_a[2] - rand_a[0], rand_a[3] - rand_a[1]) == local_info["crop_size"]

    records = [
        {"item_id": "1", "ground_truth": "yes", "logit_margin": -0.3, "crop_margin": 0.9, "random_crop_margin": -0.4},
        {"item_id": "2", "ground_truth": "no", "logit_margin": -2.0, "crop_margin": 2.0, "random_crop_margin": 2.0},
    ]
    a5 = apply_crop_rule(records, t_star=-0.1, tau=0.5, lam=0.5, crop_margin_key="crop_margin", method_name="a5")
    a6 = apply_crop_rule(records, t_star=-0.1, tau=0.5, lam=0.5, crop_margin_key="random_crop_margin", method_name="a6")
    assert [r["crop_triggered"] for r in a5] == [r["crop_triggered"] for r in a6] == [True, False]
    assert a5[0]["predicted_label"] == "yes"
    assert a6[0]["predicted_label"] == "no"
    assert a5[1]["combined_score"] == -2.0


def test_tune_a5_on_dev_respects_fpr_cap():
    dev = {
        "random": [
            {"item_id": "1", "ground_truth": "yes", "logit_margin": -0.2, "crop_margin": 1.0},
            {"item_id": "2", "ground_truth": "no", "logit_margin": -0.25, "crop_margin": -1.0},
            {"item_id": "3", "ground_truth": "yes", "logit_margin": 1.5, "crop_margin": 1.2},
            {"item_id": "4", "ground_truth": "no", "logit_margin": -1.5, "crop_margin": -1.2},
        ]
    }
    res = tune_a5_on_dev(dev, t_star=0.0, a0_dev_mean_fpr=0.0, max_fpr_increase=0.05)
    assert res["selected"]["feasible"] is True
    assert res["selected"]["mean_fpr"] <= 0.05 + 1e-12


def test_save_crop_inspection_image(tmp_path):
    img = Image.new("RGB", (200, 100), "white")
    out_path = tmp_path / "inspect.png"
    rendered = save_crop_inspection_image(
        img,
        local_box=(50, 10, 100, 60),
        random_box=(10, 20, 60, 70),
        visible_square=(50, 0, 150, 100),
        label="test",
        output_path=out_path,
    )
    assert rendered.size == (200, 100)
    assert out_path.is_file()
