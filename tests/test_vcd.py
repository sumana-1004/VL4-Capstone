
from unittest import result

import pytest
import torch

from src.methods.vcd import (
    add_diffusion_noise,
    compute_vcd_logits,
    vcd_probabilities,
)


def test_diffusion_noise_preserves_image_shape():
    image = torch.rand(3, 32, 32)

    noisy = add_diffusion_noise(image, noise_step=500)

    assert noisy.shape == image.shape
    assert noisy.dtype == image.dtype
    assert noisy.device == image.device


def test_diffusion_noise_changes_image():
    torch.manual_seed(42)
    image = torch.ones(3, 32, 32)

    noisy = add_diffusion_noise(image, noise_step=500)

    assert not torch.equal(image, noisy)


def test_diffusion_noise_supports_batch():
    image = torch.rand(2, 3, 32, 32)

    noisy = add_diffusion_noise(image, noise_step=500)

    assert noisy.shape == image.shape


def test_invalid_noise_step_is_rejected():
    image = torch.rand(3, 32, 32)

    with pytest.raises(ValueError):
        add_diffusion_noise(image, noise_step=1000)


def test_vcd_logits_calculation():
    original = torch.tensor([[4.0, 2.0, 1.0]])
    distorted = torch.tensor([[2.0, 3.0, 1.0]])

    result = compute_vcd_logits(
        original,
        distorted,
        alpha=1.0,
        beta=0.1,
    )

    expected = torch.tensor([[6.0, 1.0, -float("inf")]])

    assert torch.allclose(result, expected)

def test_vcd_probabilities_sum_to_one():
    original = torch.tensor([[4.0, 2.0, 1.0]])
    distorted = torch.tensor([[2.0, 3.0, 1.0]])

    probabilities = vcd_probabilities(original, distorted)

    assert torch.isfinite(probabilities).all()
    assert torch.allclose(
        probabilities.sum(dim=-1),
        torch.ones(1),
    )


def test_vcd_rejects_mismatched_logits():
    original = torch.randn(1, 5)
    distorted = torch.randn(1, 4)

    with pytest.raises(ValueError):
        compute_vcd_logits(original, distorted)


def test_vcd_rejects_invalid_alpha():
    logits = torch.randn(1, 5)

    with pytest.raises(ValueError):
        compute_vcd_logits(logits, logits, alpha=-1)


def test_vcd_rejects_invalid_beta():
    logits = torch.randn(1, 5)

    with pytest.raises(ValueError):
        compute_vcd_logits(logits, logits, beta=0)
