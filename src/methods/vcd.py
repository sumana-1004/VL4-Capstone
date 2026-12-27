
"""Core Visual Contrastive Decoding operations.

Based on the official DAMO-NLP-SG/VCD implementation.
"""

import torch
import torch.nn.functional as F


def add_diffusion_noise(
    image_tensor: torch.Tensor,
    noise_step: int = 500,
) -> torch.Tensor:
    """Apply the VCD diffusion-noise process to a preprocessed image.

    Accepts [C, H, W] or [B, C, H, W] tensors.
    """

    if not isinstance(image_tensor, torch.Tensor):
        raise TypeError("image_tensor must be a torch.Tensor")

    if image_tensor.ndim not in (3, 4):
        raise ValueError("Expected a 3D or 4D image tensor")

    if not 0 <= noise_step <= 999:
        raise ValueError("noise_step must be between 0 and 999")

    device = image_tensor.device
    dtype = image_tensor.dtype

    # Official VCD diffusion schedule.
    betas = torch.linspace(
        -6,
        6,
        1000,
        device=device,
        dtype=torch.float32,
    )
    betas = torch.sigmoid(betas) * (0.5e-2 - 1e-5) + 1e-5

    alphas = 1.0 - betas
    alphas_prod = torch.cumprod(alphas, dim=0)
    alphas_bar_sqrt = torch.sqrt(alphas_prod)
    one_minus_alphas_bar_sqrt = torch.sqrt(1.0 - alphas_prod)

    noise = torch.randn_like(image_tensor)

    alpha_t = alphas_bar_sqrt[noise_step].to(dtype=dtype)
    sigma_t = one_minus_alphas_bar_sqrt[noise_step].to(dtype=dtype)

    return alpha_t * image_tensor + sigma_t * noise


def compute_vcd_logits(
    original_logits: torch.Tensor,
    distorted_logits: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 0.1,
) -> torch.Tensor:
    """Calculate VCD contrastive logits with adaptive plausibility filtering."""

    if original_logits.shape != distorted_logits.shape:
        raise ValueError("Both logits tensors must have identical shapes")

    if not original_logits.is_floating_point():
        raise TypeError("Logits must be floating-point tensors")

    if not distorted_logits.is_floating_point():
        raise TypeError("Logits must be floating-point tensors")

    if alpha < 0:
        raise ValueError("alpha must be non-negative")

    if not 0 < beta <= 1:
        raise ValueError("beta must be in the interval (0, 1]")

    # Contrast original-image and distorted-image distributions.
    contrastive_logits = (
        (1.0 + alpha) * original_logits
        - alpha * distorted_logits
    )

    # Adaptive plausibility constraint from official VCD sampling.
    cutoff = (
        original_logits.max(dim=-1, keepdim=True).values
        + torch.log(
            torch.tensor(
                beta,
                device=original_logits.device,
                dtype=original_logits.dtype,
            )
        )
    )

    return contrastive_logits.masked_fill(
        original_logits < cutoff,
        -float("inf"),
    )


def vcd_probabilities(
    original_logits: torch.Tensor,
    distorted_logits: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 0.1,
) -> torch.Tensor:
    """Convert VCD logits into a probability distribution."""

    logits = compute_vcd_logits(
        original_logits,
        distorted_logits,
        alpha=alpha,
        beta=beta,
    )

    return F.softmax(logits, dim=-1)
