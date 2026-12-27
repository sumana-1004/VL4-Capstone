"""Core Visual Contrastive Decoding (VCD) operations & dual-branch adapter.

Based on DAMO-NLP-SG/VCD (Leng et al., CVPR 2024; arXiv:2311.16922).

Note on reproduction fidelity:
    ``generate_vcd_binary()`` implements the dual-branch VCD contrastive logit
    update at the first answer position using standard ``model(**inputs)``
    forward passes without monkey-patching ``transformers`` internals. When
    ``do_sample=False`` it is a greedy adaptation; when ``do_sample=True`` it
    samples from the VCD probability distribution across controlled seeds.
    Document it as a faithful first-token VCD adaptation rather than an exact
    run of the official DAMO-NLP-SG/VCD script.
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image


def add_diffusion_noise(
    image_tensor: torch.Tensor,
    noise_step: int = 500,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply the VCD diffusion-noise process to a preprocessed image.

    Accepts ``[C, H, W]`` or ``[B, C, H, W]`` tensors. Pass ``generator`` for
    reproducible multi-seed experiments.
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

    if generator is not None:
        noise = torch.randn(
            image_tensor.shape,
            generator=generator,
            device=generator.device,
            dtype=torch.float32,
        ).to(device=device, dtype=dtype)
    else:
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

    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and non-negative")

    if not math.isfinite(beta) or not 0 < beta <= 1:
        raise ValueError("beta must be finite and in the interval (0, 1]")

    # Compute in float32 internally to prevent FP16 rounding loss on log(beta).
    orig_f32 = original_logits.to(dtype=torch.float32)
    dist_f32 = distorted_logits.to(dtype=torch.float32)

    # Contrast original-image and distorted-image distributions.
    contrastive_logits = (1.0 + alpha) * orig_f32 - alpha * dist_f32

    # Adaptive plausibility constraint from official VCD sampling.
    cutoff = orig_f32.max(dim=-1, keepdim=True).values + math.log(beta)
    filtered = contrastive_logits.masked_fill(orig_f32 < cutoff, -float("inf"))
    return filtered.to(dtype=original_logits.dtype)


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

    return F.softmax(logits.to(dtype=torch.float32), dim=-1).to(
        dtype=original_logits.dtype
    )


def generate_vcd_binary(
    llava_adapter: Any,
    image: Image.Image,
    question: str,
    *,
    alpha: float = 1.0,
    beta: float = 0.1,
    noise_step: int = 500,
    do_sample: bool = True,
    temperature: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Dual-branch first-answer-position VCD decoding for binary POPE QA.

    Runs two forward passes: clean image ``I`` and diffusion-noised ``I'``.
    Applies ``compute_vcd_logits`` (with adaptive plausibility constraint
    ``beta``) and selects either greedy argmax (``do_sample=False``) or a
    seeded categorical draw (``do_sample=True``).
    """
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("temperature must be finite and > 0")

    inputs, _prompt = llava_adapter._prepare_inputs(image, question)
    if "pixel_values" not in inputs:
        raise ValueError("VCD requires 'pixel_values' in prepared model inputs")

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    noisy_inputs = dict(inputs)
    noisy_inputs["pixel_values"] = add_diffusion_noise(
        inputs["pixel_values"],
        noise_step=noise_step,
        generator=gen,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.inference_mode():
        orig_out = llava_adapter.model(**inputs, use_cache=False)
        dist_out = llava_adapter.model(**noisy_inputs, use_cache=False)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    latency = time.perf_counter() - start

    orig_logits = orig_out.logits[0, -1].to(dtype=torch.float32)
    dist_logits = dist_out.logits[0, -1].to(dtype=torch.float32)

    vcd_logits = compute_vcd_logits(orig_logits, dist_logits, alpha=alpha, beta=beta)
    if do_sample:
        probs = F.softmax(vcd_logits / float(temperature), dim=-1)
        token_id = int(torch.multinomial(probs.cpu(), num_samples=1, generator=gen).item())
    else:
        token_id = int(vcd_logits.argmax().item())

    answer = llava_adapter.processor.batch_decode(
        torch.tensor([[token_id]], device=orig_logits.device),
        skip_special_tokens=True,
    )[0].strip()

    return {
        "answer": answer,
        "token_id": token_id,
        "latency_s": latency,
        "orig_top_token_id": int(orig_logits.argmax().item()),
        "alpha": float(alpha),
        "beta": float(beta),
        "noise_step": int(noise_step),
        "do_sample": bool(do_sample),
        "seed": int(seed),
    }
