# VCD and OPERA Integration Feasibility Assessment

> **Status:** Neither VCD nor OPERA is implemented end-to-end as a decoding
> method in this repository. Do **not** cite either baseline as reproduced.

## 1. Visual Contrastive Decoding (VCD) — CVPR 2024
- **What exists in this repo:** [src/methods/vcd.py](../src/methods/vcd.py)
  contains **isolated tensor/math helpers only**:
  - `add_diffusion_noise(image_tensor, noise_step=500)`
  - `compute_vcd_logits(original_logits, distorted_logits, alpha=1.0, beta=0.1)`
  - `vcd_probabilities(...)`
- **What is missing for genuine reproduction:**
  1. Dual-branch generation loop maintaining separate KV caches for clean image `I` and diffused image `I'`.
  2. Paper-faithful sampling decoding (`do_sample=True` over `vcd_probabilities`) across >= 3 random seeds (plus a clearly labeled greedy adaptation if comparing on Track A).
  3. Reproducible `torch.Generator` seeding inside `add_diffusion_noise` (currently uses global RNG state).
  4. Casting `log(beta)` and contrastive logits to `float32` to avoid FP16 rounding loss.
  5. Pre-patch diffusion noise handling for Qwen2-VL (its processor emits packed 2D `pixel_values`, which `add_diffusion_noise` rejects).
  6. Note from review §4: for binary yes/no decoding with `beta=0.1`, VCD cannot flip an answer whenever `|m| > ln(10) ≈ 2.30`.
- **Implementation label:** `PARTIALLY COMPLETE` (math helpers only; **not** integrated into decoding).

## 2. OPERA — CVPR 2024
- **What exists in this repo:** Nothing. Zero source files or tests.
- **Actual algorithm requirements:**
  - Beam search (`N_can = 5` default).
  - Full `eager` self-attention maps to compute column-wise over-trust penalties over a local window (`scale factor sigma = 50`, `penalty weight alpha = 1`).
  - Retrospection-allocation rollback (`threshold r = 15`) when summary-token over-trust persists.
- **Key engineering & protocol risks:**
  - Official OPERA code relies on a patched, older `transformers` release that predates `Qwen2-VL` and `transformers 5.x`. Any port must be explicitly labeled a **reimplementation**, not the official code.
  - On 1-token POPE yes/no answers, OPERA's over-trust aggregation/retrospection cannot meaningfully trigger (answers are shorter than the ~10-token lag noted in the paper). OPERA requires multi-token captioning (e.g., COCO-CHAIR / AMBER generative) for a fair test.
  - Requires `eager` attention + 5 beams, raising substantial T4 14.5 GB VRAM risk.
- **Implementation label:** `NOT COMPLETE` (blocked by hardware/VRAM and deadline).

## 3. Why Neither Is Claimed as Reproduced
Under the project's experimental-integrity rules and the 29 December 2026 deadline, this repository does **not** fabricate VCD or OPERA results, does **not** include superficial approximations labeled as official baselines, and leaves both as explicitly documented future work requiring CUDA GPU capacity and captioning benchmarks.
