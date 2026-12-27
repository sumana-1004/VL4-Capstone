"""Confidence-gated local-crop verification (A5) and random-crop control (A6).

STATUS: IMPLEMENTED (CPU-tested math/coordinate logic) — NOT EXPERIMENTALLY
        VERIFIED (requires CUDA GPU for eager attention extraction and visual
        inspection of >= 10 development crops before test evaluation).

Corrected formulation (Claude review §12.2 & §12.5):
    g = 1 if |m - t*| < tau else 0
    A5: s = m + g * lambda * (m_crop - m)
    A6: s = m + g * lambda * (m_random - m)   # same g, lambda, tau, t*, crop area
    prediction = 'yes' if s > t* else 'no'

Properties:
    - When lambda == 0, A5 and A6 reduce EXACTLY to A1 (s == m).
    - Does NOT use max(m, m_crop) (which creates one-sided YES bias).
    - Attention is used purely as a heuristic region selector, NOT proof that
      an object exists.
    - A crop answering 'no' does NOT prove absence (object may lie outside crop).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import random
import re
from statistics import mean
from typing import Any

from PIL import Image, ImageDraw
import torch

from src.evaluation.metrics import calculate_pope_metrics


_POPE_OBJECT_RE = re.compile(
    r"^\s*is\s+there\s+(?:an?|the)\s+(.+?)\s+in\s+the\s+image\s*\??\s*$",
    flags=re.IGNORECASE,
)


def extract_pope_object_phrase(question: str) -> str | None:
    """Extract the queried object phrase from a standard POPE question."""
    if not isinstance(question, str):
        return None
    match = _POPE_OBJECT_RE.match(question.strip())
    if not match:
        return None
    phrase = match.group(1).strip()
    return phrase if phrase else None


def find_subsequence_positions(
    full_ids: Sequence[int],
    target_ids: Sequence[int],
    start: int = 0,
) -> list[int]:
    """Return token indices matching ``target_ids`` inside ``full_ids``."""
    if not target_ids or len(target_ids) > len(full_ids):
        return []
    n = len(target_ids)
    for i in range(start, len(full_ids) - n + 1):
        if list(full_ids[i : i + n]) == list(target_ids):
            return list(range(i, i + n))
    return []


def compute_patch_attention_grid(
    attentions_layer: torch.Tensor,
    query_positions: Sequence[int],
    image_token_start: int,
    grid_size: int = 24,
    generic_attentions_layer: torch.Tensor | None = None,
    generic_query_positions: Sequence[int] | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute head-averaged attention over the ``grid_size x grid_size`` visual grid.

    Optionally divides by attention under a generic prompt to reduce attention
    sinks (Claude review §12.5). Expects tensor shape
    ``[batch, heads, seq_len, seq_len]`` or ``[heads, seq_len, seq_len]``.
    """
    if attentions_layer.ndim == 4:
        attn = attentions_layer[0]
    elif attentions_layer.ndim == 3:
        attn = attentions_layer
    else:
        raise ValueError(
            f"Expected 3D or 4D attention tensor, got {tuple(attentions_layer.shape)}"
        )

    num_patches = grid_size * grid_size
    image_token_end = image_token_start + num_patches
    if image_token_start < 0 or image_token_end > attn.shape[-1]:
        raise ValueError(
            f"Visual span [{image_token_start}, {image_token_end}) out of bounds "
            f"for key length {attn.shape[-1]}"
        )
    if not query_positions:
        raise ValueError("query_positions must be non-empty")

    q_idx = [int(p) for p in query_positions]
    if any(p < 0 or p >= attn.shape[-2] for p in q_idx):
        raise ValueError("query_positions contains out-of-bounds index")

    # Head-mean then query-mean over visual token span -> [grid_size, grid_size].
    slice_vis = attn[:, q_idx, image_token_start:image_token_end].detach().to(torch.float64)
    score_1d = slice_vis.mean(dim=(0, 1))

    if generic_attentions_layer is not None:
        g_attn = (
            generic_attentions_layer[0]
            if generic_attentions_layer.ndim == 4
            else generic_attentions_layer
        )
        g_pos = (
            list(generic_query_positions)
            if generic_query_positions
            else [g_attn.shape[-2] - 1]
        )
        g_slice = g_attn[:, g_pos, image_token_start:image_token_end].detach().to(torch.float64)
        g_score = g_slice.mean(dim=(0, 1))
        score_1d = score_1d / (g_score + eps)

    return score_1d.reshape(grid_size, grid_size)


def select_max_attention_window(
    grid: torch.Tensor,
    window_fraction: float = 0.5,
) -> tuple[int, int, int, int, float]:
    """Select the ``(r0, c0, r1, c1)`` patch window with largest attention sum.

    Default ``window_fraction=0.5`` yields a ``12x12`` window on a ``24x24`` grid.
    """
    if grid.ndim != 2 or grid.shape[0] != grid.shape[1]:
        raise ValueError(f"Expected square 2D grid, got {tuple(grid.shape)}")
    if not 0.0 < window_fraction <= 1.0:
        raise ValueError("window_fraction must be in (0, 1]")

    g = int(grid.shape[0])
    win = max(1, min(g, int(round(g * window_fraction))))
    vals = grid.detach().to(dtype=torch.float64, device="cpu")
    if not torch.isfinite(vals).all():
        raise ValueError("Attention grid contains non-finite values")

    best_sum = -float("inf")
    best_box = (0, 0, win, win)
    for r0 in range(g - win + 1):
        for c0 in range(g - win + 1):
            w_sum = float(vals[r0 : r0 + win, c0 : c0 + win].sum().item())
            if w_sum > best_sum:
                best_sum = w_sum
                best_box = (r0, c0, r0 + win, c0 + win)
    return (*best_box, best_sum)


def get_visible_square_box(
    image_size: tuple[int, int],
    do_center_crop: bool = True,
) -> tuple[int, int, int, int]:
    """Return the visible ``(left, top, right, bottom)`` box after CLIP center crop.

    When ``do_center_crop=True`` and shortest edge is resized to 336 then center
    cropped to 336x336, the visible region is the centered square of side
    ``min(width, height)``.
    """
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {image_size}")
    if not do_center_crop or width == height:
        return (0, 0, width, height)
    side = min(width, height)
    left = (width - side) / 2.0
    top = (height - side) / 2.0
    return (
        int(round(left)),
        int(round(top)),
        int(round(left + side)),
        int(round(top + side)),
    )


def patch_window_to_image_box(
    patch_box: tuple[int, int, int, int],
    image_size: tuple[int, int],
    grid_size: int = 24,
    do_center_crop: bool = True,
) -> dict[str, Any]:
    """Map a ``(r0, c0, r1, c1)`` patch window back to original pixel coordinates.

    Also reports whether the mapped box touches the boundary of the visible
    center-cropped square seen by the full-image pass (review §12.5).
    """
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size: {image_size}")

    r0, c0, r1, c1 = patch_box
    if not (0 <= r0 < r1 <= grid_size and 0 <= c0 < c1 <= grid_size):
        raise ValueError(f"Invalid patch box {patch_box} for grid_size={grid_size}")

    vis_l, vis_t, vis_r, vis_b = get_visible_square_box(
        image_size=image_size,
        do_center_crop=do_center_crop,
    )
    vis_w = vis_r - vis_l
    vis_h = vis_b - vis_t

    raw_left = vis_l + (c0 / grid_size) * vis_w
    raw_top = vis_t + (r0 / grid_size) * vis_h
    raw_right = vis_l + (c1 / grid_size) * vis_w
    raw_bottom = vis_t + (r1 / grid_size) * vis_h

    left = max(0, min(width - 1, int(round(raw_left))))
    top = max(0, min(height - 1, int(round(raw_top))))
    right = max(left + 1, min(width, int(round(raw_right))))
    bottom = max(top + 1, min(height, int(round(raw_bottom))))

    out_of_visible = (
        raw_left < vis_l - 1e-6
        or raw_top < vis_t - 1e-6
        or raw_right > vis_r + 1e-6
        or raw_bottom > vis_b + 1e-6
    )

    return {
        "box": (left, top, right, bottom),
        "crop_size": (right - left, bottom - top),
        "visible_square": (vis_l, vis_t, vis_r, vis_b),
        "out_of_visible_square": out_of_visible,
        "full_image_has_unseen_edges": do_center_crop and width != height,
    }


def select_random_crop_box(
    image_size: tuple[int, int],
    crop_size: tuple[int, int],
    item_id: str,
    seed: int = 42,
) -> tuple[int, int, int, int]:
    """Select a deterministic random crop box with EXACT same pixel dimensions.

    Seeded by ``(seed, item_id)`` so A6 reproduces identically independent of
    iteration order (review §12.5).
    """
    width, height = image_size
    crop_w, crop_h = crop_size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size: {image_size}")
    if crop_w <= 0 or crop_h <= 0 or crop_w > width or crop_h > height:
        raise ValueError(
            f"Invalid crop_size {crop_size} for image_size {image_size}"
        )

    digest = hashlib.sha256(f"{seed}:{item_id}".encode("utf-8")).hexdigest()
    rng = random.Random(int(digest[:16], 16))

    max_left = width - crop_w
    max_top = height - crop_h
    left = rng.randint(0, max_left) if max_left > 0 else 0
    top = rng.randint(0, max_top) if max_top > 0 else 0
    return (left, top, left + crop_w, top + crop_h)


def compute_crop_score(
    m_full: float,
    m_crop: float | None,
    t_star: float,
    tau: float,
    lam: float,
) -> tuple[int, float, str]:
    """Corrected A5/A6 gated update rule.

    ``g = 1 if |m_full - t_star| < tau else 0``
    ``s = m_full + g * lam * (m_crop - m_full)``
    ``prediction = 'yes' if s > t_star else 'no'``

    When ``lam == 0.0`` (or ``g == 0``), returns ``m_full`` identically (A1).
    """
    if not all(math.isfinite(x) for x in (m_full, t_star, tau, lam)):
        raise ValueError("m_full, t_star, tau, lam must be finite")
    if tau < 0.0:
        raise ValueError("tau must be non-negative")
    if lam < 0.0:
        raise ValueError("lam must be non-negative")

    g = 1 if abs(m_full - t_star) < tau else 0
    if g == 0 or lam == 0.0:
        score = float(m_full)
    else:
        if m_crop is None or not math.isfinite(m_crop):
            raise ValueError("m_crop must be finite when gate fires and lam > 0")
        score = float(m_full) + float(lam) * (float(m_crop) - float(m_full))

    pred = "yes" if score > t_star else "no"
    return g, score, pred


def apply_crop_rule(
    records: Sequence[Mapping[str, Any]],
    t_star: float,
    tau: float,
    lam: float,
    crop_margin_key: str = "crop_margin",
    method_name: str = "a5_local_crop",
) -> list[dict[str, Any]]:
    """Apply A5 or A6 formula to records holding ``logit_margin`` and crop margin."""
    out: list[dict[str, Any]] = []
    for rec in records:
        m_full = float(rec["logit_margin"])
        raw_crop = rec.get(crop_margin_key)
        m_crop = float(raw_crop) if raw_crop is not None else None
        g, s, pred = compute_crop_score(m_full, m_crop, t_star=t_star, tau=tau, lam=lam)
        item = dict(rec)
        item["method"] = method_name
        item["crop_triggered"] = bool(g)
        item["combined_score"] = s
        item["predicted_label"] = pred
        item["threshold_t_star"] = float(t_star)
        item["gate_tau"] = float(tau)
        item["crop_lambda"] = float(lam)
        out.append(item)
    return out


def tune_a5_on_dev(
    dev_records_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    t_star: float,
    a0_dev_mean_fpr: float,
    max_fpr_increase: float = 0.03,
    lambdas: Sequence[float] = (0.25, 0.5, 0.75, 1.0),
    target_gate_rates: Sequence[float] = (0.05, 0.10, 0.20, 0.30),
    crop_margin_key: str = "crop_margin",
) -> dict[str, Any]:
    """Select ``(tau, lambda)`` on dev data with ``t*`` held fixed (review §12.2)."""
    split_names = sorted(dev_records_by_split)
    if not split_names:
        raise ValueError("dev_records_by_split cannot be empty")
    fpr_cap = a0_dev_mean_fpr + max_fpr_increase

    all_dists = sorted(
        abs(float(r["logit_margin"]) - t_star)
        for s in split_names
        for r in dev_records_by_split[s]
    )
    if not all_dists:
        raise ValueError("No development records available")

    candidates: list[dict[str, Any]] = []
    for rate in target_gate_rates:
        k = max(1, int(round(rate * len(all_dists))))
        tau = all_dists[min(k - 1, len(all_dists) - 1)]
        # Strict inequality |m - t*| < tau: nudge slightly to include boundary distance.
        tau_strict = tau + 1e-12
        for lam in lambdas:
            per_split = {}
            total_gated = 0
            total_items = 0
            for s in split_names:
                applied = apply_crop_rule(
                    dev_records_by_split[s],
                    t_star=t_star,
                    tau=tau_strict,
                    lam=float(lam),
                    crop_margin_key=crop_margin_key,
                )
                per_split[s] = calculate_pope_metrics(applied)
                total_gated += sum(1 for r in applied if r["crop_triggered"])
                total_items += len(applied)

            mean_bal_acc = mean(per_split[s]["balanced_accuracy"] for s in split_names)
            mean_fpr = mean(per_split[s]["fpr"] for s in split_names)
            candidates.append(
                {
                    "target_gate_rate": float(rate),
                    "actual_gate_rate": total_gated / total_items if total_items else 0.0,
                    "tau": tau_strict,
                    "lambda": float(lam),
                    "mean_balanced_accuracy": mean_bal_acc,
                    "mean_fpr": mean_fpr,
                    "mean_recall": mean(per_split[s]["recall"] for s in split_names),
                    "mean_f1": mean(per_split[s]["f1"] for s in split_names),
                    "feasible": mean_fpr <= fpr_cap + 1e-12,
                    "per_split": per_split,
                }
            )

    feasible = [c for c in candidates if c["feasible"]]
    if not feasible:
        raise ValueError(f"No (tau, lambda) candidate met mean FPR <= {fpr_cap:.4f}")

    best = max(
        feasible,
        key=lambda c: (
            round(c["mean_balanced_accuracy"], 12),
            -round(c["actual_gate_rate"], 12),
            -round(c["mean_fpr"], 12),
        ),
    )

    return {
        "t_star": t_star,
        "fpr_cap": fpr_cap,
        "selected": best,
        "candidates": candidates,
    }


def save_crop_inspection_image(
    image: Image.Image,
    local_box: tuple[int, int, int, int],
    random_box: tuple[int, int, int, int] | None = None,
    visible_square: tuple[int, int, int, int] | None = None,
    label: str = "",
    output_path: str | Path | None = None,
) -> Image.Image:
    """Draw visible square (blue), A5 local crop (red), and A6 random crop (green)."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    if visible_square is not None:
        draw.rectangle(visible_square, outline="blue", width=2)
    draw.rectangle(local_box, outline="red", width=3)
    if random_box is not None:
        draw.rectangle(random_box, outline="lime", width=2)
    if label:
        draw.text((8, 8), label, fill="yellow")
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out)
    return canvas
