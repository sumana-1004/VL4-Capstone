"""First-answer-position YES/NO logit-margin extraction (A1).

Important scientific note:
    A1 is a decision-threshold calibration method, NOT visual grounding and
    NOT the proposed image-evidence method. The restricted YES/NO probability
    ``sigmoid(m)`` is NOT a calibrated probability of correctness.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import math
from typing import Any

import torch


DEFAULT_YES_WORDS: tuple[str, ...] = ("Yes", "yes", "YES")
DEFAULT_NO_WORDS: tuple[str, ...] = ("No", "no", "NO")
DEFAULT_PROMPT_SUFFIX = "ASSISTANT:"


def _encode_ids(tokenizer: Any, text: str) -> list[int]:
    """Encode ``text`` without special tokens across HF and fake tokenizers."""
    encoded = tokenizer(text, add_special_tokens=False)
    if isinstance(encoded, dict):
        return [int(t) for t in encoded["input_ids"]]
    if hasattr(encoded, "input_ids"):
        return [int(t) for t in encoded.input_ids]
    return [int(t) for t in encoded]


def _decode_token_piece(tokenizer: Any, token_id: int) -> str:
    """Return printable token piece string for logging."""
    if hasattr(tokenizer, "convert_ids_to_tokens"):
        piece = tokenizer.convert_ids_to_tokens([token_id])
        if isinstance(piece, list) and piece:
            return str(piece[0])
        return str(piece)
    return str(tokenizer.decode([token_id], skip_special_tokens=False))


def _resolve_word_group(
    tokenizer: Any,
    words: Sequence[str],
    prompt_suffix: str,
    base_ids: list[int],
    include_bare_suffix: bool,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Resolve single-token IDs following ``prompt_suffix``.

    Strictly rejects multi-token continuations rather than silently taking the
    first subword.
    """
    found: set[int] = set()
    rejected: list[dict[str, Any]] = []

    contexts = [prompt_suffix + " "]
    if include_bare_suffix:
        contexts.append(prompt_suffix)

    for word in words:
        if not isinstance(word, str) or not word.strip():
            raise ValueError(f"Invalid candidate word: {word!r}")
        for ctx in contexts:
            full_text = ctx + word
            full_ids = _encode_ids(tokenizer, full_text)
            if len(full_ids) == len(base_ids) + 1 and full_ids[: len(base_ids)] == base_ids:
                found.add(full_ids[-1])
            else:
                rejected.append(
                    {
                        "word": word,
                        "context": ctx,
                        "base_ids": base_ids,
                        "full_ids": full_ids,
                        "reason": "multi_token_or_boundary_merge",
                    }
                )

    return sorted(found), rejected


def audit_yes_no_vocab(tokenizer: Any) -> dict[str, list[dict[str, Any]]]:
    """Scan tokenizer vocabulary (if available) for unexpected YES/NO variants."""
    hits: dict[str, list[dict[str, Any]]] = {"yes": [], "no": []}
    if not hasattr(tokenizer, "get_vocab"):
        return hits

    vocab = tokenizer.get_vocab()
    for _tok_str, tid in sorted(vocab.items(), key=lambda kv: int(kv[1])):
        tid_int = int(tid)
        try:
            decoded = tokenizer.decode([tid_int], skip_special_tokens=False)
        except Exception:
            continue
        norm = decoded.strip().strip(".,!?;:\"'`()[]{*}").lower()
        if norm in ("yes", "no"):
            hits[norm].append(
                {
                    "token_id": tid_int,
                    "token": _decode_token_piece(tokenizer, tid_int),
                    "decoded": decoded,
                }
            )
    return hits


def resolve_yes_no_token_ids(
    tokenizer: Any,
    prompt_suffix: str = DEFAULT_PROMPT_SUFFIX,
    yes_words: Sequence[str] = DEFAULT_YES_WORDS,
    no_words: Sequence[str] = DEFAULT_NO_WORDS,
    include_bare_suffix: bool = True,
    run_vocab_audit: bool = True,
) -> dict[str, Any]:
    """Dynamically resolve single-token YES and NO IDs after ``prompt_suffix``.

    Never hardcodes token IDs. Raises if either set is empty or overlaps.
    """
    if not isinstance(prompt_suffix, str) or not prompt_suffix:
        raise ValueError("prompt_suffix must be a non-empty string")
    if prompt_suffix != prompt_suffix.rstrip():
        raise ValueError(
            "prompt_suffix must not have trailing whitespace (review §12.3)"
        )

    base_ids = _encode_ids(tokenizer, prompt_suffix)
    if not base_ids:
        raise ValueError(f"Tokenizer produced empty IDs for suffix {prompt_suffix!r}")

    yes_ids, yes_rejected = _resolve_word_group(
        tokenizer, yes_words, prompt_suffix, base_ids, include_bare_suffix
    )
    no_ids, no_rejected = _resolve_word_group(
        tokenizer, no_words, prompt_suffix, base_ids, include_bare_suffix
    )

    if not yes_ids:
        raise ValueError(
            f"No single-token YES IDs resolved after {prompt_suffix!r}; "
            f"rejected={yes_rejected}"
        )
    if not no_ids:
        raise ValueError(
            f"No single-token NO IDs resolved after {prompt_suffix!r}; "
            f"rejected={no_rejected}"
        )

    overlap = set(yes_ids) & set(no_ids)
    if overlap:
        raise ValueError(f"YES and NO token ID sets overlap: {sorted(overlap)}")

    result: dict[str, Any] = {
        "prompt_suffix": prompt_suffix,
        "base_ids": base_ids,
        "yes_ids": yes_ids,
        "no_ids": no_ids,
        "yes_tokens": [_decode_token_piece(tokenizer, tid) for tid in yes_ids],
        "no_tokens": [_decode_token_piece(tokenizer, tid) for tid in no_ids],
        "rejected_yes": yes_rejected,
        "rejected_no": no_rejected,
    }
    if run_vocab_audit:
        result["vocab_audit"] = audit_yes_no_vocab(tokenizer)
    return result


@dataclass(frozen=True)
class MarginStats:
    """First-answer-position YES/NO logit-margin diagnostics."""

    yes_logit: float
    no_logit: float
    logit_margin: float
    margin_max_diff: float
    yes_no_mass: float
    restricted_p_yes: float
    restricted_entropy: float
    first_token_id: int
    first_token_text: str | None
    top_token_is_yes_or_no: bool
    raw_yes_logits: dict[str, float]
    raw_no_logits: dict[str, float]
    scores_vs_logits_max_diff: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "yes_logit": self.yes_logit,
            "no_logit": self.no_logit,
            "logit_margin": self.logit_margin,
            "margin_max_diff": self.margin_max_diff,
            "yes_no_mass": self.yes_no_mass,
            "restricted_p_yes": self.restricted_p_yes,
            "restricted_entropy": self.restricted_entropy,
            "first_token_id": self.first_token_id,
            "first_token_text": self.first_token_text,
            "top_token_is_yes_or_no": self.top_token_is_yes_or_no,
            "raw_yes_logits": dict(self.raw_yes_logits),
            "raw_no_logits": dict(self.raw_no_logits),
            "scores_vs_logits_max_diff": self.scores_vs_logits_max_diff,
        }


def _binary_entropy_bits(p: float) -> float:
    """Binary Shannon entropy in bits, clamped cleanly to [0, 1]."""
    p_clamped = min(max(p, 0.0), 1.0)
    if p_clamped <= 0.0 or p_clamped >= 1.0:
        return 0.0
    ent = -(p_clamped * math.log2(p_clamped) + (1.0 - p_clamped) * math.log2(1.0 - p_clamped))
    return min(max(ent, 0.0), 1.0)


def _stable_sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def compute_yes_no_margin(
    logits_1d: torch.Tensor,
    yes_ids: Sequence[int],
    no_ids: Sequence[int],
    processed_scores_1d: torch.Tensor | None = None,
    tokenizer: Any | None = None,
) -> MarginStats:
    """Compute numerically stable YES/NO logsumexp margin in float64.

    Formula:
        ``m(I, Q) = logsumexp(z[YES_IDS]) - logsumexp(z[NO_IDS])``

    ``restricted_p_yes = sigmoid(m)`` is NOT a calibrated probability of
    correctness; always inspect ``yes_no_mass`` alongside ``m``.
    """
    if not isinstance(logits_1d, torch.Tensor):
        raise TypeError("logits_1d must be a torch.Tensor")
    if logits_1d.ndim != 1:
        raise ValueError(f"Expected 1D logits tensor, got shape {tuple(logits_1d.shape)}")
    if not logits_1d.is_floating_point():
        raise TypeError("logits_1d must be a floating-point tensor")
    if not yes_ids or not no_ids:
        raise ValueError("yes_ids and no_ids must both be non-empty")

    yes_list = [int(i) for i in yes_ids]
    no_list = [int(i) for i in no_ids]
    if set(yes_list) & set(no_list):
        raise ValueError("yes_ids and no_ids must be disjoint")

    vocab_size = logits_1d.shape[0]
    for tid in yes_list + no_list:
        if tid < 0 or tid >= vocab_size:
            raise ValueError(f"Token ID {tid} out of range for vocab size {vocab_size}")

    z = logits_1d.detach().to(dtype=torch.float64, device="cpu")
    if not torch.isfinite(z).all():
        raise ValueError("logits_1d contains non-finite values (NaN or Inf)")

    yes_idx = torch.tensor(yes_list, dtype=torch.long)
    no_idx = torch.tensor(no_list, dtype=torch.long)

    yes_vals = z[yes_idx]
    no_vals = z[no_idx]

    yes_logit = float(torch.logsumexp(yes_vals, dim=0).item())
    no_logit = float(torch.logsumexp(no_vals, dim=0).item())
    margin = yes_logit - no_logit
    margin_max_diff = float((yes_vals.max() - no_vals.max()).item())

    probs = torch.softmax(z, dim=0)
    yes_no_mass = float(probs[yes_list + no_list].sum().clamp(0.0, 1.0).item())

    restricted_p_yes = _stable_sigmoid(margin)
    restricted_entropy = _binary_entropy_bits(restricted_p_yes)

    first_token_id = int(z.argmax().item())
    first_token_text = (
        _decode_token_piece(tokenizer, first_token_id) if tokenizer is not None else None
    )
    top_is_yes_or_no = first_token_id in (set(yes_list) | set(no_list))

    raw_yes_logits = {
        str(tid): float(val) for tid, val in zip(yes_list, yes_vals.tolist())
    }
    raw_no_logits = {
        str(tid): float(val) for tid, val in zip(no_list, no_vals.tolist())
    }

    diff_val: float | None = None
    if processed_scores_1d is not None:
        if processed_scores_1d.shape != logits_1d.shape:
            raise ValueError(
                "processed_scores_1d must have the same shape as logits_1d"
            )
        s = processed_scores_1d.detach().to(dtype=torch.float64, device="cpu")
        if torch.isfinite(s).all():
            diff_val = float((z - s).abs().max().item())
        else:
            # Handle -inf masks cleanly by measuring max diff over finite entries.
            finite_mask = torch.isfinite(s)
            diff_val = (
                float((z[finite_mask] - s[finite_mask]).abs().max().item())
                if finite_mask.any()
                else 0.0
            )

    return MarginStats(
        yes_logit=yes_logit,
        no_logit=no_logit,
        logit_margin=margin,
        margin_max_diff=margin_max_diff,
        yes_no_mass=yes_no_mass,
        restricted_p_yes=restricted_p_yes,
        restricted_entropy=restricted_entropy,
        first_token_id=first_token_id,
        first_token_text=first_token_text,
        top_token_is_yes_or_no=top_is_yes_or_no,
        raw_yes_logits=raw_yes_logits,
        raw_no_logits=raw_no_logits,
        scores_vs_logits_max_diff=diff_val,
    )


def predict_from_margin(margin: float, threshold: float) -> str:
    """A1 decision rule: 'yes' if margin > threshold else 'no'."""
    if not math.isfinite(margin) or not math.isfinite(threshold):
        raise ValueError("margin and threshold must be finite numbers")
    return "yes" if margin > threshold else "no"
