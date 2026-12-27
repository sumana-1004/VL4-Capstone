import math

import pytest
import torch

from src.methods.margin import (
    compute_yes_no_margin,
    predict_from_margin,
    resolve_yes_no_token_ids,
)


class FakeTokenizer:
    """Minimal fake SentencePiece-style tokenizer for context-sensitive tests."""

    def __init__(self, mapping, vocab=None):
        self.mapping = mapping
        self._vocab = vocab or {}
        self._id_to_piece = {v: k for k, v in self._vocab.items()}

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(self.mapping[text])}

    def convert_ids_to_tokens(self, ids):
        return [self._id_to_piece.get(i, f"<tok_{i}>") for i in ids]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self._id_to_piece.get(i, "").replace("▁", " ") for i in ids)

    def get_vocab(self):
        return dict(self._vocab)


def make_fake_tokenizer():
    vocab = {
        "ASS": 10,
        "IST": 11,
        "ANT": 12,
        ":": 13,
        "▁Yes": 101,
        "▁yes": 102,
        "Yes": 103,
        "▁No": 201,
        "▁no": 202,
        "No": 203,
        "▁YES": 300,  # split into two pieces in context below
        "▁NO": 301,
        "▁Yes,": 401,  # unexpected punctuation variant for vocab audit
        "other": 500,
    }
    base = [10, 11, 12, 13]
    mapping = {
        "ASSISTANT:": base,
        # Context with space yields single word-initial tokens for Yes/yes/No/no.
        "ASSISTANT: Yes": base + [101],
        "ASSISTANT: yes": base + [102],
        "ASSISTANT: YES": base + [300, 500],  # multi-token -> must be rejected!
        "ASSISTANT: No": base + [201],
        "ASSISTANT: no": base + [202],
        "ASSISTANT: NO": base + [301, 500],  # multi-token -> must be rejected!
        # Bare suffix (no space) yields non-space variants or merges.
        "ASSISTANT:Yes": base + [103],
        "ASSISTANT:yes": [10, 11, 999],  # boundary merge -> must be rejected!
        "ASSISTANT:YES": base + [300, 500],
        "ASSISTANT:No": base + [203],
        "ASSISTANT:no": base + [202],
        "ASSISTANT:NO": base + [301, 500],
    }
    return FakeTokenizer(mapping, vocab)


def test_resolve_yes_no_token_ids_context_and_rejects_multitoken():
    tok = make_fake_tokenizer()
    resolved = resolve_yes_no_token_ids(tok, prompt_suffix="ASSISTANT:")

    assert resolved["yes_ids"] == [101, 102, 103]
    assert resolved["no_ids"] == [201, 202, 203]
    assert "▁Yes" in resolved["yes_tokens"]
    assert "▁No" in resolved["no_tokens"]
    # Multi-token YES/NO and boundary merge must be recorded as rejected.
    assert any(r["word"] == "YES" for r in resolved["rejected_yes"])
    assert any(r["word"] == "yes" for r in resolved["rejected_yes"])
    assert any(r["word"] == "NO" for r in resolved["rejected_no"])
    # Vocab audit catches unexpected punctuation-attached token.
    assert any(h["token_id"] == 401 for h in resolved["vocab_audit"]["yes"])


def test_resolve_rejects_trailing_whitespace_suffix():
    tok = make_fake_tokenizer()
    with pytest.raises(ValueError, match="trailing whitespace"):
        resolve_yes_no_token_ids(tok, prompt_suffix="ASSISTANT: ")


def test_compute_yes_no_margin_logsumexp_and_mass():
    logits = torch.tensor([0.0, 2.0, 2.0, 1.0, 0.0, -1.0], dtype=torch.float32)
    stats = compute_yes_no_margin(logits, yes_ids=[1, 2], no_ids=[3, 4])

    expected_yes = math.log(math.exp(2.0) + math.exp(2.0))
    expected_no = math.log(math.exp(1.0) + math.exp(0.0))
    expected_margin = expected_yes - expected_no
    expected_mass = float(torch.softmax(logits.double(), dim=0)[[1, 2, 3, 4]].sum())

    assert stats.yes_logit == pytest.approx(expected_yes, rel=1e-6)
    assert stats.no_logit == pytest.approx(expected_no, rel=1e-6)
    assert stats.logit_margin == pytest.approx(expected_margin, rel=1e-6)
    assert stats.margin_max_diff == pytest.approx(1.0, rel=1e-6)
    assert stats.yes_no_mass == pytest.approx(expected_mass, rel=1e-6)
    assert 0.0 <= stats.restricted_p_yes <= 1.0
    assert 0.0 <= stats.restricted_entropy <= 1.0
    assert stats.scores_vs_logits_max_diff is None


def test_compute_yes_no_margin_extreme_values_stay_finite():
    logits = torch.tensor([1000.0, 999.0, -1000.0, -999.0], dtype=torch.float32)
    stats = compute_yes_no_margin(logits, yes_ids=[0, 1], no_ids=[2, 3])
    assert math.isfinite(stats.logit_margin)
    assert math.isfinite(stats.yes_no_mass)
    assert stats.restricted_p_yes == pytest.approx(1.0)
    assert stats.restricted_entropy == pytest.approx(0.0)


def test_compute_yes_no_margin_tracks_scores_vs_logits_diff():
    raw_logits = torch.tensor([1.0, 4.0, 2.0, 0.5], dtype=torch.float32)
    processed_scores = torch.tensor([1.0, 4.0, 1.5, -float("inf")], dtype=torch.float32)
    stats = compute_yes_no_margin(
        raw_logits,
        yes_ids=[1],
        no_ids=[2],
        processed_scores_1d=processed_scores,
    )
    assert stats.scores_vs_logits_max_diff == pytest.approx(0.5)


def test_compute_yes_no_margin_rejects_bad_inputs():
    with pytest.raises(ValueError, match="disjoint"):
        compute_yes_no_margin(torch.zeros(5), yes_ids=[1, 2], no_ids=[2, 3])
    with pytest.raises(ValueError, match="non-finite"):
        compute_yes_no_margin(torch.tensor([1.0, float("nan"), 0.0]), [0], [2])
    with pytest.raises(ValueError, match="out of range"):
        compute_yes_no_margin(torch.zeros(3), yes_ids=[0], no_ids=[5])


def test_predict_from_margin():
    assert predict_from_margin(0.5, 0.0) == "yes"
    assert predict_from_margin(0.0, 0.0) == "no"
    assert predict_from_margin(-0.1, -0.5) == "yes"
