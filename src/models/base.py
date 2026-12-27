"""Common interface for vision-language models."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math

from PIL import Image


def _check_optional_finite_float(name: str, value: float | None) -> None:
    if value is None:
        return
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number or None")


def _check_optional_unit_float(name: str, value: float | None) -> None:
    _check_optional_finite_float(name, value)
    if value is not None and not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{name} must be in [0, 1] or None")


@dataclass(frozen=True)
class GenerationResult:
    """Standard output returned by every model.

    Optional telemetry fields default to ``None`` so existing two-argument
    ``GenerationResult(answer, latency_s)`` callers remain fully compatible.
    Note: ``restricted_p_yes`` is ``sigmoid(logit_margin)`` restricted to the
    YES/NO token subsets; it is NOT a calibrated probability of correctness.
    """

    answer: str
    latency_s: float
    first_token_id: int | None = None
    first_token_text: str | None = None
    yes_logit: float | None = None
    no_logit: float | None = None
    logit_margin: float | None = None
    margin_max_diff: float | None = None
    yes_no_mass: float | None = None
    restricted_p_yes: float | None = None
    restricted_entropy: float | None = None
    scores_vs_logits_max_diff: float | None = None
    used_raw_logits: bool | None = None
    raw_yes_logits: dict[str, float] | None = None
    raw_no_logits: dict[str, float] | None = None

    def __post_init__(self):
        if not isinstance(self.answer, str):
            raise TypeError("answer must be a string")

        if (
            isinstance(self.latency_s, bool)
            or not isinstance(self.latency_s, (int, float))
            or not math.isfinite(self.latency_s)
            or self.latency_s < 0
        ):
            raise ValueError(
                "latency_s must be a finite, non-negative number"
            )

        if self.first_token_id is not None and (
            isinstance(self.first_token_id, bool)
            or not isinstance(self.first_token_id, int)
        ):
            raise ValueError("first_token_id must be an int or None")

        if self.first_token_text is not None and not isinstance(
            self.first_token_text, str
        ):
            raise ValueError("first_token_text must be a str or None")

        for field_name in (
            "yes_logit",
            "no_logit",
            "logit_margin",
            "margin_max_diff",
            "scores_vs_logits_max_diff",
        ):
            _check_optional_finite_float(field_name, getattr(self, field_name))

        for field_name in (
            "yes_no_mass",
            "restricted_p_yes",
            "restricted_entropy",
        ):
            _check_optional_unit_float(field_name, getattr(self, field_name))

        if self.used_raw_logits is not None and not isinstance(
            self.used_raw_logits, bool
        ):
            raise ValueError("used_raw_logits must be a bool or None")


class BaseVLM(ABC):
    """Abstract base class for vision-language models."""

    def __init__(self, model_name: str):
        if not model_name:
            raise ValueError("model_name cannot be empty")

        self.model_name = model_name

    @abstractmethod
    def generate(
        self,
        image: Image.Image,
        question: str,
    ) -> GenerationResult:
        """Generate an answer for an image and question."""
        raise NotImplementedError
