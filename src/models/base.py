
"""Common interface for vision-language models."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math

from PIL import Image


@dataclass(frozen=True)
class GenerationResult:
    """Standard output returned by every model."""

    answer: str
    latency_s: float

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
