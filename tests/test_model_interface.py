
import pytest
from PIL import Image

from src.models.base import BaseVLM, GenerationResult


class DummyVLM(BaseVLM):
    """Small fake model used to test the common interface."""

    def generate(self, image, question):
        return GenerationResult(
            answer="Yes",
            latency_s=0.25,
        )


def test_generation_result():
    result = GenerationResult(
        answer="Yes",
        latency_s=0.25,
    )

    assert result.answer == "Yes"
    assert result.latency_s == 0.25


def test_generation_result_rejects_invalid_latency():
    with pytest.raises(ValueError):
        GenerationResult("Yes", -1)


def test_base_model_requires_implementation():
    with pytest.raises(TypeError):
        BaseVLM("test-model")


def test_dummy_model_uses_common_interface():
    model = DummyVLM("dummy-model")
    image = Image.new("RGB", (64, 64))

    result = model.generate(
        image,
        "Is there a dog?",
    )

    assert result.answer == "Yes"
    assert result.latency_s == 0.25
    assert model.model_name == "dummy-model"
