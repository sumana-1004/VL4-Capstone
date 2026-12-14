
import torch
from PIL import Image

from src.models.llava import Llava15


class FakeProcessor:
    def __init__(self):
        self.received_text = None

    def __call__(self, images, text, return_tensors):
        self.received_text = text

        return {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "pixel_values": torch.zeros((1, 3, 8, 8)),
        }

    def batch_decode(self, tokens, skip_special_tokens=True):
        return ["Yes"]


class FakeModel:
    device = torch.device("cpu")

    def __init__(self):
        self.generate_arguments = None

    def generate(self, **kwargs):
        self.generate_arguments = kwargs
        return torch.tensor([[1, 2, 3, 4]])


def test_llava_generation():
    model = FakeModel()
    processor = FakeProcessor()

    llava = Llava15(model, processor)

    image = Image.new("RGB", (64, 64))
    result = llava.generate(image, "Is there a dog?")

    assert result.answer == "Yes"
    assert result.latency_s >= 0

    assert "Is there a dog?" in processor.received_text
    assert "Answer with yes or no." in processor.received_text

    assert model.generate_arguments["max_new_tokens"] == 32
    assert model.generate_arguments["do_sample"] is False


def test_llava_rejects_invalid_image():
    llava = Llava15(FakeModel(), FakeProcessor())

    try:
        llava.generate("not an image", "Is there a dog?")
    except TypeError:
        pass
    else:
        raise AssertionError("Expected TypeError")


def test_llava_rejects_empty_question():
    llava = Llava15(FakeModel(), FakeProcessor())
    image = Image.new("RGB", (64, 64))

    try:
        llava.generate(image, "")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")
