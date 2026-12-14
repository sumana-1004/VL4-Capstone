
"""LLaVA-1.5-7B model adapter."""

import time

import torch
from PIL import Image

from src.models.base import BaseVLM, GenerationResult


class Llava15(BaseVLM):
    """LLaVA-1.5-7B implementation of the common VLM interface."""

    MODEL_ID = "llava-hf/llava-1.5-7b-hf"

    def __init__(
        self,
        model,
        processor,
        model_name=MODEL_ID,
        max_new_tokens=32,
    ):
        super().__init__(model_name)

        self.model = model
        self.processor = processor
        self.max_new_tokens = max_new_tokens

    @classmethod
    def from_pretrained(
        cls,
        model_id=MODEL_ID,
        load_in_4bit=True,
        max_new_tokens=32,
    ):
        """Load LLaVA from Hugging Face."""

        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            LlavaForConditionalGeneration,
        )

        if not torch.cuda.is_available():
            raise RuntimeError(
                "LLaVA 4-bit loading requires a CUDA GPU "
                "in this implementation. Use Colab GPU."
            )

        quantization_config = None

        if load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )

        processor = AutoProcessor.from_pretrained(model_id)

        model = LlavaForConditionalGeneration.from_pretrained(
            model_id,
            quantization_config=quantization_config,
            torch_dtype=torch.float16,
            device_map="auto",
            low_cpu_mem_usage=True,
        )

        model.eval()

        return cls(
            model=model,
            processor=processor,
            model_name=model_id,
            max_new_tokens=max_new_tokens,
        )

    def generate(
        self,
        image: Image.Image,
        question: str,
    ) -> GenerationResult:
        """Generate a greedy answer for an image and question."""

        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL Image")

        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")

        prompt = (
            "USER: <image>\n"
            f"{question}\n"
            "Answer with yes or no.\n"
            "ASSISTANT:"
        )

        inputs = self.processor(
            images=image.convert("RGB"),
            text=prompt,
            return_tensors="pt",
        )

        device = self.model.device
        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        latency = time.perf_counter() - start_time

        generated_tokens = output[
            :, inputs["input_ids"].shape[1]:
        ]

        answer = self.processor.batch_decode(
            generated_tokens,
            skip_special_tokens=True,
        )[0].strip()

        return GenerationResult(
            answer=answer,
            latency_s=latency,
        )
