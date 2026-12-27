"""LLaVA-1.5-7B model adapter."""

from __future__ import annotations

import inspect
import time
from enum import Enum
from typing import Any

import torch
from PIL import Image

from src.methods.margin import (
    DEFAULT_PROMPT_SUFFIX,
    compute_yes_no_margin,
    resolve_yes_no_token_ids,
)
from src.models.base import BaseVLM, GenerationResult


def _get_input_device(model: Any) -> torch.device:
    """Safely determine target device even under device_map='auto'."""
    device = getattr(model, "device", None)
    if device is not None and str(device) != "meta":
        return torch.device(device)
    if hasattr(model, "parameters"):
        for param in model.parameters():
            if param.device.type != "meta":
                return param.device
    return torch.device("cpu")


def _jsonable(value: Any) -> Any:
    """Convert processor settings (SizeDict, enums, tuples) to JSON-safe types."""
    if isinstance(value, Enum):
        return _jsonable(value.value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    try:
        return {str(k): _jsonable(v) for k, v in dict(value).items() if v is not None}
    except (TypeError, ValueError):
        return str(value)


class Llava15(BaseVLM):
    """LLaVA-1.5-7B implementation of the common VLM interface."""

    MODEL_ID = "llava-hf/llava-1.5-7b-hf"

    def __init__(
        self,
        model,
        processor,
        model_name=MODEL_ID,
        max_new_tokens=32,
        model_revision: str | None = None,
    ):
        super().__init__(model_name)

        self.model = model
        self.processor = processor
        self.max_new_tokens = max_new_tokens
        self.model_revision = model_revision

    @staticmethod
    def build_prompt(question: str) -> str:
        """Build the exact POPE prompt ending at ASSISTANT: with no trailing space."""
        return (
            "USER: <image>\n"
            f"{question}\n"
            "Answer with yes or no.\n"
            f"{DEFAULT_PROMPT_SUFFIX}"
        )

    @classmethod
    def from_pretrained(
        cls,
        model_id=MODEL_ID,
        load_in_4bit=True,
        max_new_tokens=32,
        revision: str | None = None,
        attn_implementation: str | None = None,
    ):
        """Load LLaVA from Hugging Face."""

        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            LlavaForConditionalGeneration,
        )

        if load_in_4bit and not torch.cuda.is_available():
            raise RuntimeError(
                "LLaVA 4-bit loading requires a CUDA GPU "
                "in this implementation. Use a CUDA GPU runtime."
            )

        quantization_config = None

        if load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )

        proc_kwargs: dict[str, Any] = {}
        if revision is not None:
            proc_kwargs["revision"] = revision
        processor = AutoProcessor.from_pretrained(model_id, **proc_kwargs)

        model_kwargs: dict[str, Any] = {
            "quantization_config": quantization_config,
            "device_map": "auto" if torch.cuda.is_available() else None,
            "low_cpu_mem_usage": True,
        }
        if revision is not None:
            model_kwargs["revision"] = revision
        if attn_implementation is not None:
            model_kwargs["attn_implementation"] = attn_implementation

        # transformers 5.x prefers ``dtype`` over deprecated ``torch_dtype``.
        sig = inspect.signature(LlavaForConditionalGeneration.from_pretrained)
        if "dtype" in sig.parameters:
            model_kwargs["dtype"] = torch.float16
        else:
            model_kwargs["torch_dtype"] = torch.float16

        model = LlavaForConditionalGeneration.from_pretrained(
            model_id,
            **model_kwargs,
        )

        model.eval()

        return cls(
            model=model,
            processor=processor,
            model_name=model_id,
            max_new_tokens=max_new_tokens,
            model_revision=revision,
        )

    def _prepare_inputs(self, image: Image.Image, question: str) -> tuple[dict[str, Any], str]:
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL Image")

        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")

        prompt = self.build_prompt(question)
        inputs = self.processor(
            images=image.convert("RGB"),
            text=prompt,
            return_tensors="pt",
        )
        device = _get_input_device(self.model)
        inputs = {
            key: value.to(device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }
        return inputs, prompt

    def resolve_yes_no_tokens(self, run_vocab_audit: bool = True) -> dict[str, Any]:
        """Resolve dynamic YES/NO token IDs from the loaded processor tokenizer."""
        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is None:
            raise AttributeError("processor does not expose a tokenizer attribute")
        return resolve_yes_no_token_ids(
            tokenizer=tokenizer,
            prompt_suffix=DEFAULT_PROMPT_SUFFIX,
            run_vocab_audit=run_vocab_audit,
        )

    def get_image_processor_info(self) -> dict[str, Any]:
        """Inspect image resize/crop settings to verify A5 patch-to-pixel mapping."""
        img_proc = getattr(self.processor, "image_processor", None)
        if img_proc is None:
            return {"available": False}
        fields = (
            "do_resize",
            "size",
            "resample",
            "do_center_crop",
            "crop_size",
            "do_rescale",
            "rescale_factor",
            "do_normalize",
            "image_mean",
            "image_std",
        )
        info = {"available": True, "class": type(img_proc).__name__}
        for key in fields:
            if hasattr(img_proc, key):
                info[key] = _jsonable(getattr(img_proc, key))
        return info

    def generate(
        self,
        image: Image.Image,
        question: str,
    ) -> GenerationResult:
        """Generate a greedy answer for an image and question."""
        inputs, _prompt = self._prepare_inputs(image, question)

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

        generated_tokens = output[:, inputs["input_ids"].shape[1] :]

        answer = self.processor.batch_decode(
            generated_tokens,
            skip_special_tokens=True,
        )[0].strip()

        return GenerationResult(
            answer=answer,
            latency_s=latency,
        )

    def generate_with_margin(
        self,
        image: Image.Image,
        question: str,
        yes_ids: list[int],
        no_ids: list[int],
        use_generate: bool = True,
    ) -> GenerationResult:
        """Generate a greedy answer and extract first-answer-position YES/NO margin.

        When ``use_generate=True`` (default), requests both raw ``output_logits``
        and processed ``output_scores`` so any difference is measured explicitly.
        When ``use_generate=False``, executes one forward pass
        ``model(**inputs, use_cache=False).logits[0, -1]``.
        """
        inputs, _prompt = self._prepare_inputs(image, question)
        tokenizer = getattr(self.processor, "tokenizer", None)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_time = time.perf_counter()

        raw_logits_1d: torch.Tensor
        processed_scores_1d: torch.Tensor | None = None
        used_raw_logits = True

        with torch.inference_mode():
            if use_generate:
                gen_kwargs: dict[str, Any] = {
                    **inputs,
                    "max_new_tokens": self.max_new_tokens,
                    "do_sample": False,
                    "return_dict_in_generate": True,
                    "output_scores": True,
                    "output_logits": True,
                }
                output = self.model.generate(**gen_kwargs)

                sequences = output.sequences
                generated_tokens = sequences[:, inputs["input_ids"].shape[1] :]

                out_logits = getattr(output, "logits", None)
                out_scores = getattr(output, "scores", None)

                if out_logits is not None and len(out_logits) > 0:
                    raw_logits_1d = out_logits[0][0]
                    used_raw_logits = True
                    if out_scores is not None and len(out_scores) > 0:
                        processed_scores_1d = out_scores[0][0]
                elif out_scores is not None and len(out_scores) > 0:
                    raw_logits_1d = out_scores[0][0]
                    processed_scores_1d = out_scores[0][0]
                    used_raw_logits = False
                else:
                    raise RuntimeError(
                        "model.generate did not return logits or scores"
                    )

                answer = self.processor.batch_decode(
                    generated_tokens,
                    skip_special_tokens=True,
                )[0].strip()

                first_gen_id = int(generated_tokens[0, 0].item())
            else:
                fwd = self.model(**inputs, use_cache=False)
                raw_logits_1d = fwd.logits[0, -1]
                first_gen_id = int(raw_logits_1d.argmax().item())
                answer = self.processor.batch_decode(
                    torch.tensor([[first_gen_id]], device=raw_logits_1d.device),
                    skip_special_tokens=True,
                )[0].strip()
                used_raw_logits = True

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency = time.perf_counter() - start_time

        stats = compute_yes_no_margin(
            logits_1d=raw_logits_1d,
            yes_ids=yes_ids,
            no_ids=no_ids,
            processed_scores_1d=processed_scores_1d,
            tokenizer=tokenizer,
        )

        # Invariant: greedy first generated token must match argmax of chosen logits.
        if use_generate and stats.first_token_id != first_gen_id:
            raise RuntimeError(
                f"First generated token ({first_gen_id}) differs from logit argmax "
                f"({stats.first_token_id}); verify raw logits vs generation processors."
            )

        return GenerationResult(
            answer=answer,
            latency_s=latency,
            first_token_id=stats.first_token_id,
            first_token_text=stats.first_token_text,
            yes_logit=stats.yes_logit,
            no_logit=stats.no_logit,
            logit_margin=stats.logit_margin,
            margin_max_diff=stats.margin_max_diff,
            yes_no_mass=stats.yes_no_mass,
            restricted_p_yes=stats.restricted_p_yes,
            restricted_entropy=stats.restricted_entropy,
            scores_vs_logits_max_diff=stats.scores_vs_logits_max_diff,
            used_raw_logits=used_raw_logits,
            raw_yes_logits=stats.raw_yes_logits,
            raw_no_logits=stats.raw_no_logits,
        )
