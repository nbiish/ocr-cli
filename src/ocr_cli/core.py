"""Core OCR functionality using HunyuanOCR model.

Based on official Tencent implementation:
- https://huggingface.co/tencent/HunyuanOCR
- https://github.com/Tencent-Hunyuan/HunyuanOCR
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from PIL import Image
from transformers import AutoProcessor, HunYuanVLForConditionalGeneration

if TYPE_CHECKING:
    from collections.abc import Sequence

MODEL_NAME = "tencent/HunyuanOCR"

PROMPTS = {
    "detect": "Detect and recognize text in the image, and output the text coordinates in a formatted manner.",
    "detect_zh": "检测并识别图片中的文字，将文本坐标格式化输出。",
    "extract": "Extract all text content from the image.",
    "extract_zh": "识别图片中的所有文字内容。",
    "parse": "Extract all information from the main body of the document image and represent it in markdown format. Tables should be expressed in HTML format, formulas should be represented using LaTeX format.",
    "parse_zh": "提取文档图片中正文的所有信息用 markdown 格式表示，表格用 html 格式表达，公式用 latex 格式表示。",
    "translate": "First extract the text, then translate the text content into English. Formulas should be represented in LaTeX format, and tables should be represented in HTML format.",
    "translate_zh": "先提取文字，再将文字内容翻译为英文。公式用latex格式表示，表格用html格式表示。",
}


def clean_repeated_substrings(text: str) -> str:
    """Clean repeated substrings in text to handle model repetition artifacts.
    
    This is from the official Tencent implementation.
    """
    n = len(text)
    if n < 8000:
        return text
    for length in range(2, n // 10 + 1):
        candidate = text[-length:]
        count = 0
        i = n - length
        while i >= 0 and text[i : i + length] == candidate:
            count += 1
            i -= length
        if count >= 10:
            return text[: n - length * (count - 1)]
    return text


class HunyuanOCR:
    """HunyuanOCR model wrapper for document OCR.
    
    Based on official Tencent implementation from:
    https://huggingface.co/tencent/HunyuanOCR
    """

    def __init__(
        self,
        model_path: str = MODEL_NAME,
        device: str | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        """Initialize the HunyuanOCR model.

        Args:
            model_path: HuggingFace model path or local path.
            device: Device to run on ('cuda', 'mps', 'cpu', or None for auto).
            dtype: Model dtype (default: bfloat16).
        """
        self.model_path = model_path
        self.dtype = dtype
        self._device = device
        self._model: Any = None
        self._processor: Any = None

    @property
    def device(self) -> str:
        """Get the device to use."""
        if self._device:
            return self._device
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @property
    def processor(self) -> Any:
        """Lazy load the processor."""
        if self._processor is None:
            self._processor = AutoProcessor.from_pretrained(
                self.model_path, use_fast=False
            )
        return self._processor

    @property
    def model(self) -> Any:
        """Lazy load the model following official Tencent implementation."""
        if self._model is None:
            self._model = HunYuanVLForConditionalGeneration.from_pretrained(
                self.model_path,
                attn_implementation="eager",
                dtype=self.dtype,
                device_map="auto",
            )
        return self._model

    def process_image(
        self,
        image_path: str | Path,
        prompt: str | None = None,
        task: str = "detect",
        max_tokens: int = 16384,
    ) -> str:
        """Process a single image for OCR.

        Args:
            image_path: Path to the image file.
            prompt: Custom prompt (overrides task).
            task: OCR task type ('detect', 'extract', 'parse', 'translate').
            max_tokens: Maximum tokens to generate.

        Returns:
            Extracted text from the image.
        """
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image_inputs = Image.open(image_path)
        if image_inputs.mode != "RGB":
            image_inputs = image_inputs.convert("RGB")

        text_prompt = prompt if prompt else PROMPTS.get(task, PROMPTS["detect"])

        messages = [
            {"role": "system", "content": ""},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": str(image_path)},
                    {"type": "text", "text": text_prompt},
                ],
            },
        ]

        texts = [
            self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        ]

        inputs = self.processor(
            text=texts,
            images=image_inputs,
            padding=True,
            return_tensors="pt",
        )

        with torch.no_grad():
            device = next(self.model.parameters()).device
            inputs = inputs.to(device)

            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
            )

            if "input_ids" in inputs:
                input_ids = inputs.input_ids
            else:
                input_ids = inputs.inputs

            generated_ids_trimmed = [
                out_ids[len(in_ids) :]
                for in_ids, out_ids in zip(input_ids, generated_ids, strict=False)
            ]

            output_texts = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

        result = output_texts[0] if output_texts else ""
        return clean_repeated_substrings(result)

    def process_batch(
        self,
        image_paths: Sequence[str | Path],
        prompt: str | None = None,
        task: str = "detect",
        max_tokens: int = 16384,
    ) -> list[tuple[Path, str]]:
        """Process multiple images for OCR.

        Args:
            image_paths: Sequence of paths to image files.
            prompt: Custom prompt (overrides task).
            task: OCR task type.
            max_tokens: Maximum tokens to generate per image.

        Returns:
            List of (path, extracted_text) tuples.
        """
        results = []
        for path in image_paths:
            path = Path(path)
            try:
                text = self.process_image(path, prompt=prompt, task=task, max_tokens=max_tokens)
                results.append((path, text))
            except Exception as e:
                results.append((path, f"ERROR: {e}"))
        return results
