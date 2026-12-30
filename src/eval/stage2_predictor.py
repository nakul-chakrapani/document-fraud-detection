"""Stage 2 Qwen3-VL-8B-Instruct QLoRA predictor conforming to BasePredictor."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.predictors import BasePredictor, PredictionResult
from src.schemas import ForgeryVerdict
from src.stage2.dataset import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    DEFAULT_STAGE2_MODEL,
    build_messages,
    load_qwen3vl_processor,
)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def extract_json_payload(raw_text: str) -> str:
    """Strip optional markdown code fences and whitespace before strict JSON parsing."""
    text = raw_text.strip()
    match = _CODE_FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return text


class Stage2Predictor(BasePredictor):
    """4-bit NF4 Qwen3-VL-8B-Instruct predictor with optional PEFT LoRA adapter."""

    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        base_model: Optional[str] = None,
        min_pixels: Optional[int] = None,
        max_pixels: Optional[int] = None,
        max_new_tokens: int = 256,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Stage2Predictor requires a CUDA GPU (4-bit NF4 bitsandbytes). "
                "Run on your GCP L4 VM with requirements-gpu.txt installed."
            )

        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, BitsAndBytesConfig

        self.checkpoint_path = (
            Path(checkpoint_path).expanduser().resolve() if checkpoint_path is not None else None
        )
        if self.checkpoint_path is not None and not self.checkpoint_path.is_dir():
            raise FileNotFoundError(
                f"Stage 2 LoRA adapter directory not found: {self.checkpoint_path}"
            )

        train_cfg: dict = {}
        if self.checkpoint_path is not None:
            cfg_file = self.checkpoint_path / "training_config.json"
            adapter_cfg_file = self.checkpoint_path / "adapter_config.json"
            if cfg_file.is_file():
                train_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            elif adapter_cfg_file.is_file():
                ad = json.loads(adapter_cfg_file.read_text(encoding="utf-8"))
                if ad.get("base_model_name_or_path"):
                    train_cfg["model_name"] = ad["base_model_name_or_path"]

        self.base_model_name = base_model or str(train_cfg.get("model_name", DEFAULT_STAGE2_MODEL))
        self.min_pixels = int(min_pixels if min_pixels is not None else train_cfg.get("min_pixels", DEFAULT_MIN_PIXELS))
        self.max_pixels = int(max_pixels if max_pixels is not None else train_cfg.get("max_pixels", DEFAULT_MAX_PIXELS))
        self.max_new_tokens = int(max_new_tokens)

        proc_src: str | Path = self.base_model_name
        if self.checkpoint_path is not None and (self.checkpoint_path / "preprocessor_config.json").is_file():
            proc_src = self.checkpoint_path
        self.processor = load_qwen3vl_processor(
            model_name_or_path=proc_src,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        base = AutoModelForImageTextToText.from_pretrained(
            self.base_model_name,
            quantization_config=bnb_config,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

        if self.checkpoint_path is not None:
            self.model = PeftModel.from_pretrained(base, str(self.checkpoint_path))
            self.stage_used = "stage2_qwen3vl_lora"
        else:
            self.model = base
            self.stage_used = "stage2_qwen3vl_zeroshot"

        self.model.config.use_cache = True
        self.model.eval()
        self.device = torch.device("cuda:0")

    @torch.inference_mode()
    def predict(self, image_path: Path, doc_id: str) -> PredictionResult:
        start = time.perf_counter()
        input_tokens = 0
        output_tokens = 0

        try:
            with Image.open(image_path) as im:
                img = im.convert("RGB")

            messages = build_messages(img, assistant_text=None)
            prompt_text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self.processor(
                text=[prompt_text],
                images=[img],
                padding=False,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
            input_tokens = int(inputs["input_ids"].shape[1])

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                generated_ids = self.model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=self.max_new_tokens,
                )

            torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - start) * 1000.0

            completion_ids = generated_ids[:, input_tokens:]
            output_tokens = int(completion_ids.shape[1])
            raw_text = self.processor.batch_decode(
                completion_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]

            cleaned = extract_json_payload(raw_text)
            try:
                verdict_obj = ForgeryVerdict.model_validate_json(cleaned)
                return PredictionResult(
                    doc_id=doc_id,
                    verdict_obj=verdict_obj,
                    schema_valid=True,
                    latency_ms=round(latency_ms, 3),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    estimated_cost_usd=0.0,
                    stage_used=self.stage_used,
                    error=None,
                )
            except (ValidationError, ValueError) as parse_exc:
                return PredictionResult(
                    doc_id=doc_id,
                    verdict_obj=None,
                    schema_valid=False,
                    latency_ms=round(latency_ms, 3),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    estimated_cost_usd=0.0,
                    stage_used=self.stage_used,
                    error=f"Schema validation failed: {parse_exc} | raw={raw_text[:240]!r}",
                )
        except Exception as exc:
            latency_ms = (time.perf_counter() - start) * 1000.0
            return PredictionResult(
                doc_id=doc_id,
                verdict_obj=None,
                schema_valid=False,
                latency_ms=round(latency_ms, 3),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                estimated_cost_usd=0.0,
                stage_used=self.stage_used,
                error=f"{type(exc).__name__}: {exc}",
            )
