"""Stage 1 predictor wrapper (EfficientNet-B3 6-ch forensic or SigLIP 2) for evaluate.py."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Optional

import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.predictors import BasePredictor, PredictionResult
from src.schemas import ForgeryVerdict, TamperType
from src.stage1.dataset import (
    DEFAULT_EFFNET_SIZE,
    DEFAULT_MODEL_NAME,
    SUBTYPE_LABELS,
    compute_forensic_6ch_tensor,
    load_image_processor,
)
from src.stage1.model import build_stage1_model
from src.stage1.train import select_device


class Stage1Predictor(BasePredictor):
    """Fast vision-only Stage 1 triage predictor loading EfficientNet-B3 or SigLIP 2."""

    def __init__(
        self,
        checkpoint_path: Path,
        thresholds_path: Optional[Path] = None,
        device: Optional[str] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Stage 1 checkpoint not found: {self.checkpoint_path}")

        self.device = select_device(device)
        self.use_bf16 = self.device.type == "cuda"

        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        cfg_path = self.checkpoint_path.parent / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else ckpt.get("config", {})

        self.backbone = str(cfg.get("backbone", "siglip2"))
        self.model_name = str(cfg.get("model_name", DEFAULT_MODEL_NAME))
        dropout = float(cfg.get("dropout", 0.2))
        self.in_channels = int(cfg.get("in_channels", 6 if self.backbone == "efficientnet_b3" else 3))
        raw_sz = cfg.get("image_size", list(DEFAULT_EFFNET_SIZE if self.backbone == "efficientnet_b3" else (512, 512)))
        self.image_size = (int(raw_sz[0]), int(raw_sz[1]))
        self.subtype_labels: list[str] = list(cfg.get("subtype_labels", SUBTYPE_LABELS))
        self.stage_used = f"stage1_{self.backbone}"

        self.processor = load_image_processor(self.model_name) if self.backbone == "siglip2" else None
        self.model = build_stage1_model(
            backbone=self.backbone,
            model_name=self.model_name,
            num_subtypes=len(self.subtype_labels),
            dropout=dropout,
            pretrained=False,
            in_channels=self.in_channels,
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        resolved_thr_path = (
            Path(thresholds_path).expanduser().resolve()
            if thresholds_path is not None
            else self.checkpoint_path.parent / "thresholds.json"
        )
        if resolved_thr_path.is_file():
            thr_data = json.loads(resolved_thr_path.read_text(encoding="utf-8"))
            self.threshold = float(thr_data.get("single_stage_threshold", 0.5))
            self.t_low = float(thr_data.get("cascade_t_low", self.threshold))
            self.t_high = float(thr_data.get("cascade_t_high", self.threshold))
        else:
            print(
                f"Warning: {resolved_thr_path} not found; defaulting to threshold=0.50.",
                file=sys.stderr,
            )
            self.threshold = 0.5
            self.t_low = 0.5
            self.t_high = 0.5

        self._warmup()

    def _preprocess(self, img: Image.Image) -> torch.Tensor:
        if self.backbone == "efficientnet_b3":
            return compute_forensic_6ch_tensor(img, target_hw=self.image_size).unsqueeze(0).to(self.device)
        assert self.processor is not None
        return self.processor(images=img, return_tensors="pt")["pixel_values"].to(self.device)

    @torch.inference_mode()
    def _warmup(self) -> None:
        dummy_h, dummy_w = self.image_size
        dummy = Image.new("RGB", (dummy_w, dummy_h), color=(255, 255, 255))
        pv = self._preprocess(dummy)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            _ = self.model(pv)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, image_path: Path, doc_id: str) -> PredictionResult:
        start = time.perf_counter()
        try:
            with Image.open(image_path) as im:
                img = im.convert("RGB")

            pixel_values = self._preprocess(img)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                outputs = self.model(pixel_values)

            if self.device.type == "cuda":
                torch.cuda.synchronize()

            latency_ms = (time.perf_counter() - start) * 1000.0
            p_tampered = float(torch.sigmoid(outputs["binary_logit"].float()).squeeze().item())
            sub_probs = torch.softmax(outputs["subtype_logits"].float(), dim=-1).squeeze(0).cpu().tolist()

            if p_tampered < self.t_low:
                route = "auto_authentic"
            elif p_tampered >= self.t_high:
                route = "auto_tampered"
            else:
                route = "escalate_stage2"

            # Keep confidence aligned with metrics.py ROC orientation:
            # score = confidence if tampered else (1.0 - confidence) => recovers exact p_tampered.
            if p_tampered >= self.threshold:
                verdict = "tampered"
                confidence = p_tampered
                tampered_indices = [i for i, lbl in enumerate(self.subtype_labels) if lbl != "none"]
                best_sub_idx = max(tampered_indices, key=lambda i: sub_probs[i])
                tamper_type: TamperType = self.subtype_labels[best_sub_idx]  # type: ignore[assignment]
                suspected_region = "full_document_stage1_triage"
            else:
                verdict = "authentic"
                confidence = 1.0 - p_tampered
                tamper_type = "none"
                suspected_region = "none"

            top_pairs = sorted(
                zip(self.subtype_labels, sub_probs),
                key=lambda kv: kv[1],
                reverse=True,
            )[:2]
            top_str = ", ".join(f"{lbl}={prob:.3f}" for lbl, prob in top_pairs)
            explanation = (
                f"Stage 1 ({self.backbone}) triage: p_tampered={p_tampered:.4f} "
                f"(threshold={self.threshold:.4f}, route={route}, band=[{self.t_low:.3f}, {self.t_high:.3f}]). "
                f"Top subtypes: {top_str}."
            )

            verdict_obj = ForgeryVerdict(
                verdict=verdict,
                confidence=round(min(1.0, max(0.0, confidence)), 6),
                tamper_type=tamper_type,
                suspected_region=suspected_region,
                explanation=explanation,
            )
            return PredictionResult(
                doc_id=doc_id,
                verdict_obj=verdict_obj,
                schema_valid=True,
                latency_ms=round(latency_ms, 3),
                input_tokens=0,
                output_tokens=0,
                estimated_cost_usd=0.0,
                stage_used=self.stage_used,
                error=None,
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - start) * 1000.0
            return PredictionResult(
                doc_id=doc_id,
                verdict_obj=None,
                schema_valid=False,
                latency_ms=round(latency_ms, 3),
                input_tokens=0,
                output_tokens=0,
                estimated_cost_usd=0.0,
                stage_used=self.stage_used,
                error=f"{type(exc).__name__}: {exc}",
            )
