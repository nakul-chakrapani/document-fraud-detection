"""SigLIP 2 vision-encoder-only triage model with dual classification heads."""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel

DEFAULT_MODEL_NAME = "google/siglip2-base-patch16-512"


class SigLIP2ForgeryClassifier(nn.Module):
    """Vision-only SigLIP 2 encoder with LayerNorm + Dropout + binary & subtype heads."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        num_subtypes: int = 5,
        dropout: float = 0.2,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.num_subtypes = num_subtypes
        self.dropout_rate = dropout

        if pretrained:
            full_model = AutoModel.from_pretrained(model_name)
        else:
            from transformers import AutoConfig

            cfg = AutoConfig.from_pretrained(model_name)
            full_model = AutoModel.from_config(cfg)

        if not hasattr(full_model, "vision_model"):
            raise AttributeError(
                f"Model '{model_name}' does not expose a .vision_model attribute."
            )

        # Keep only the vision encoder to save VRAM and checkpoint size.
        self.vision_model = full_model.vision_model
        del full_model

        hidden_size = int(self.vision_model.config.hidden_size)
        self.hidden_size = hidden_size

        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.binary_head = nn.Linear(hidden_size, 1)
        self.subtype_head = nn.Linear(hidden_size, num_subtypes)

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs = self.vision_model(pixel_values=pixel_values)
        pooled = getattr(outputs, "pooler_output", None)
        if pooled is None:
            pooled = outputs.last_hidden_state.mean(dim=1)

        features = self.dropout(self.norm(pooled))
        binary_logit = self.binary_head(features).squeeze(-1)  # (B,)
        subtype_logits = self.subtype_head(features)  # (B, num_subtypes)
        return {
            "binary_logit": binary_logit,
            "subtype_logits": subtype_logits,
        }

    def freeze_backbone(self) -> None:
        """Freeze vision encoder weights for linear-probe warmup epochs."""
        for param in self.vision_model.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """Unfreeze full vision encoder for end-to-end fine-tuning."""
        for param in self.vision_model.parameters():
            param.requires_grad = True

    def is_backbone_frozen(self) -> bool:
        return not any(param.requires_grad for param in self.vision_model.parameters())

    def get_param_groups(
        self,
        backbone_lr: float = 1e-5,
        head_lr: float = 1e-4,
        weight_decay: float = 0.01,
    ) -> list[dict]:
        """Return differential learning-rate parameter groups for AdamW."""
        backbone_params = [p for p in self.vision_model.parameters() if p.requires_grad]
        head_modules = (self.norm, self.binary_head, self.subtype_head)
        head_params = [p for m in head_modules for p in m.parameters() if p.requires_grad]

        groups: list[dict] = []
        if backbone_params:
            groups.append(
                {
                    "params": backbone_params,
                    "lr": backbone_lr,
                    "weight_decay": weight_decay,
                    "name": "backbone",
                }
            )
        if head_params:
            groups.append(
                {
                    "params": head_params,
                    "lr": head_lr,
                    "weight_decay": weight_decay,
                    "name": "heads",
                }
            )
        return groups
