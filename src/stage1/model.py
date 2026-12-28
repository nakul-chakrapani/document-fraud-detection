"""Stage 1 vision-only triage models: 6-channel forensic EfficientNet-B3 and SigLIP 2."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import EfficientNet_B3_Weights, efficientnet_b3
from transformers import AutoModel

DEFAULT_MODEL_NAME = "google/siglip2-base-patch16-512"


class EfficientNetB3ForensicClassifier(nn.Module):
    """6-channel (RGB + ELA + SRM noise + sharpness) EfficientNet-B3 with Avg+Max pooling."""

    def __init__(
        self,
        in_channels: int = 6,
        num_subtypes: int = 5,
        dropout: float = 0.2,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = "efficientnet_b3"
        self.in_channels = in_channels
        self.num_subtypes = num_subtypes
        self.dropout_rate = dropout

        weights = EfficientNet_B3_Weights.DEFAULT if pretrained else None
        backbone = efficientnet_b3(weights=weights)

        # Expand first conv from 3 -> 6 channels while preserving ImageNet RGB weights.
        orig_conv: nn.Conv2d = backbone.features[0][0]  # type: ignore[assignment]
        new_conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=orig_conv.out_channels,
            kernel_size=orig_conv.kernel_size,
            stride=orig_conv.stride,
            padding=orig_conv.padding,
            bias=(orig_conv.bias is not None),
        )
        with torch.no_grad():
            new_conv.weight[:, :3].copy_(orig_conv.weight)
            if in_channels > 3:
                extra_init = 0.25 * orig_conv.weight.mean(dim=1, keepdim=True)
                new_conv.weight[:, 3:].copy_(extra_init.repeat(1, in_channels - 3, 1, 1))
            if orig_conv.bias is not None and new_conv.bias is not None:
                new_conv.bias.copy_(orig_conv.bias)

        backbone.features[0][0] = new_conv
        self.features = backbone.features

        feat_dim = 1536  # EfficientNet-B3 final feature map channels
        pooled_dim = feat_dim * 2  # concat(GlobalAvgPool, GlobalMaxPool)

        self.head_neck = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Dropout(dropout),
            nn.Linear(pooled_dim, 256),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
        )
        self.binary_head = nn.Linear(256, 1)
        self.subtype_head = nn.Linear(256, num_subtypes)

    def forward(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        feat_map = self.features(pixel_values)  # (B, 1536, H/32, W/32)
        avg_pool = F.adaptive_avg_pool2d(feat_map, 1).flatten(1)
        max_pool = F.adaptive_max_pool2d(feat_map, 1).flatten(1)
        pooled = torch.cat([avg_pool, max_pool], dim=1)

        emb = self.head_neck(pooled)
        binary_logit = self.binary_head(emb).squeeze(-1)  # (B,)
        subtype_logits = self.subtype_head(emb)  # (B, num_subtypes)
        return {
            "binary_logit": binary_logit,
            "subtype_logits": subtype_logits,
        }

    def freeze_backbone(self) -> None:
        for param in self.features.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for param in self.features.parameters():
            param.requires_grad = True

    def is_backbone_frozen(self) -> bool:
        return not any(param.requires_grad for param in self.features.parameters())

    def get_param_groups(
        self,
        backbone_lr: float = 2e-4,
        head_lr: float = 1e-3,
        weight_decay: float = 0.01,
    ) -> list[dict]:
        backbone_params = [p for p in self.features.parameters() if p.requires_grad]
        head_modules = (self.head_neck, self.binary_head, self.subtype_head)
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
        self.backbone_name = "siglip2"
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
        binary_logit = self.binary_head(features).squeeze(-1)
        subtype_logits = self.subtype_head(features)
        return {
            "binary_logit": binary_logit,
            "subtype_logits": subtype_logits,
        }

    def freeze_backbone(self) -> None:
        for param in self.vision_model.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self) -> None:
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


def build_stage1_model(
    backbone: str = "efficientnet_b3",
    model_name: str = DEFAULT_MODEL_NAME,
    num_subtypes: int = 5,
    dropout: float = 0.2,
    pretrained: bool = True,
    in_channels: int = 6,
) -> nn.Module:
    """Factory creating either EfficientNet-B3 (6-ch forensic) or SigLIP 2."""
    if backbone == "efficientnet_b3":
        return EfficientNetB3ForensicClassifier(
            in_channels=in_channels,
            num_subtypes=num_subtypes,
            dropout=dropout,
            pretrained=pretrained,
        )
    if backbone == "siglip2":
        return SigLIP2ForgeryClassifier(
            model_name=model_name,
            num_subtypes=num_subtypes,
            dropout=dropout,
            pretrained=pretrained,
        )
    raise ValueError(f"Unsupported Stage 1 backbone '{backbone}'. Choose from: efficientnet_b3, siglip2.")
