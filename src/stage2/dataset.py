"""Stage 2 Qwen3-VL-8B-Instruct dataset, grounded JSON targets, and label-masked collator."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.predictors import FORENSIC_SYSTEM_PROMPT, FORENSIC_USER_PROMPT
from src.schemas import DocumentMetadata, ForgeryVerdict
from src.stage1.dataset import build_train_augmentations, load_split_records

DEFAULT_STAGE2_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
DEFAULT_MIN_PIXELS = 256 * 28 * 28
DEFAULT_MAX_PIXELS = 1024 * 28 * 28


def load_qwen3vl_processor(
    model_name_or_path: str | Path = DEFAULT_STAGE2_MODEL,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> Any:
    """Load Qwen3-VL processor with explicit pixel caps to prevent L4 OOMs."""
    processor = AutoProcessor.from_pretrained(
        str(model_name_or_path),
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    img_proc = getattr(processor, "image_processor", None)
    if img_proc is not None:
        if hasattr(img_proc, "min_pixels"):
            img_proc.min_pixels = min_pixels
        if hasattr(img_proc, "max_pixels"):
            img_proc.max_pixels = max_pixels
        if hasattr(img_proc, "size") and isinstance(img_proc.size, dict):
            img_proc.size = {
                **img_proc.size,
                "shortest_edge": min_pixels,
                "longest_edge": max_pixels,
            }
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None:
        tokenizer.padding_side = "right"
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
    return processor


def build_target_verdict(rec: DocumentMetadata) -> ForgeryVerdict:
    """Build a concise, grounded ForgeryVerdict JSON target from ground-truth metadata."""
    d = rec.tamper_details or {}
    doc_label = "paystub" if rec.doc_type == "paystub" else "invoice"

    if rec.tamper_type == "none":
        if rec.doc_type == "paystub":
            gross = d.get("gross_pay", "")
            ded = d.get("total_deductions", "")
            expl = (
                f"All paystub row-level and summary calculations reconcile "
                f"(Gross {gross} - Deductions {ded} = Net Pay {rec.displayed_value}), "
                "and typography/pixels are consistent throughout."
            )
        else:
            sub = d.get("subtotal", "")
            tax = d.get("tax_amount", "")
            disc = d.get("discount", "$0.00")
            ship = d.get("shipping", "$0.00")
            disc_part = f" - Discount {disc}" if disc and disc != "$0.00" else ""
            ship_part = f" + Shipping {ship}" if ship and ship != "$0.00" else ""
            expl = (
                f"All invoice line items and summary totals reconcile "
                f"(Subtotal {sub}{disc_part} + Tax {tax}{ship_part} = Amount Due {rec.displayed_value}), "
                "and typography/pixels are consistent throughout."
            )
        return ForgeryVerdict(
            verdict="authentic",
            confidence=0.95,
            tamper_type="none",
            suspected_region="none",
            explanation=expl,
        )

    if rec.tamper_type == "arithmetic_mismatch":
        variant = str(d.get("variant", "arithmetic_error"))
        delta = str(d.get("delta", "unknown"))
        if variant == "upstream_hours_x_rate_mismatch":
            expl = (
                f"Upstream arithmetic mismatch in {rec.target_field}: Hours * Rate does not match "
                f"printed Regular Pay (inflated by {delta}); downstream totals reconcile to the altered figure."
            )
        elif variant == "upstream_deduction_sum_mismatch":
            expl = (
                f"Upstream arithmetic mismatch in {rec.target_field}: individual deduction rows sum to "
                f"{delta} more than printed Total Deductions, inflating Net Pay to {rec.displayed_value}."
            )
        elif variant == "upstream_qty_x_unit_mismatch":
            row_idx = d.get("edited_row_index")
            row_note = f"row {row_idx + 1}" if isinstance(row_idx, int) else "a line item"
            expl = (
                f"Upstream arithmetic mismatch on {row_note} ({rec.target_field}): Qty * Unit Price "
                f"is off by {delta}, propagating into Subtotal and Amount Due ({rec.displayed_value})."
            )
        elif variant == "upstream_tax_rate_mismatch":
            rate = d.get("tax_rate", "stated rate")
            expl = (
                f"Upstream tax calculation mismatch in {rec.target_field}: printed Sales Tax exceeds "
                f"{rate} of taxable subtotal by {delta} (true total {rec.original_value}, displayed {rec.displayed_value})."
            )
        else:
            expl = (
                f"Arithmetic mismatch in {doc_label} {rec.target_field}: displayed {rec.displayed_value} "
                f"differs from computed {rec.original_value} (delta {delta})."
            )
        return ForgeryVerdict(
            verdict="tampered",
            confidence=0.96,
            tamper_type="arithmetic_mismatch",
            suspected_region=rec.target_field,
            explanation=expl,
        )

    if rec.tamper_type == "font_mismatch":
        orig_font = str(d.get("original_font", "document font"))
        mis_font = str(d.get("mismatch_font", "mismatched font"))
        shift = d.get("baseline_shift_px")
        size_d = d.get("font_size_delta_px")
        cue_parts = [f"{mis_font} instead of {orig_font}"]
        if size_d is not None and size_d != 0:
            cue_parts.append(f"size delta {size_d:+.1f}px")
        if shift is not None and shift != 0:
            cue_parts.append(f"baseline shift {shift:+.1f}px")
        cues = ", ".join(cue_parts)
        expl = (
            f"Typography mismatch in {doc_label} {rec.target_field}: {cues}. "
            "Arithmetic balances, indicating a text/font substitution."
        )
        return ForgeryVerdict(
            verdict="tampered",
            confidence=0.92,
            tamper_type="font_mismatch",
            suspected_region=rec.target_field,
            explanation=expl,
        )

    edited_fields = d.get("edited_fields")
    if isinstance(edited_fields, list) and len(edited_fields) > 1:
        region = ", ".join(str(f) for f in edited_fields[:4])
        if len(edited_fields) > 4:
            region += f" (+{len(edited_fields) - 4} more)"
    else:
        region = rec.target_field
    reconciled = bool(d.get("math_consistent", False))
    math_note = (
        "All visible totals were reconciled across edited fields, leaving visual/pixel cues."
        if reconciled
        else f"Displayed {rec.displayed_value} also differs from original {rec.original_value}."
    )

    if rec.tamper_type == "numeric_splice":
        expl = (
            f"Numeric splice detected in {doc_label} ({region}): localized patch seam, "
            f"tint/compression residual, and subtle alignment offset. {math_note}"
        )
        return ForgeryVerdict(
            verdict="tampered",
            confidence=0.94,
            tamper_type="numeric_splice",
            suspected_region=region,
            explanation=expl,
        )

    if rec.tamper_type == "ai_inpainting":
        expl = (
            f"AI inpainting artifacts detected in {doc_label} ({region}): localized glyph softening, "
            f"smooth background mottling, and faint reconstruction halo. {math_note}"
        )
        return ForgeryVerdict(
            verdict="tampered",
            confidence=0.93,
            tamper_type="ai_inpainting",
            suspected_region=region,
            explanation=expl,
        )

    raise ValueError(f"Unsupported tamper_type in metadata: {rec.tamper_type}")


class Stage2VLMDataset(Dataset):
    """Dataset yielding PIL images and compact ForgeryVerdict JSON targets (train/val only)."""

    def __init__(
        self,
        records: list[DocumentMetadata],
        data_dir: Path,
        *,
        augment: bool = False,
        aug_profile: str = "mild",
    ) -> None:
        if any(r.split == "test" for r in records):
            raise ValueError("Anti-leakage violation: test-split records cannot be used in Stage2VLMDataset.")
        if augment and any(r.split != "train" for r in records):
            raise ValueError("Train augmentations are only permitted on split='train' records.")

        self.records = list(records)
        self.data_dir = Path(data_dir)
        self.augment_transform = build_train_augmentations(aug_profile) if augment else None

    @classmethod
    def from_split(
        cls,
        data_dir: Path,
        split: str,
        *,
        limit: Optional[int] = None,
        augment: bool = False,
        aug_profile: str = "mild",
    ) -> "Stage2VLMDataset":
        if split not in ("train", "val"):
            raise ValueError(f"Stage2VLMDataset only allows split in ('train', 'val'), got '{split}'.")
        records = load_split_records(data_dir=data_dir, split=split, limit=limit)  # type: ignore[arg-type]
        return cls(records=records, data_dir=data_dir, augment=augment, aug_profile=aug_profile)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        img_path = self.data_dir / rec.image_path
        with Image.open(img_path) as im:
            img = im.convert("RGB")

        if self.augment_transform is not None:
            arr = np.asarray(img, dtype=np.uint8)
            arr = self.augment_transform(image=arr)["image"]
            img = Image.fromarray(arr, mode="RGB")

        target_json = build_target_verdict(rec).model_dump_json()
        return {
            "image": img,
            "target_json": target_json,
            "doc_id": rec.doc_id,
        }


def build_messages(
    image: Image.Image,
    assistant_text: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Build Qwen3-VL chat messages using the exact baseline forensic prompts."""
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": [{"type": "text", "text": FORENSIC_SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": FORENSIC_USER_PROMPT},
            ],
        },
    ]
    if assistant_text is not None:
        messages.append(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": assistant_text}],
            }
        )
    return messages


class Qwen3VLDataCollator:
    """Collator masking all system, user, image, and padding tokens with -100."""

    def __init__(self, processor: Any) -> None:
        self.processor = processor
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is None:
            raise ValueError("Processor must expose a .tokenizer attribute.")
        self.tokenizer = tokenizer
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        images: list[Image.Image] = []
        prompt_texts: list[str] = []
        full_texts: list[str] = []

        for feat in features:
            img = feat["image"]
            target_json = feat["target_json"]
            images.append(img)

            prompt_msgs = build_messages(img, assistant_text=None)
            full_msgs = build_messages(img, assistant_text=target_json)

            prompt_texts.append(
                self.processor.apply_chat_template(
                    prompt_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
            full_texts.append(
                self.processor.apply_chat_template(
                    full_msgs,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )

        batch = self.processor(
            text=full_texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )
        labels = batch["input_ids"].clone()
        pad_id = self.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100

        # Compute exact per-sample prompt length INCLUDING expanded vision tokens.
        for i, (prompt_text, img) in enumerate(zip(prompt_texts, images)):
            prompt_inputs = self.processor(
                text=[prompt_text],
                images=[img],
                padding=False,
                return_tensors="pt",
            )
            prompt_len = int(prompt_inputs["input_ids"].shape[1])
            seq_len = int(batch["input_ids"].shape[1])
            if prompt_len >= seq_len:
                raise RuntimeError(
                    f"Prompt length ({prompt_len}) >= full sequence length ({seq_len}); "
                    "cannot supervise assistant completion."
                )
            labels[i, :prompt_len] = -100
            if int((labels[i] != -100).sum().item()) <= 0:
                raise RuntimeError("No unmasked assistant tokens found after masking prompt.")

        batch["labels"] = labels
        return dict(batch)
