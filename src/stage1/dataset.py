"""PyTorch Dataset and 6-channel forensic preprocessing for Stage 1 triage."""

from __future__ import annotations

import hashlib
import io
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import albumentations as A
import cv2
import numpy as np
import torch
from dotenv import load_dotenv
from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoImageProcessor

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_gen.degrade import create_adversarial_copy
from src.schemas import DocumentMetadata, SplitType

DEFAULT_MODEL_NAME = "google/siglip2-base-patch16-512"
DEFAULT_EFFNET_SIZE: tuple[int, int] = (1024, 768)  # (H, W) preserving 3:4 document aspect ratio

SUBTYPE_LABELS: tuple[str, ...] = (
    "none",
    "arithmetic_mismatch",
    "font_mismatch",
    "numeric_splice",
    "ai_inpainting",
)
SUBTYPE_TO_ID: dict[str, int] = {label: idx for idx, label in enumerate(SUBTYPE_LABELS)}
ID_TO_SUBTYPE: dict[int, str] = {idx: label for idx, label in enumerate(SUBTYPE_LABELS)}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
SRM_HIGHPASS_KERNEL = (
    np.array(
        [
            [-1.0, 2.0, -1.0],
            [2.0, -4.0, 2.0],
            [-1.0, 2.0, -1.0],
        ],
        dtype=np.float32,
    )
    / 4.0
)


def resolve_data_dir(cli_dir: Optional[Path] = None) -> Path:
    load_dotenv(REPO_ROOT / ".env")
    if cli_dir is not None:
        return cli_dir.expanduser().resolve()
    env_dir = os.environ.get("DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return REPO_ROOT / "data"


def resolve_checkpoint_dir(cli_dir: Optional[Path] = None, default_subdir: str = "stage1_effnet_b3") -> Path:
    load_dotenv(REPO_ROOT / ".env")
    if cli_dir is not None:
        return cli_dir.expanduser().resolve()
    env_dir = os.environ.get("CHECKPOINT_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve() / default_subdir
    return REPO_ROOT / "checkpoints" / default_subdir


def load_image_processor(model_name: str = DEFAULT_MODEL_NAME) -> Any:
    """Load exact SigLIP 2 image processor used across train, calibrate, and serving."""
    return AutoImageProcessor.from_pretrained(model_name)


def _select_stratified_subset(records: list[DocumentMetadata], limit: int) -> list[DocumentMetadata]:
    if limit >= len(records):
        return records
    if limit <= 0:
        raise ValueError("limit must be positive.")

    buckets: dict[str, list[DocumentMetadata]] = defaultdict(list)
    for rec in sorted(records, key=lambda r: r.doc_id):
        buckets[rec.tamper_type].append(rec)

    ordered = [k for k in SUBTYPE_LABELS if k in buckets]
    selected: list[DocumentMetadata] = []
    idx = 0
    while len(selected) < limit:
        added = False
        for key in ordered:
            if len(selected) >= limit:
                break
            if idx < len(buckets[key]):
                selected.append(buckets[key][idx])
                added = True
        if not added:
            break
        idx += 1
    return sorted(selected, key=lambda r: r.doc_id)


def load_split_records(
    data_dir: Path,
    split: SplitType,
    limit: Optional[int] = None,
    exclude_subtypes: Optional[set[str]] = None,
) -> list[DocumentMetadata]:
    """Load records strictly belonging to a single split from data/metadata.jsonl."""
    meta_path = data_dir / "metadata.jsonl"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")

    records: list[DocumentMetadata] = []
    with meta_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = DocumentMetadata.model_validate_json(line)
            if rec.split != split:
                continue
            if exclude_subtypes and rec.tamper_type in exclude_subtypes:
                continue
            records.append(rec)

    if not records:
        raise ValueError(f"No records found for split='{split}' in {meta_path}")

    records.sort(key=lambda r: r.doc_id)
    if limit is not None:
        return _select_stratified_subset(records, limit)
    return records


def build_train_augmentations(profile: str = "mild") -> Optional[A.Compose]:
    """Forensic-safe train-only augmentations (NO horizontal flips, NO heavy crops)."""
    if profile == "none":
        return None
    if profile == "mild":
        return A.Compose(
            [
                A.ImageCompression(
                    quality_range=(70, 95),
                    p=0.35,
                ),
                A.GaussianBlur(
                    blur_limit=(3, 3),
                    sigma_limit=(0.15, 0.55),
                    p=0.20,
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=0.12,
                    contrast_limit=0.12,
                    p=0.35,
                ),
                A.Rotate(
                    limit=1.5,
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=(248, 248, 248),
                    p=0.35,
                ),
            ]
        )
    if profile == "standard":
        return A.Compose(
            [
                A.ImageCompression(
                    quality_range=(55, 95),
                    p=0.6,
                ),
                A.GaussianBlur(
                    blur_limit=(3, 5),
                    sigma_limit=(0.2, 1.0),
                    p=0.35,
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=0.12,
                    contrast_limit=0.12,
                    p=0.4,
                ),
                A.Rotate(
                    limit=2.0,
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=(248, 248, 248),
                    p=0.5,
                ),
            ]
        )
    raise ValueError(f"Unknown aug_profile '{profile}'. Choose from: mild, standard, none.")


def compute_forensic_6ch_tensor(
    img: Image.Image,
    target_hw: tuple[int, int] = DEFAULT_EFFNET_SIZE,
) -> torch.Tensor:
    """Build a (6, H, W) tensor combining RGB + ELA + SRM noise + edge sharpness residuals."""
    target_h, target_w = target_hw
    rgb_img = img.convert("RGB")
    if rgb_img.size != (target_w, target_h):
        rgb_img = rgb_img.resize((target_w, target_h), Image.Resampling.BICUBIC)

    rgb_u8 = np.asarray(rgb_img, dtype=np.uint8)
    rgb_f = (rgb_u8.astype(np.float32) / 255.0).transpose(2, 0, 1)
    rgb_norm = (rgb_f - IMAGENET_MEAN) / IMAGENET_STD

    # Channel 3: Error Level Analysis (JPEG Q=90 residual)
    buf = io.BytesIO()
    rgb_img.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    with Image.open(buf) as recomp_im:
        recomp_u8 = np.asarray(recomp_im.convert("RGB"), dtype=np.uint8)
    ela_gray = np.abs(rgb_u8.astype(np.float32) - recomp_u8.astype(np.float32)).mean(axis=2)
    ela_scaled = np.clip((ela_gray / 255.0) * 15.0, 0.0, 1.0)
    ela_norm = (ela_scaled - 0.5) / 0.5

    # Grayscale luminance for high-pass and edge-sharpness residuals
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Channel 4: SRM-style 3x3 high-pass noise residual
    srm = cv2.filter2D(gray, ddepth=cv2.CV_32F, kernel=SRM_HIGHPASS_KERNEL)
    srm_scaled = np.clip((np.abs(srm) / 255.0) * 6.0, 0.0, 1.0)
    srm_norm = (srm_scaled - 0.5) / 0.5

    # Channel 5: Local edge-sharpness residual (catches blur/inpainting/resampling softening)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy + 1e-8)
    mag_blur = cv2.GaussianBlur(mag, (5, 5), 1.0)
    sharp_res = np.abs(mag - mag_blur)
    sharp_scaled = np.clip(sharp_res / 100.0, 0.0, 1.0)
    sharp_norm = (sharp_scaled - 0.5) / 0.5

    stacked = np.concatenate(
        [
            rgb_norm,
            ela_norm[None, :, :],
            srm_norm[None, :, :],
            sharp_norm[None, :, :],
        ],
        axis=0,
    ).astype(np.float32)
    return torch.from_numpy(stacked)


def _deterministic_seed(doc_id: str, base_seed: int) -> int:
    digest = hashlib.blake2b(f"{base_seed}:{doc_id}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


class DocumentForgeryDataset(Dataset):
    """Dataset returning (pixel_values, binary_label, subtype_label, doc_id)."""

    def __init__(
        self,
        records: list[DocumentMetadata],
        data_dir: Path,
        processor: Any = None,
        *,
        backbone: str = "efficientnet_b3",
        image_size: tuple[int, int] = DEFAULT_EFFNET_SIZE,
        use_adversarial: bool = False,
        augment: bool = False,
        aug_profile: str = "mild",
        on_the_fly_degrade_seed: Optional[int] = None,
    ) -> None:
        if use_adversarial and any(r.split == "train" for r in records):
            raise ValueError(
                "Anti-leakage violation: adversarial images cannot be used in the train split."
            )
        if augment and any(r.split != "train" for r in records):
            raise ValueError(
                "Train augmentations should only be enabled for split='train' records."
            )
        if backbone == "siglip2" and processor is None:
            raise ValueError("processor is required when backbone='siglip2'.")

        self.records = list(records)
        self.data_dir = Path(data_dir)
        self.processor = processor
        self.backbone = backbone
        self.image_size = image_size
        self.use_adversarial = use_adversarial
        self.augment_transform = build_train_augmentations(aug_profile) if augment else None
        self.on_the_fly_degrade_seed = on_the_fly_degrade_seed

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        rec = self.records[idx]
        if self.use_adversarial:
            if not rec.adversarial_image_path:
                raise ValueError(f"Record {rec.doc_id} ({rec.split}) lacks adversarial_image_path.")
            img_path = self.data_dir / rec.adversarial_image_path
        else:
            img_path = self.data_dir / rec.image_path

        with Image.open(img_path) as im:
            img = im.convert("RGB")

        if self.on_the_fly_degrade_seed is not None and not self.use_adversarial:
            doc_seed = _deterministic_seed(rec.doc_id, self.on_the_fly_degrade_seed)
            py_rng = random.Random(doc_seed)
            np_rng = np.random.default_rng(doc_seed)
            img, _ = create_adversarial_copy(img, rng=py_rng, np_rng=np_rng)

        if self.augment_transform is not None:
            arr = np.asarray(img, dtype=np.uint8)
            arr = self.augment_transform(image=arr)["image"]
            img = Image.fromarray(arr, mode="RGB")

        if self.backbone == "efficientnet_b3":
            pixel_values = compute_forensic_6ch_tensor(img, target_hw=self.image_size)
        elif self.backbone == "siglip2":
            processed = self.processor(images=img, return_tensors="pt")
            pixel_values = processed["pixel_values"].squeeze(0)
        else:
            raise ValueError(f"Unsupported backbone: {self.backbone}")

        binary_label = torch.tensor(1.0 if rec.label == "tampered" else 0.0, dtype=torch.float32)
        subtype_label = torch.tensor(SUBTYPE_TO_ID[rec.tamper_type], dtype=torch.long)
        return pixel_values, binary_label, subtype_label, rec.doc_id
