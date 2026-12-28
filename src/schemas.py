"""Pydantic v2 schemas for document forgery detection outputs and metadata."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

TamperType = Literal[
    "none",
    "arithmetic_mismatch",
    "font_mismatch",
    "numeric_splice",
    "ai_inpainting",
]
VerdictType = Literal["authentic", "tampered"]
SplitType = Literal["train", "val", "test"]
DocType = Literal["paystub", "invoice"]
DifficultyType = Literal["none", "easy", "medium", "hard"]


class ForgeryVerdict(BaseModel):
    """Structured Stage 2 VLM verdict for a single financial document."""

    verdict: VerdictType = Field(
        ...,
        description="Overall classification: 'authentic' or 'tampered'.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model confidence score between 0.0 and 1.0 inclusive.",
    )
    tamper_type: TamperType = Field(
        ...,
        description="Detected manipulation category, or 'none' if authentic.",
    )
    suspected_region: str = Field(
        ...,
        description="Document field or visual region where tampering is suspected (or 'none').",
    )
    explanation: str = Field(
        ...,
        description="Concise human-readable justification citing arithmetic or visual evidence.",
    )


class BoundingBox(BaseModel):
    """Axis-aligned pixel bounding box in image coordinate space."""

    x: float = Field(..., ge=0.0, description="Left edge in pixels.")
    y: float = Field(..., ge=0.0, description="Top edge in pixels.")
    width: float = Field(..., gt=0.0, description="Box width in pixels.")
    height: float = Field(..., gt=0.0, description="Box height in pixels.")


class DocumentMetadata(BaseModel):
    """Single source-of-truth metadata record stored in data/metadata.jsonl."""

    doc_id: str = Field(..., description="Unique document identifier (e.g., doc_00001).")
    split: SplitType = Field(..., description="Dataset split: train, val, or test.")
    doc_type: DocType = Field(..., description="Template category: paystub or invoice.")
    image_path: str = Field(
        ...,
        description="Clean or tampered image path relative to DATA_DIR (e.g., raw/doc_00001.png).",
    )
    adversarial_image_path: Optional[str] = Field(
        default=None,
        description="Degraded test image path relative to DATA_DIR (only set for test split).",
    )
    label: VerdictType = Field(..., description="Ground-truth binary label.")
    tamper_type: TamperType = Field(..., description="Ground-truth manipulation category.")
    difficulty: DifficultyType = Field(
        default="none",
        description="Forgery difficulty tier ('none' for authentic, else easy/medium/hard).",
    )
    target_field: str = Field(
        ...,
        description="Primary financial field inspected/manipulated (e.g., net_pay, grand_total).",
    )
    target_bbox: BoundingBox = Field(
        ...,
        description="Pixel bounding box of the primary target financial field.",
    )
    tampered_bboxes: list[BoundingBox] = Field(
        default_factory=list,
        description="All tampered field bounding boxes (empty for authentic; >=1 for tampered, including multi-field edits).",
    )
    original_value: str = Field(
        ...,
        description="Formatted currency string of the mathematically true target value.",
    )
    displayed_value: str = Field(
        ...,
        description="Formatted currency string displayed in the rendered document.",
    )
    theme: str = Field(..., description="Visual theme identifier used for rendering.")
    font_family: str = Field(..., description="Primary font preset identifier used for rendering.")
    tamper_details: dict[str, Any] = Field(
        default_factory=dict,
        description="Structured forensic metadata describing applied tamper and degradation.",
    )
    seed: int = Field(..., description="Master generation seed used for this document.")
