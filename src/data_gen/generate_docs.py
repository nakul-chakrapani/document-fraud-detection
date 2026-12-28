"""Generate hardened synthetic financial documents (paystubs & commercial invoices).

Dataset design (40% authentic / 60% tampered, 50% paystub / 50% invoice):
- 40% none (authentic, with benign real-world clutter such as status stamps and discounts)
- 15% arithmetic_mismatch (easy final-total, medium subtle delta, hard upstream row/tax error)
- 15% font_mismatch (easy cross-category, medium lookalike, hard mid-table lookalike; math-exact)
- 15% numeric_splice (easy single-field; medium/hard math-consistent multi-field with feathered seams)
- 15% ai_inpainting (easy single-field; medium/hard math-consistent multi-field generative-fill artifacts)

Held-out adversarial copies (50% office_scan, 50% mobile_photo with uneven lighting/shadow)
are generated ONLY for split == "test". Horizontal flips are never applied.
"""

from __future__ import annotations

import argparse
import html
import io
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from dotenv import load_dotenv
from faker import Faker
from PIL import Image, ImageDraw, ImageFilter
from playwright.sync_api import Page, sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.schemas import (
    BoundingBox,
    DifficultyType,
    DocType,
    DocumentMetadata,
    SplitType,
    TamperType,
    VerdictType,
)

ClassType = Literal[
    "authentic",
    "arithmetic_mismatch",
    "font_mismatch",
    "numeric_splice",
    "ai_inpainting",
]

VIEWPORT_WIDTH = 900
VIEWPORT_HEIGHT = 1200

CLASS_WEIGHTS: tuple[tuple[ClassType, float], ...] = (
    ("authentic", 0.40),
    ("arithmetic_mismatch", 0.15),
    ("font_mismatch", 0.15),
    ("numeric_splice", 0.15),
    ("ai_inpainting", 0.15),
)
DIFFICULTY_WEIGHTS: tuple[tuple[DifficultyType, float], ...] = (
    ("easy", 0.30),
    ("medium", 0.35),
    ("hard", 0.35),
)
DOC_TYPES: tuple[DocType, ...] = ("paystub", "invoice")

FONT_PRESETS: dict[str, dict[str, str]] = {
    "helvetica_neue": {
        "css": '"Helvetica Neue", Helvetica, Arial, sans-serif',
        "category": "sans",
    },
    "roboto": {
        "css": '"Roboto", Arial, sans-serif',
        "category": "sans",
    },
    "avenir": {
        "css": '"Avenir Next", "Avenir", Arial, sans-serif',
        "category": "sans",
    },
    "georgia": {
        "css": 'Georgia, "Times New Roman", serif',
        "category": "serif",
    },
    "baskerville": {
        "css": 'Baskerville, "Times New Roman", serif',
        "category": "serif",
    },
    "courier": {
        "css": '"Courier New", Courier, monospace',
        "category": "mono",
    },
}

CROSS_CATEGORY_FONTS: dict[str, list[tuple[str, str]]] = {
    "sans": [
        ("times_new_roman", '"Times New Roman", Times, serif'),
        ("courier_new", '"Courier New", Courier, monospace'),
    ],
    "serif": [
        ("arial", "Arial, Helvetica, sans-serif"),
        ("courier_new", '"Courier New", Courier, monospace'),
    ],
    "mono": [
        ("arial", "Arial, Helvetica, sans-serif"),
        ("georgia", "Georgia, serif"),
    ],
}

LOOKALIKE_FONTS: dict[str, list[tuple[str, str]]] = {
    "helvetica_neue": [
        ("roboto", '"Roboto", Arial, sans-serif'),
        ("avenir", '"Avenir Next", "Avenir", sans-serif'),
    ],
    "roboto": [
        ("helvetica_neue", '"Helvetica Neue", Helvetica, sans-serif'),
        ("avenir", '"Avenir Next", "Avenir", sans-serif'),
    ],
    "avenir": [
        ("helvetica_neue", '"Helvetica Neue", Helvetica, sans-serif'),
        ("roboto", '"Roboto", Arial, sans-serif'),
    ],
    "georgia": [
        ("baskerville", 'Baskerville, "Times New Roman", serif'),
        ("times_new_roman", '"Times New Roman", Times, serif'),
    ],
    "baskerville": [
        ("georgia", 'Georgia, "Times New Roman", serif'),
        ("times_new_roman", '"Times New Roman", Times, serif'),
    ],
    "courier": [
        ("menlo", 'Menlo, Monaco, "Courier New", monospace'),
        ("andale_mono", '"Andale Mono", "Courier New", monospace'),
    ],
}

THEMES: dict[str, dict[str, str]] = {
    "corporate_navy": {
        "primary": "#1B365D",
        "accent": "#2E6DA4",
        "light_bg": "#F2F6FA",
        "zebra": "#F8FAFC",
        "border": "#CBD5E1",
        "text": "#1E293B",
        "muted": "#64748B",
        "header_text": "#FFFFFF",
        "header_style": "band",
        "badge_bg": "#E0ECF7",
    },
    "slate_minimal": {
        "primary": "#334155",
        "accent": "#0F766E",
        "light_bg": "#F1F5F9",
        "zebra": "#F8FAFC",
        "border": "#CBD5E1",
        "text": "#0F172A",
        "muted": "#475569",
        "header_text": "#0F172A",
        "header_style": "underline",
        "badge_bg": "#CCFBF1",
    },
    "emerald_ledger": {
        "primary": "#14532D",
        "accent": "#15803D",
        "light_bg": "#F0FDF4",
        "zebra": "#F7FCF9",
        "border": "#BBF7D0",
        "text": "#14261B",
        "muted": "#4B6353",
        "header_text": "#FFFFFF",
        "header_style": "band",
        "badge_bg": "#DCFCE7",
    },
    "burgundy_classic": {
        "primary": "#6B1D2F",
        "accent": "#9A344B",
        "light_bg": "#FBF3F5",
        "zebra": "#FCF8F9",
        "border": "#E5CDD3",
        "text": "#27171B",
        "muted": "#6E545B",
        "header_text": "#27171B",
        "header_style": "left_bar",
        "badge_bg": "#F5DFE5",
    },
    "charcoal_modern": {
        "primary": "#18181B",
        "accent": "#D97706",
        "light_bg": "#F4F4F5",
        "zebra": "#FAFAFA",
        "border": "#D4D4D8",
        "text": "#18181B",
        "muted": "#52525B",
        "header_text": "#FFFFFF",
        "header_style": "band",
        "badge_bg": "#FEF3C7",
    },
}

PAYSTUB_STAMPS = ("DIRECT DEPOSIT", "ELECTRONIC STATEMENT", "COPY", "CONFIDENTIAL")
INVOICE_STAMPS = ("PAID", "POSTED", "ELECTRONIC COPY", "NET TERMS")


@dataclass(frozen=True)
class DocSpec:
    doc_type: DocType
    tamper_class: ClassType
    difficulty: DifficultyType
    split: SplitType


@dataclass
class RenderPlan:
    html_doc: str
    target_field: str
    original_value: str
    displayed_value: str
    tamper_details: dict[str, Any]
    image_mutations: dict[str, str]
    primary_edit_id: Optional[str] = None


def q2(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def fmt_money(value: Decimal) -> str:
    return f"${q2(value):,.2f}"


def esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def allocate_counts(total: int, weights: list[tuple[Any, float]]) -> dict[Any, int]:
    """Largest-remainder deterministic integer allocation."""
    raw = {k: total * w for k, w in weights}
    counts = {k: int(v) for k, v in raw.items()}
    rem = total - sum(counts.values())
    for k in sorted(raw, key=lambda name: raw[name] - counts[name], reverse=True):
        if rem <= 0:
            break
        counts[k] += 1
        rem -= 1
    return counts


def build_hardened_specs(
    n_docs: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    rng: random.Random,
) -> list[DocSpec]:
    """Build 40/60 authentic/tampered, 50/50 doc-type, 30/35/35 difficulty stratified specs."""
    class_counts = allocate_counts(n_docs, list(CLASS_WEIGHTS))
    strata: dict[tuple[DocType, ClassType, DifficultyType], int] = defaultdict(int)

    doc_flip = 0
    for cls, cls_total in class_counts.items():
        # Split each class 50/50 across paystub and invoice, alternating odd remainders
        half = cls_total // 2
        if cls_total % 2 == 0:
            per_doc = {"paystub": half, "invoice": half}
        else:
            if doc_flip % 2 == 0:
                per_doc = {"paystub": half + 1, "invoice": half}
            else:
                per_doc = {"paystub": half, "invoice": half + 1}
            doc_flip += 1

        for doc_type in DOC_TYPES:
            sub_total = per_doc[doc_type]
            if sub_total <= 0:
                continue
            if cls == "authentic":
                strata[(doc_type, cls, "none")] += sub_total
            else:
                diff_counts = allocate_counts(sub_total, list(DIFFICULTY_WEIGHTS))
                for diff, d_count in diff_counts.items():
                    if d_count > 0:
                        strata[(doc_type, cls, diff)] += d_count

    split_targets = allocate_counts(
        n_docs,
        [("train", train_ratio), ("val", val_ratio), ("test", test_ratio)],
    )

    ordered_strata = sorted(strata.keys(), key=lambda key: (-strata[key], key[0], key[1], key[2]))
    stratum_splits = {key: {"train": 0, "val": 0, "test": 0} for key in ordered_strata}

    # Proportional largest-remainder allocation per split across strata so every split
    # preserves the exact 40/60 authentic/tampered, 50/50 doc-type, and 30/35/35 difficulty ratios.
    remaining_cap = {key: strata[key] for key in ordered_strata}
    for split_name, ratio in (("test", test_ratio), ("val", val_ratio)):
        needed = split_targets[split_name]
        raw_alloc = {key: strata[key] * ratio for key in ordered_strata}
        for key in ordered_strata:
            take = min(remaining_cap[key], int(raw_alloc[key]))
            stratum_splits[key][split_name] = take
            remaining_cap[key] -= take
            needed -= take
        if needed > 0:
            ranked = sorted(
                ordered_strata,
                key=lambda k: (raw_alloc[k] - int(raw_alloc[k]), remaining_cap[k]),
                reverse=True,
            )
            for key in ranked:
                if needed <= 0:
                    break
                if remaining_cap[key] > 0:
                    stratum_splits[key][split_name] += 1
                    remaining_cap[key] -= 1
                    needed -= 1

    for key in ordered_strata:
        stratum_splits[key]["train"] = remaining_cap[key]

    specs: list[DocSpec] = []
    for key in ordered_strata:
        doc_type, cls, diff = key
        for split_name in ("train", "val", "test"):
            for _ in range(stratum_splits[key][split_name]):
                specs.append(
                    DocSpec(
                        doc_type=doc_type,
                        tamper_class=cls,
                        difficulty=diff,
                        split=split_name,  # type: ignore[arg-type]
                    )
                )

    rng.shuffle(specs)
    return specs


def build_font_mismatch_style(
    font_key: str,
    theme: dict[str, str],
    difficulty: DifficultyType,
    is_dark_surface: bool,
    rng: random.Random,
) -> tuple[str, dict[str, Any]]:
    """Build inline CSS and metadata for easy/medium/hard font_mismatch edits."""
    category = FONT_PRESETS[font_key]["category"]
    if difficulty == "easy":
        mismatch_name, mismatch_css = rng.choice(CROSS_CATEGORY_FONTS[category])
        size_delta_px = rng.choice([-1.5, -1.2, 1.2, 1.5])
        baseline_shift_px = rng.choice([-1.0, -0.8, 0.8, 1.0])
        weight_override = None
        tracking = "0.02em"
        ink_color = (
            rng.choice(["#F8FAFC", "#EAEFF5", "#F6F3EC"])
            if is_dark_surface
            else rng.choice(["#090D16", "#232730", "#1E293B"])
        )
    elif difficulty == "medium":
        mismatch_name, mismatch_css = rng.choice(LOOKALIKE_FONTS[font_key])
        size_delta_px = rng.choice([-0.8, -0.5, 0.5, 0.8])
        baseline_shift_px = rng.choice([-0.6, -0.4, 0.4, 0.6])
        weight_override = rng.choice([600, 700])
        tracking = rng.choice(["0.015em", "-0.01em"])
        ink_color = (
            rng.choice(["#F1F5F9", "#F5F5F0"])
            if is_dark_surface
            else rng.choice(["#111827", "#1F2937"])
        )
    else:
        # Hard: subtle lookalike font swap inside an interior table row
        mismatch_name, mismatch_css = rng.choice(LOOKALIKE_FONTS[font_key])
        size_delta_px = rng.choice([-0.5, 0.0, 0.5])
        baseline_shift_px = rng.choice([-0.5, 0.5])
        weight_override = rng.choice([400, 500])
        tracking = rng.choice(["0.012em", "-0.008em"])
        ink_color = rng.choice(["#111827", "#26303D", "#1E293B"])

    weight_css = f"font-weight: {weight_override} !important; " if weight_override is not None else ""
    inline_css = (
        f"font-family: {mismatch_css} !important; "
        f"font-size: calc(var(--target-font-size) + {size_delta_px:+.1f}px) !important; "
        f"transform: translateY({baseline_shift_px:+.1f}px); "
        f"display: inline-block; "
        f"{weight_css}"
        f"color: {ink_color} !important; "
        f"letter-spacing: {tracking};"
    )
    details = {
        "original_font": font_key,
        "mismatch_font": mismatch_name,
        "font_size_delta_px": size_delta_px,
        "baseline_shift_px": baseline_shift_px,
        "weight_override": weight_override,
        "ink_color_override": ink_color,
    }
    return inline_css, details


def build_header_html(
    title_label: str,
    doc_number_label: str,
    doc_number: str,
    org_name: str,
    org_lines: list[str],
    theme: dict[str, str],
) -> str:
    style = theme["header_style"]
    org_meta_html = "<br>".join(esc(line) for line in org_lines)
    if style == "band":
        return f"""
        <div class="header header-band" style="background:{theme['primary']}; color:{theme['header_text']};">
          <div>
            <div class="org-name">{esc(org_name)}</div>
            <div class="org-meta" style="color:rgba(255,255,255,0.85);">{org_meta_html}</div>
          </div>
          <div class="header-right">
            <div class="doc-title">{esc(title_label)}</div>
            <div class="doc-num">{esc(doc_number_label)}: {esc(doc_number)}</div>
          </div>
        </div>
        """
    if style == "left_bar":
        return f"""
        <div class="header header-leftbar" style="border-left:6px solid {theme['primary']}; padding-left:18px;">
          <div>
            <div class="org-name" style="color:{theme['primary']};">{esc(org_name)}</div>
            <div class="org-meta" style="color:{theme['muted']};">{org_meta_html}</div>
          </div>
          <div class="header-right">
            <div class="doc-title" style="color:{theme['primary']};">{esc(title_label)}</div>
            <div class="doc-num" style="color:{theme['muted']};">{esc(doc_number_label)}: {esc(doc_number)}</div>
          </div>
        </div>
        """
    return f"""
    <div class="header header-underline" style="border-bottom:3px solid {theme['primary']}; padding-bottom:16px;">
      <div>
        <div class="org-name" style="color:{theme['primary']};">{esc(org_name)}</div>
        <div class="org-meta" style="color:{theme['muted']};">{org_meta_html}</div>
      </div>
      <div class="header-right">
        <div class="doc-title" style="color:{theme['accent']};">{esc(title_label)}</div>
        <div class="doc-num" style="color:{theme['muted']};">{esc(doc_number_label)}: {esc(doc_number)}</div>
      </div>
    </div>
    """


def build_watermark_html(stamp_text: Optional[str], rng: random.Random) -> str:
    if not stamp_text:
        return ""
    angle = rng.randint(-18, -10)
    top_pct = rng.randint(36, 56)
    left_pct = rng.randint(18, 42)
    color = rng.choice(["rgba(100, 116, 139, 0.08)", "rgba(15, 118, 110, 0.07)", "rgba(153, 27, 27, 0.065)"])
    return (
        f'<div class="watermark" style="top:{top_pct}%; left:{left_pct}%; '
        f'transform:rotate({angle}deg); color:{color}; border-color:{color};">'
        f"{esc(stamp_text)}</div>"
    )


def base_css(font_css: str, theme: dict[str, str]) -> str:
    return f"""
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{
      width: {VIEWPORT_WIDTH}px;
      min-height: {VIEWPORT_HEIGHT}px;
      background: #E9ECEF;
      font-family: {font_css};
      color: {theme['text']};
      font-size: 13px;
      line-height: 1.45;
      -webkit-font-smoothing: antialiased;
    }}
    .page {{
      position: relative;
      width: 820px;
      min-height: 1090px;
      margin: 36px auto;
      background: #FFFFFF;
      border: 1px solid {theme['border']};
      padding: 36px 40px 32px 40px;
      display: flex;
      flex-direction: column;
      box-shadow: 0 2px 10px rgba(15, 23, 42, 0.06);
      overflow: hidden;
    }}
    .watermark {{
      position: absolute;
      font-size: 46px;
      font-weight: 800;
      letter-spacing: 0.14em;
      border: 4px solid;
      border-radius: 6px;
      padding: 6px 18px;
      pointer-events: none;
      z-index: 0;
      white-space: nowrap;
      text-transform: uppercase;
    }}
    .page > *:not(.watermark) {{
      position: relative;
      z-index: 1;
    }}
    .header {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      margin-bottom: 22px;
    }}
    .header-band {{
      padding: 22px 26px;
      margin: -36px -40px 24px -40px;
    }}
    .org-name {{
      font-size: 21px;
      font-weight: 700;
      letter-spacing: -0.01em;
      margin-bottom: 4px;
    }}
    .org-meta {{ font-size: 11.5px; line-height: 1.5; }}
    .header-right {{ text-align: right; }}
    .doc-title {{
      font-size: 18px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      margin-bottom: 4px;
    }}
    .doc-num {{ font-size: 12px; font-weight: 500; }}
    .info-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      margin-bottom: 20px;
    }}
    .info-card {{
      background: {theme['light_bg']};
      border: 1px solid {theme['border']};
      border-radius: 4px;
      padding: 12px 15px;
    }}
    .card-label {{
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 0.09em;
      text-transform: uppercase;
      color: {theme['accent']};
      margin-bottom: 6px;
    }}
    .info-row {{
      display: flex;
      justify-content: space-between;
      gap: 10px;
      font-size: 12px;
      margin-bottom: 3px;
    }}
    .info-row span:first-child {{ color: {theme['muted']}; }}
    .info-row strong {{ font-weight: 600; color: {theme['text']}; text-align: right; }}
    .section-title {{
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: {theme['primary']};
      margin: 6px 0 6px 0;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-bottom: 14px;
    }}
    thead th {{
      background: {theme['light_bg']};
      color: {theme['primary']};
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      padding: 8px 10px;
      border-top: 1.5px solid {theme['primary']};
      border-bottom: 1.5px solid {theme['border']};
      text-align: left;
    }}
    tbody td {{
      --target-font-size: 12.2px;
      padding: 7.5px 10px;
      border-bottom: 1px solid {theme['border']};
      font-size: 12.2px;
    }}
    tbody tr:nth-child(even) td {{ background: {theme['zebra']}; }}
    .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
    tfoot td {{
      --target-font-size: 12.5px;
      padding: 8.5px 10px;
      font-weight: 700;
      font-size: 12.5px;
      border-top: 1.5px solid {theme['primary']};
      background: {theme['light_bg']};
    }}
    .summary-strip {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 12px;
      margin-top: 8px;
      margin-bottom: 18px;
    }}
    .metric-box {{
      border: 1px solid {theme['border']};
      border-radius: 4px;
      padding: 12px 14px;
      background: {theme['zebra']};
    }}
    .metric-label {{
      font-size: 10px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.07em;
      color: {theme['muted']};
      margin-bottom: 4px;
    }}
    .metric-value {{
      --target-font-size: 18px;
      font-size: 18px;
      font-weight: 700;
      font-variant-numeric: tabular-nums;
      color: {theme['text']};
    }}
    .target-box {{
      border: 1.5px solid {theme['primary']};
      background: {theme['primary'] if theme['header_style'] == 'band' else theme['badge_bg']};
      color: {theme['header_text'] if theme['header_style'] == 'band' else theme['primary']};
    }}
    .target-box .metric-label {{
      color: {'rgba(255,255,255,0.82)' if theme['header_style'] == 'band' else theme['primary']};
    }}
    .target-box .metric-value {{
      --target-font-size: 21px;
      font-size: 21px;
      color: {theme['header_text'] if theme['header_style'] == 'band' else theme['primary']};
    }}
    .totals-wrap {{
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      gap: 24px;
      margin-top: 8px;
      margin-bottom: 20px;
    }}
    .payment-notes {{
      flex: 1;
      font-size: 11.5px;
      color: {theme['muted']};
      background: {theme['zebra']};
      border: 1px solid {theme['border']};
      border-radius: 4px;
      padding: 12px 14px;
      line-height: 1.55;
    }}
    .totals-box {{
      width: 318px;
      border: 1px solid {theme['border']};
      border-radius: 4px;
      overflow: hidden;
    }}
    .totals-line {{
      --target-font-size: 12.5px;
      display: flex;
      justify-content: space-between;
      padding: 7.5px 14px;
      font-size: 12.5px;
      border-bottom: 1px solid {theme['border']};
      background: #FFFFFF;
    }}
    .totals-line span:first-child {{ color: {theme['muted']}; }}
    .totals-line strong {{ font-variant-numeric: tabular-nums; }}
    .totals-grand {{
      --target-font-size: 20px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 12px 14px;
      background: {theme['primary'] if theme['header_style'] == 'band' else theme['badge_bg']};
      color: {theme['header_text'] if theme['header_style'] == 'band' else theme['primary']};
      font-weight: 700;
      font-size: 14px;
    }}
    .totals-grand .grand-amount {{
      font-size: 20px;
      font-weight: 700;
    }}
    .editable-num {{
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
      display: inline-block;
      padding: 0 2px;
      border-radius: 2px;
    }}
    .footer {{
      margin-top: auto;
      padding-top: 14px;
      border-top: 1px solid {theme['border']};
      font-size: 10.5px;
      color: {theme['muted']};
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 24px;
    }}
    .deposit-box {{
      background: {theme['zebra']};
      border: 1px dashed {theme['border']};
      border-radius: 4px;
      padding: 10px 14px;
      font-size: 11.5px;
      color: {theme['muted']};
      display: flex;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 16px;
    }}
    """


def _span(
    text: str,
    *,
    is_target: bool = False,
    edit_id: Optional[str] = None,
    inline_css: str = "",
    extra_class: str = "",
) -> str:
    attrs = []
    if is_target:
        attrs.append('id="target-field"')
    if edit_id:
        attrs.append(f'data-edit-id="{esc(edit_id)}"')
    cls = "editable-num" + (f" {extra_class}" if extra_class else "")
    attrs.append(f'class="{cls}"')
    if inline_css:
        attrs.append(f'style="{esc(inline_css)}"')
    return f"<span {' '.join(attrs)}>{esc(text)}</span>"


def render_paystub(
    fake: Faker,
    rng: random.Random,
    theme: dict[str, str],
    font_key: str,
    tamper_class: ClassType,
    difficulty: DifficultyType,
) -> RenderPlan:
    employer_name = fake.company()
    employer_addr = f"{fake.street_address()}, {fake.city()}, {fake.state_abbr()} {fake.zipcode()}"
    ein = f"{rng.randint(10, 99)}-{rng.randint(1000000, 9999999)}"

    employee_name = fake.name()
    employee_id = f"EMP-{rng.randint(10000, 99999)}"
    ssn_masked = f"XXX-XX-{rng.randint(1000, 9999)}"
    department = rng.choice(["Engineering", "Operations", "Finance", "Product", "Sales", "Logistics"])
    pay_freq = rng.choice(["Bi-Weekly", "Semi-Monthly"])
    periods_ytd = rng.randint(4, 22)

    period_end = fake.date_between(start_date="-60d", end_date="-3d")
    period_days = 14 if pay_freq == "Bi-Weekly" else 15
    period_start = period_end.fromordinal(period_end.toordinal() - (period_days - 1))
    pay_date = period_end.fromordinal(period_end.toordinal() + rng.randint(2, 5))
    advice_no = f"ADV-{rng.randint(100000, 999999)}"

    # Benign clutter (same probability across all classes to prevent leakage)
    stamp = rng.choice(PAYSTUB_STAMPS) if rng.random() < 0.35 else None

    reg_hours = Decimal("80.00") if pay_freq == "Bi-Weekly" else Decimal("86.67")
    reg_rate = q2(Decimal(str(rng.uniform(28.0, 92.0))))
    reg_current = q2(reg_hours * reg_rate)

    include_ot = rng.random() < 0.55
    include_bonus = rng.random() < 0.65
    if tamper_class in ("numeric_splice", "ai_inpainting") and difficulty in ("medium", "hard"):
        include_bonus = True

    earnings_rows: list[dict[str, Any]] = [
        {"key": "regular", "desc": "Regular Pay", "hours": f"{reg_hours:.2f}", "rate": fmt_money(reg_rate), "current": reg_current}
    ]
    if include_ot:
        ot_hours = q2(Decimal(str(rng.uniform(3.0, 12.0))))
        ot_rate = q2(reg_rate * Decimal("1.5"))
        earnings_rows.append(
            {"key": "overtime", "desc": "Overtime (1.5x)", "hours": f"{ot_hours:.2f}", "rate": fmt_money(ot_rate), "current": q2(ot_hours * ot_rate)}
        )
    if include_bonus:
        bonus_label = rng.choice(["Performance Bonus", "Quarterly Commission", "Spot Award"])
        bonus_amt = q2(Decimal(str(rng.choice([250, 400, 550, 750, 1000, 1250]))))
        earnings_rows.append(
            {"key": "bonus", "desc": bonus_label, "hours": "—", "rate": "—", "current": bonus_amt}
        )

    gross_pay = q2(sum((r["current"] for r in earnings_rows), Decimal("0.00")))

    fed_tax = q2(gross_pay * Decimal(str(round(rng.uniform(0.11, 0.16), 3))))
    state_tax = q2(gross_pay * Decimal(str(round(rng.uniform(0.03, 0.06), 3))))
    ss_tax = q2(gross_pay * Decimal("0.062"))
    med_tax = q2(gross_pay * Decimal("0.0145"))
    health_ins = q2(Decimal(str(rng.choice([95.00, 128.50, 165.00, 210.00]))))
    retire_401k = q2(gross_pay * Decimal(str(rng.choice([0.04, 0.05, 0.06]))))

    deduction_rows: list[dict[str, Any]] = [
        {"key": "fed_tax", "desc": "Federal Income Tax", "cat": "Tax", "current": fed_tax},
        {"key": "state_tax", "desc": "State Income Tax", "cat": "Tax", "current": state_tax},
        {"key": "ss_tax", "desc": "Social Security (6.20%)", "cat": "FICA", "current": ss_tax},
        {"key": "med_tax", "desc": "Medicare (1.45%)", "cat": "FICA", "current": med_tax},
        {"key": "health", "desc": "Medical / Dental Plan", "cat": "Pre-Tax", "current": health_ins},
        {"key": "401k", "desc": "401(k) Contribution", "cat": "Pre-Tax", "current": retire_401k},
    ]
    if rng.random() < 0.45:
        deduction_rows.append(
            {"key": "disability", "desc": "Short-Term Disability", "cat": "Post-Tax", "current": q2(Decimal(str(rng.choice([18.50, 24.00, 31.25]))))}
        )

    total_deductions = q2(sum((r["current"] for r in deduction_rows), Decimal("0.00")))
    true_net_pay = q2(gross_pay - total_deductions)

    ytd_gross = q2(gross_pay * periods_ytd)
    ytd_deductions = q2(total_deductions * periods_ytd)
    ytd_net = q2(true_net_pay * periods_ytd)

    original_net_str = fmt_money(true_net_pay)
    displayed_net_str = original_net_str
    displayed_gross_pay = gross_pay
    displayed_ytd_gross = ytd_gross
    displayed_total_ded = total_deductions
    displayed_ytd_ded = ytd_deductions
    displayed_ytd_net = ytd_net

    target_field = "net_pay"
    target_key = "net_pay"
    target_inline_css = ""
    image_mutations: dict[str, str] = {}
    primary_edit_id: Optional[str] = None
    is_dark_net = theme["header_style"] == "band"

    tamper_details: dict[str, Any] = {
        "gross_pay": fmt_money(gross_pay),
        "total_deductions": fmt_money(total_deductions),
        "periods_ytd": periods_ytd,
        "watermark": stamp,
        "math_consistent": True,
    }

    if tamper_class == "arithmetic_mismatch":
        tamper_details["math_consistent"] = False
        if difficulty == "easy":
            factor = Decimal(str(round(rng.uniform(1.15, 1.50), 4)))
            forged = q2(true_net_pay * factor)
            displayed_net_str = fmt_money(forged)
            tamper_details["variant"] = "final_total_inflation"
            tamper_details["delta"] = fmt_money(forged - true_net_pay)
        elif difficulty == "medium":
            delta = q2(Decimal(str(rng.randint(55, 275))))
            forged = q2(true_net_pay + delta)
            displayed_net_str = fmt_money(forged)
            tamper_details["variant"] = "subtle_final_total_delta"
            tamper_details["delta"] = fmt_money(delta)
        else:
            # Hard: upstream discrepancy while bottom strip (Gross - Deductions = Net) still balances
            if rng.random() < 0.5:
                delta = q2(Decimal(str(rng.randint(120, 420))))
                earnings_rows[0]["current"] = q2(reg_current + delta)
                displayed_gross_pay = q2(gross_pay + delta)
                displayed_ytd_gross = q2(displayed_gross_pay * periods_ytd)
                displayed_net_str = fmt_money(displayed_gross_pay - total_deductions)
                displayed_ytd_net = q2((displayed_gross_pay - total_deductions) * periods_ytd)
                target_field = "regular_pay_current"
                target_key = "regular_current"
                tamper_details["variant"] = "upstream_hours_x_rate_mismatch"
                tamper_details["delta"] = fmt_money(delta)
            else:
                delta = q2(Decimal(str(rng.randint(110, 340))))
                delta = min(delta, q2(total_deductions * Decimal("0.45")))
                displayed_total_ded = q2(total_deductions - delta)
                displayed_ytd_ded = q2(displayed_total_ded * periods_ytd)
                displayed_net_str = fmt_money(gross_pay - displayed_total_ded)
                displayed_ytd_net = q2((gross_pay - displayed_total_ded) * periods_ytd)
                target_field = "total_deductions"
                target_key = "total_deductions"
                tamper_details["variant"] = "upstream_deduction_sum_mismatch"
                tamper_details["delta"] = fmt_money(delta)

    elif tamper_class == "font_mismatch":
        if difficulty in ("easy", "medium"):
            target_inline_css, f_info = build_font_mismatch_style(font_key, theme, difficulty, is_dark_net, rng)
            tamper_details.update(f_info)
        else:
            # Hard: interior table cell lookalike swap, all math 100% exact
            target_inline_css, f_info = build_font_mismatch_style(font_key, theme, difficulty, False, rng)
            if rng.random() < 0.5:
                target_field = "regular_pay_current"
                target_key = "regular_current"
            else:
                target_field = "fed_tax_current"
                target_key = "fed_tax_current"
            tamper_details.update(f_info)
            tamper_details["variant"] = f"interior_{target_field}"

    elif tamper_class in ("numeric_splice", "ai_inpainting"):
        if difficulty == "easy":
            delta = q2(Decimal(str(rng.choice([500, 800, 1000, 1500, 2000]))))
            forged_net = q2(true_net_pay + delta)
            image_mutations = {"net_pay": fmt_money(forged_net)}
            primary_edit_id = "net_pay"
            displayed_net_str = fmt_money(forged_net)
            tamper_details["math_consistent"] = False
            tamper_details["delta"] = fmt_money(delta)
            tamper_details["edited_fields"] = ["net_pay"]
        else:
            # Medium & hard: fully math-consistent multi-field edit via flat-dollar Bonus row
            delta = q2(Decimal(str(rng.choice([450, 600, 750, 900, 1200, 1500]))))
            bonus_row = next(r for r in earnings_rows if r["key"] == "bonus")
            new_bonus = q2(bonus_row["current"] + delta)
            new_gross = q2(gross_pay + delta)
            new_net = q2(true_net_pay + delta)
            image_mutations = {
                "bonus_current": fmt_money(new_bonus),
                "bonus_ytd": fmt_money(q2(new_bonus * periods_ytd)),
                "gross_footer": fmt_money(new_gross),
                "gross_ytd": fmt_money(q2(new_gross * periods_ytd)),
                "gross_card": fmt_money(new_gross),
                "net_pay": fmt_money(new_net),
                "ytd_net": fmt_money(q2(new_net * periods_ytd)),
            }
            primary_edit_id = "net_pay"
            displayed_net_str = fmt_money(new_net)
            tamper_details["math_consistent"] = True
            tamper_details["delta"] = fmt_money(delta)
            tamper_details["edited_fields"] = list(image_mutations.keys())

    # Build earnings rows HTML
    earnings_html_parts = []
    for row in earnings_rows:
        cur_val = row["current"]
        ytd_val = q2(cur_val * periods_ytd)
        # Keep YTD exact for hard upstream regular_pay_current mismatch too
        if row["key"] == "regular":
            cur_html = _span(
                fmt_money(cur_val),
                is_target=(target_key == "regular_current"),
                inline_css=target_inline_css if target_key == "regular_current" else "",
            )
            ytd_html = esc(fmt_money(ytd_val))
        elif row["key"] == "bonus":
            cur_html = _span(fmt_money(cur_val), edit_id="bonus_current")
            ytd_html = _span(fmt_money(ytd_val), edit_id="bonus_ytd")
        else:
            cur_html = esc(fmt_money(cur_val))
            ytd_html = esc(fmt_money(ytd_val))

        earnings_html_parts.append(
            f"<tr><td>{esc(row['desc'])}</td><td class='num'>{esc(row['hours'])}</td>"
            f"<td class='num'>{esc(row['rate'])}</td><td class='num'>{cur_html}</td>"
            f"<td class='num'>{ytd_html}</td></tr>"
        )

    deductions_html_parts = []
    for row in deduction_rows:
        cur_val = row["current"]
        ytd_val = q2(cur_val * periods_ytd)
        if row["key"] == "fed_tax":
            cur_html = _span(
                fmt_money(cur_val),
                is_target=(target_key == "fed_tax_current"),
                inline_css=target_inline_css if target_key == "fed_tax_current" else "",
            )
        else:
            cur_html = esc(fmt_money(cur_val))
        deductions_html_parts.append(
            f"<tr><td>{esc(row['desc'])}</td><td>{esc(row['cat'])}</td>"
            f"<td class='num'>{cur_html}</td><td class='num'>{fmt_money(ytd_val)}</td></tr>"
        )

    net_dom_text = original_net_str if image_mutations else displayed_net_str
    net_html = _span(
        net_dom_text,
        is_target=(target_key == "net_pay"),
        edit_id="net_pay" if "net_pay" in image_mutations else None,
        inline_css=target_inline_css if target_key == "net_pay" else "",
    )
    gross_footer_html = _span(fmt_money(displayed_gross_pay), edit_id="gross_footer")
    gross_ytd_html = _span(fmt_money(displayed_ytd_gross), edit_id="gross_ytd")
    gross_card_html = _span(fmt_money(displayed_gross_pay), edit_id="gross_card")
    ytd_net_html = _span(fmt_money(displayed_ytd_net), edit_id="ytd_net")
    total_ded_footer_html = _span(fmt_money(displayed_total_ded), is_target=(target_key == "total_deductions"))

    header_html = build_header_html(
        title_label="Earnings Statement",
        doc_number_label="Advice No",
        doc_number=advice_no,
        org_name=employer_name,
        org_lines=[employer_addr, f"Federal EIN: {ein}  |  Payroll Dept."],
        theme=theme,
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <style>{base_css(FONT_PRESETS[font_key]['css'], theme)}</style>
</head>
<body>
  <div class="page">
    {build_watermark_html(stamp, rng)}
    {header_html}

    <div class="info-grid">
      <div class="info-card">
        <div class="card-label">Employee Information</div>
        <div class="info-row"><span>Name</span><strong>{esc(employee_name)}</strong></div>
        <div class="info-row"><span>Employee ID</span><strong>{esc(employee_id)}</strong></div>
        <div class="info-row"><span>SSN</span><strong>{esc(ssn_masked)}</strong></div>
        <div class="info-row"><span>Department</span><strong>{esc(department)}</strong></div>
      </div>
      <div class="info-card">
        <div class="card-label">Pay Period Summary</div>
        <div class="info-row"><span>Pay Period</span><strong>{period_start.isoformat()} to {period_end.isoformat()}</strong></div>
        <div class="info-row"><span>Pay Date</span><strong>{pay_date.isoformat()}</strong></div>
        <div class="info-row"><span>Frequency</span><strong>{esc(pay_freq)}</strong></div>
        <div class="info-row"><span>Filing Status</span><strong>Single / 1 Allowance</strong></div>
      </div>
    </div>

    <div class="section-title">Earnings</div>
    <table>
      <thead>
        <tr>
          <th>Description</th>
          <th class="num">Hours</th>
          <th class="num">Rate</th>
          <th class="num">Current</th>
          <th class="num">YTD</th>
        </tr>
      </thead>
      <tbody>
        {''.join(earnings_html_parts)}
      </tbody>
      <tfoot>
        <tr>
          <td colspan="3">Gross Pay</td>
          <td class="num">{gross_footer_html}</td>
          <td class="num">{gross_ytd_html}</td>
        </tr>
      </tfoot>
    </table>

    <div class="section-title">Taxes &amp; Deductions</div>
    <table>
      <thead>
        <tr>
          <th>Description</th>
          <th>Category</th>
          <th class="num">Current</th>
          <th class="num">YTD</th>
        </tr>
      </thead>
      <tbody>
        {''.join(deductions_html_parts)}
      </tbody>
      <tfoot>
        <tr>
          <td colspan="2">Total Deductions</td>
          <td class="num">{total_ded_footer_html}</td>
          <td class="num">{fmt_money(displayed_ytd_ded)}</td>
        </tr>
      </tfoot>
    </table>

    <div class="summary-strip">
      <div class="metric-box">
        <div class="metric-label">Gross Pay</div>
        <div class="metric-value">{gross_card_html}</div>
      </div>
      <div class="metric-box">
        <div class="metric-label">Total Deductions</div>
        <div class="metric-value">{fmt_money(displayed_total_ded)}</div>
      </div>
      <div class="metric-box target-box">
        <div class="metric-label">Net Pay</div>
        <div class="metric-value">{net_html}</div>
      </div>
    </div>

    <div class="deposit-box">
      <span><strong>Direct Deposit:</strong> Checking ****{rng.randint(1000, 9999)}</span>
      <span><strong>Routing:</strong> ******{rng.randint(100, 999)}</span>
      <span><strong>YTD Net Pay:</strong> {ytd_net_html}</span>
    </div>

    <div class="footer">
      <span>Non-negotiable earnings statement. Retain for your tax records.</span>
      <span>Generated by Automated Payroll System &bull; Ref {esc(advice_no)}</span>
    </div>
  </div>
</body>
</html>
"""
    return RenderPlan(
        html_doc=html_doc,
        target_field=target_field,
        original_value=original_net_str,
        displayed_value=displayed_net_str,
        tamper_details=tamper_details,
        image_mutations=image_mutations,
        primary_edit_id=primary_edit_id,
    )


def render_invoice(
    fake: Faker,
    rng: random.Random,
    theme: dict[str, str],
    font_key: str,
    tamper_class: ClassType,
    difficulty: DifficultyType,
) -> RenderPlan:
    vendor_name = fake.company()
    vendor_addr = f"{fake.street_address()}, {fake.city()}, {fake.state_abbr()} {fake.zipcode()}"
    vendor_email = f"billing@{fake.domain_name()}"
    vendor_phone = fake.phone_number()
    tax_id = f"{rng.randint(10, 99)}-{rng.randint(1000000, 9999999)}"

    client_name = fake.company()
    client_attn = fake.name()
    client_addr = f"{fake.street_address()}, {fake.city()}, {fake.state_abbr()} {fake.zipcode()}"

    issue_date = fake.date_between(start_date="-75d", end_date="-5d")
    net_terms = rng.choice([15, 30, 45])
    due_date = issue_date.fromordinal(issue_date.toordinal() + net_terms)
    invoice_no = f"INV-{issue_date.year}-{rng.randint(1000, 9999)}"
    po_no = f"PO-{rng.randint(20000, 99999)}"

    stamp = rng.choice(INVOICE_STAMPS) if rng.random() < 0.35 else None

    service_catalog = [
        "Cloud Infrastructure Hosting",
        "API Gateway Usage Tier",
        "Data Pipeline Engineering",
        "Security Compliance Audit",
        "Managed Database Cluster",
        "Enterprise Support Retainer",
        "Custom Integration Services",
        "Analytics Dashboard License",
        "Network Bandwidth Allocation",
        "Disaster Recovery Replication",
        "QA Automation Consulting",
        "Hardware Maintenance Plan",
    ]
    n_items = rng.randint(3, 7)
    chosen_services = rng.sample(service_catalog, k=n_items)

    line_items: list[dict[str, Any]] = []
    for svc in chosen_services:
        qty = Decimal("1") if rng.random() < 0.25 else Decimal(str(rng.randint(2, 18)))
        unit_price = q2(Decimal(str(rng.uniform(85.0, 950.0))))
        line_items.append(
            {"desc": svc, "qty": qty, "unit_price": unit_price, "amount": q2(qty * unit_price)}
        )

    # Ensure at least one Qty=1 item for clean multi-field reconciled edits (without leaking class)
    edit_item_idx = rng.randint(0, n_items - 1)
    if tamper_class in ("numeric_splice", "ai_inpainting") and difficulty in ("medium", "hard"):
        line_items[edit_item_idx]["qty"] = Decimal("1")
        line_items[edit_item_idx]["amount"] = line_items[edit_item_idx]["unit_price"]

    subtotal = q2(sum((it["amount"] for it in line_items), Decimal("0.00")))
    has_discount = rng.random() < 0.30
    discount_rate = Decimal(str(rng.choice([0.05, 0.08, 0.10]))) if has_discount else Decimal("0.00")
    discount_amount = q2(subtotal * discount_rate) if has_discount else Decimal("0.00")
    taxable_base = q2(subtotal - discount_amount)
    tax_rate = Decimal(str(rng.choice([0.05, 0.0625, 0.0725, 0.08, 0.0875, 0.095])))
    tax_pct_str = f"{(tax_rate * 100).normalize():f}%"
    tax_amount = q2(taxable_base * tax_rate)
    shipping = q2(Decimal(str(rng.choice([0, 0, 45, 75, 120, 185]))))
    true_grand_total = q2(taxable_base + tax_amount + shipping)

    original_total_str = fmt_money(true_grand_total)
    displayed_total_str = original_total_str
    displayed_subtotal = subtotal
    displayed_tax = tax_amount

    target_field = "grand_total"
    target_key = "grand_total"
    mid_item_idx = n_items // 2
    target_inline_css = ""
    image_mutations: dict[str, str] = {}
    primary_edit_id: Optional[str] = None
    is_dark_total = theme["header_style"] == "band"

    tamper_details: dict[str, Any] = {
        "subtotal": fmt_money(subtotal),
        "discount": fmt_money(discount_amount),
        "tax_rate": tax_pct_str,
        "tax_amount": fmt_money(tax_amount),
        "shipping": fmt_money(shipping),
        "watermark": stamp,
        "math_consistent": True,
    }

    if tamper_class == "arithmetic_mismatch":
        tamper_details["math_consistent"] = False
        if difficulty == "easy":
            factor = Decimal(str(round(rng.uniform(1.15, 1.50), 4)))
            forged = q2(true_grand_total * factor)
            displayed_total_str = fmt_money(forged)
            tamper_details["variant"] = "final_total_inflation"
            tamper_details["delta"] = fmt_money(forged - true_grand_total)
        elif difficulty == "medium":
            delta = q2(Decimal(str(rng.randint(60, 290))))
            forged = q2(true_grand_total + delta)
            displayed_total_str = fmt_money(forged)
            tamper_details["variant"] = "subtle_final_total_delta"
            tamper_details["delta"] = fmt_money(delta)
        else:
            # Hard: upstream discrepancy while bottom summary still balances
            if rng.random() < 0.5:
                delta = q2(Decimal(str(rng.randint(150, 580))))
                line_items[mid_item_idx]["amount"] = q2(line_items[mid_item_idx]["amount"] + delta)
                displayed_subtotal = q2(subtotal + delta)
                taxable_new = q2(displayed_subtotal - discount_amount)
                displayed_tax = q2(taxable_new * tax_rate)
                displayed_total_str = fmt_money(taxable_new + displayed_tax + shipping)
                target_field = "line_item_amount"
                target_key = f"item_amount_{mid_item_idx}"
                tamper_details["variant"] = "upstream_qty_x_unit_mismatch"
                tamper_details["delta"] = fmt_money(delta)
                tamper_details["edited_row_index"] = mid_item_idx
            else:
                delta = q2(Decimal(str(rng.randint(95, 340))))
                displayed_tax = q2(tax_amount + delta)
                displayed_total_str = fmt_money(taxable_base + displayed_tax + shipping)
                target_field = "sales_tax_amount"
                target_key = "sales_tax_amount"
                tamper_details["variant"] = "upstream_tax_rate_mismatch"
                tamper_details["delta"] = fmt_money(delta)

    elif tamper_class == "font_mismatch":
        if difficulty in ("easy", "medium"):
            target_inline_css, f_info = build_font_mismatch_style(font_key, theme, difficulty, is_dark_total, rng)
            tamper_details.update(f_info)
        else:
            target_inline_css, f_info = build_font_mismatch_style(font_key, theme, difficulty, False, rng)
            if rng.random() < 0.5:
                target_field = "line_item_amount"
                target_key = f"item_amount_{mid_item_idx}"
            else:
                target_field = "subtotal"
                target_key = "subtotal"
            tamper_details.update(f_info)
            tamper_details["variant"] = f"interior_{target_field}"

    elif tamper_class in ("numeric_splice", "ai_inpainting"):
        if difficulty == "easy":
            delta = q2(Decimal(str(rng.choice([600, 1000, 1500, 2200, 3000]))))
            forged_total = q2(true_grand_total + delta)
            image_mutations = {"grand_total": fmt_money(forged_total)}
            primary_edit_id = "grand_total"
            displayed_total_str = fmt_money(forged_total)
            tamper_details["math_consistent"] = False
            tamper_details["delta"] = fmt_money(delta)
            tamper_details["edited_fields"] = ["grand_total"]
        else:
            # Medium & hard: fully math-consistent multi-field edit across item + subtotal + discount + tax + total
            delta = q2(Decimal(str(rng.choice([500, 800, 1000, 1250, 1800, 2500]))))
            new_unit = q2(line_items[edit_item_idx]["unit_price"] + delta)
            new_subtotal = q2(subtotal + delta)
            new_discount = q2(new_subtotal * discount_rate) if has_discount else Decimal("0.00")
            new_taxable = q2(new_subtotal - new_discount)
            new_tax = q2(new_taxable * tax_rate)
            new_total = q2(new_taxable + new_tax + shipping)

            image_mutations = {
                "edit_unit_price": fmt_money(new_unit),
                "edit_line_amount": fmt_money(new_unit),
                "subtotal": fmt_money(new_subtotal),
                "sales_tax": fmt_money(new_tax),
                "grand_total": fmt_money(new_total),
            }
            if has_discount:
                image_mutations["discount"] = f"-{fmt_money(new_discount)}"
            primary_edit_id = "grand_total"
            displayed_total_str = fmt_money(new_total)
            tamper_details["math_consistent"] = True
            tamper_details["delta"] = fmt_money(delta)
            tamper_details["edited_row_index"] = edit_item_idx
            tamper_details["edited_fields"] = list(image_mutations.keys())

    items_html_parts = []
    for i, it in enumerate(line_items):
        is_multi_row = bool(image_mutations) and difficulty in ("medium", "hard") and i == edit_item_idx
        unit_html = _span(fmt_money(it["unit_price"]), edit_id="edit_unit_price") if is_multi_row else esc(fmt_money(it["unit_price"]))
        amt_target = target_key == f"item_amount_{i}"
        amt_html = _span(
            fmt_money(it["amount"]),
            is_target=amt_target,
            edit_id="edit_line_amount" if is_multi_row else None,
            inline_css=target_inline_css if amt_target else "",
        )
        items_html_parts.append(
            f"<tr><td>{esc(it['desc'])}</td><td class='num'>{it['qty']:.0f}</td>"
            f"<td class='num'>{unit_html}</td><td class='num'>{amt_html}</td></tr>"
        )

    subtotal_html = _span(
        fmt_money(displayed_subtotal),
        is_target=(target_key == "subtotal"),
        edit_id="subtotal" if "subtotal" in image_mutations else None,
        inline_css=target_inline_css if target_key == "subtotal" else "",
    )
    discount_row = (
        f'<div class="totals-line"><span>Volume Discount</span>'
        f'<strong>{_span(f"-{fmt_money(discount_amount)}", edit_id="discount" if "discount" in image_mutations else None)}</strong></div>'
        if has_discount
        else ""
    )
    tax_html = _span(
        fmt_money(displayed_tax),
        is_target=(target_key == "sales_tax_amount"),
        edit_id="sales_tax" if "sales_tax" in image_mutations else None,
    )
    shipping_row = (
        f'<div class="totals-line"><span>Shipping &amp; Handling</span><strong>{fmt_money(shipping)}</strong></div>'
        if shipping > Decimal("0.00")
        else ""
    )

    grand_dom_text = original_total_str if image_mutations else displayed_total_str
    grand_html = _span(
        grand_dom_text,
        is_target=(target_key == "grand_total"),
        edit_id="grand_total" if "grand_total" in image_mutations else None,
        inline_css=target_inline_css if target_key == "grand_total" else "",
        extra_class="grand-amount",
    )

    header_html = build_header_html(
        title_label="Commercial Invoice",
        doc_number_label="Invoice No",
        doc_number=invoice_no,
        org_name=vendor_name,
        org_lines=[vendor_addr, f"{vendor_email}  |  {vendor_phone}", f"Tax ID: {tax_id}"],
        theme=theme,
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <style>{base_css(FONT_PRESETS[font_key]['css'], theme)}</style>
</head>
<body>
  <div class="page">
    {build_watermark_html(stamp, rng)}
    {header_html}

    <div class="info-grid">
      <div class="info-card">
        <div class="card-label">Bill To</div>
        <div class="info-row"><span>Company</span><strong>{esc(client_name)}</strong></div>
        <div class="info-row"><span>Attention</span><strong>{esc(client_attn)}</strong></div>
        <div class="info-row"><span>Address</span><strong>{esc(client_addr)}</strong></div>
      </div>
      <div class="info-card">
        <div class="card-label">Invoice Details</div>
        <div class="info-row"><span>Issue Date</span><strong>{issue_date.isoformat()}</strong></div>
        <div class="info-row"><span>Due Date</span><strong>{due_date.isoformat()}</strong></div>
        <div class="info-row"><span>Terms</span><strong>Net {net_terms}</strong></div>
        <div class="info-row"><span>PO Number</span><strong>{esc(po_no)}</strong></div>
      </div>
    </div>

    <div class="section-title">Line Items</div>
    <table>
      <thead>
        <tr>
          <th style="width:52%;">Description</th>
          <th class="num" style="width:12%;">Qty</th>
          <th class="num" style="width:18%;">Unit Price</th>
          <th class="num" style="width:18%;">Amount</th>
        </tr>
      </thead>
      <tbody>
        {''.join(items_html_parts)}
      </tbody>
    </table>

    <div class="totals-wrap">
      <div class="payment-notes">
        <div class="card-label">Payment Instructions</div>
        <strong>ACH / Wire Transfer</strong><br>
        Bank: First National Commercial Bank<br>
        Account Name: {esc(vendor_name)}<br>
        Account No.: {rng.randint(100000000, 999999999)} &nbsp;|&nbsp; Routing: {rng.randint(100000000, 999999999)}<br>
        Please reference <strong>{esc(invoice_no)}</strong> on remittance advice.
      </div>
      <div class="totals-box">
        <div class="totals-line"><span>Subtotal</span><strong>{subtotal_html}</strong></div>
        {discount_row}
        <div class="totals-line"><span>Sales Tax ({esc(tax_pct_str)})</span><strong>{tax_html}</strong></div>
        {shipping_row}
        <div class="totals-grand">
          <span>Amount Due</span>
          {grand_html}
        </div>
      </div>
    </div>

    <div class="footer">
      <span>Thank you for your business. Late balances may incur a 1.5% monthly service fee.</span>
      <span>{esc(vendor_name)} &bull; {esc(invoice_no)}</span>
    </div>
  </div>
</body>
</html>
"""
    return RenderPlan(
        html_doc=html_doc,
        target_field=target_field,
        original_value=original_total_str,
        displayed_value=displayed_total_str,
        tamper_details=tamper_details,
        image_mutations=image_mutations,
        primary_edit_id=primary_edit_id,
    )


def _feathered_mask(width: int, height: int, blur_radius: float) -> Image.Image:
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    inset = max(1, int(round(blur_radius)))
    draw.rectangle((inset, inset, max(inset, width - inset - 1), max(inset, height - inset - 1)), fill=255)
    return mask.filter(ImageFilter.GaussianBlur(radius=blur_radius))


def apply_image_mutations(
    page: Page,
    tamper_class: ClassType,
    difficulty: DifficultyType,
    mutations: dict[str, str],
    primary_edit_id: str,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> tuple[Image.Image, BoundingBox, list[BoundingBox], dict[str, Any]]:
    """Apply single- or multi-field numeric_splice or ai_inpainting edits via Playwright + Pillow."""
    orig_boxes: dict[str, dict[str, float]] = {}
    for edit_id in mutations:
        box = page.locator(f'[data-edit-id="{edit_id}"]').bounding_box()
        if box is None:
            raise RuntimeError(f"Missing bounding box for data-edit-id={edit_id}")
        orig_boxes[edit_id] = box

    base_img = Image.open(io.BytesIO(page.screenshot(type="png", full_page=False))).convert("RGB")

    # Apply all text mutations in one JS call, then capture the clean forged target glyphs
    page.evaluate(
        """(updates) => {
            for (const [id, val] of Object.entries(updates)) {
                const el = document.querySelector(`[data-edit-id="${id}"]`);
                if (el) el.textContent = val;
            }
        }""",
        mutations,
    )

    forged_boxes: dict[str, dict[str, float]] = {}
    for edit_id in mutations:
        box = page.locator(f'[data-edit-id="{edit_id}"]').bounding_box()
        if box is None:
            raise RuntimeError(f"Missing forged bounding box for data-edit-id={edit_id}")
        forged_boxes[edit_id] = box

    forged_img = Image.open(io.BytesIO(page.screenshot(type="png", full_page=False))).convert("RGB")
    img_w, img_h = base_img.size
    result = base_img.copy()

    # Sample shared artifact profile per document so multi-field edits look cohesive
    if tamper_class == "numeric_splice":
        if difficulty == "easy":
            pad, tint_mag = 5, rng.randint(10, 14)
            dx, dy = rng.choice([-2, 2]), rng.choice([-2, -1, 1, 2])
            scale = round(rng.uniform(0.97, 1.03), 3)
            jpeg_q, feather = rng.randint(60, 70), 0.0
            noise_sigma = round(rng.uniform(1.8, 2.8), 2)
        elif difficulty == "medium":
            pad, tint_mag = 4, rng.randint(5, 8)
            dx, dy = rng.choice([-1, 1]), rng.choice([-1, 0, 1])
            scale = round(rng.uniform(0.985, 1.015), 3)
            jpeg_q, feather = rng.randint(72, 82), 0.0
            noise_sigma = round(rng.uniform(1.0, 2.0), 2)
        else:
            pad, tint_mag = 5, rng.randint(2, 4)
            dx, dy = rng.choice([-1, 0, 1]), rng.choice([-1, 0, 1])
            scale = round(rng.uniform(0.992, 1.008), 3)
            jpeg_q, feather = rng.randint(75, 85), 2.0
            noise_sigma = round(rng.uniform(0.6, 1.3), 2)

        bg_delta = int(tint_mag * rng.choice([-1, 1]))
        artifact_info: dict[str, Any] = {
            "artifact_mode": "numeric_splice",
            "dx": dx,
            "dy": dy,
            "scale": scale,
            "bg_delta": bg_delta,
            "patch_jpeg_quality": jpeg_q,
            "feather_px": feather,
            "noise_sigma": noise_sigma,
        }
    else:
        # ai_inpainting: local smoothing, low-freq background mottling, faint halo/chromatic fringe
        if difficulty == "easy":
            pad = 7
            blur_r = round(rng.uniform(0.9, 1.3), 2)
            mottle_amp = round(rng.uniform(6.0, 9.0), 2)
            do_fringe = rng.random() < 0.45
            feather = 2.5
        elif difficulty == "medium":
            pad = 6
            blur_r = round(rng.uniform(0.6, 0.9), 2)
            mottle_amp = round(rng.uniform(3.0, 6.0), 2)
            do_fringe = rng.random() < 0.25
            feather = 2.2
        else:
            pad = 5
            blur_r = round(rng.uniform(0.4, 0.65), 2)
            mottle_amp = round(rng.uniform(2.0, 4.0), 2)
            do_fringe = rng.random() < 0.15
            feather = 2.0

        artifact_info = {
            "artifact_mode": "ai_inpainting",
            "blur_radius": blur_r,
            "mottle_amp": mottle_amp,
            "chromatic_fringe": do_fringe,
            "feather_px": feather,
        }

    pasted_bboxes: list[BoundingBox] = []
    primary_bbox: Optional[BoundingBox] = None

    for edit_id in mutations:
        ob = orig_boxes[edit_id]
        fb = forged_boxes[edit_id]
        ux0 = max(0, int(np.floor(min(ob["x"], fb["x"])) - pad))
        uy0 = max(0, int(np.floor(min(ob["y"], fb["y"])) - pad))
        ux1 = min(img_w, int(np.ceil(max(ob["x"] + ob["width"], fb["x"] + fb["width"])) + pad))
        uy1 = min(img_h, int(np.ceil(max(ob["y"] + ob["height"], fb["y"] + fb["height"])) + pad))

        patch = forged_img.crop((ux0, uy0, ux1, uy1))
        pw, ph = patch.size

        if tamper_class == "numeric_splice":
            if scale != 1.0:
                sw = max(1, int(round(pw * scale)))
                sh = max(1, int(round(ph * scale)))
                patch = patch.resize((sw, sh), Image.Resampling.BICUBIC).resize((pw, ph), Image.Resampling.BICUBIC)

            buf = io.BytesIO()
            patch.save(buf, format="JPEG", quality=jpeg_q)
            buf.seek(0)
            patch = Image.open(buf).convert("RGB")
            if difficulty == "hard":
                # Subtle double-JPEG residual
                buf2 = io.BytesIO()
                patch.save(buf2, format="JPEG", quality=max(70, jpeg_q - 4))
                buf2.seek(0)
                patch = Image.open(buf2).convert("RGB")

            arr = np.asarray(patch, dtype=np.float32)
            arr = np.clip(arr + bg_delta + np_rng.normal(0.0, noise_sigma, size=arr.shape), 0, 255).astype(np.uint8)
            patch = Image.fromarray(arr, mode="RGB")

            px0 = max(0, min(img_w - pw, ux0 + dx))
            py0 = max(0, min(img_h - ph, uy0 + dy))
            if feather > 0:
                mask = _feathered_mask(pw, ph, feather)
                result.paste(patch, (px0, py0), mask)
            else:
                result.paste(patch, (px0, py0))
        else:
            # Synthesize generative-fill/inpainting artifacts
            soft = patch.filter(ImageFilter.GaussianBlur(radius=blur_r))
            halo = soft.filter(ImageFilter.UnsharpMask(radius=1.0, percent=45, threshold=2))
            arr = np.asarray(halo, dtype=np.float32)

            # Low-frequency smooth tone mottling mimicking diffusion/inpaint fill
            yy = np.linspace(0, np.pi, ph, dtype=np.float32)[:, None]
            xx = np.linspace(0, np.pi, pw, dtype=np.float32)[None, :]
            phase = float(rng.uniform(0.0, np.pi))
            mottle = mottle_amp * np.sin(xx + phase) * np.cos(yy + 0.5 * phase)
            arr = arr + mottle[:, :, None]

            if do_fringe and pw > 4:
                # Subtle 1px horizontal R/B chromatic shift typical of reconstructed edges
                arr[:, 1:, 0] = 0.72 * arr[:, 1:, 0] + 0.28 * arr[:, :-1, 0]
                arr[:, :-1, 2] = 0.72 * arr[:, :-1, 2] + 0.28 * arr[:, 1:, 2]

            arr = np.clip(arr + np_rng.normal(0.0, 0.9, size=arr.shape), 0, 255).astype(np.uint8)
            patch = Image.fromarray(arr, mode="RGB")

            px0, py0 = ux0, uy0
            mask = _feathered_mask(pw, ph, feather)
            result.paste(patch, (px0, py0), mask)

        bb = BoundingBox(x=float(px0), y=float(py0), width=float(pw), height=float(ph))
        pasted_bboxes.append(bb)
        if edit_id == primary_edit_id:
            primary_bbox = bb

    if primary_bbox is None:
        raise RuntimeError(f"Primary edit id '{primary_edit_id}' not found in mutations.")

    return result, primary_bbox, pasted_bboxes, artifact_info


def create_adversarial_copy(
    img: Image.Image,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> tuple[Image.Image, dict[str, Any]]:
    """Apply realistic scan/mobile capture degradation (50% office_scan, 50% mobile_photo).

    Never applies horizontal flips.
    """
    profile = "office_scan" if rng.random() < 0.5 else "mobile_photo"
    if profile == "office_scan":
        angle = rng.uniform(0.5, 2.5) * rng.choice([-1.0, 1.0])
        blur_radius = round(rng.uniform(0.4, 1.0), 3)
        noise_sigma = round(rng.uniform(1.5, 3.2), 3)
        jpeg_quality = rng.randint(60, 75)
        lighting_applied = False
    else:
        angle = rng.uniform(0.8, 3.0) * rng.choice([-1.0, 1.0])
        blur_radius = round(rng.uniform(0.6, 1.25), 3)
        noise_sigma = round(rng.uniform(2.5, 4.8), 3)
        jpeg_quality = rng.randint(45, 65)
        lighting_applied = True

    rotated = img.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=(245, 245, 245),
    )
    blurred = rotated.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    arr = np.asarray(blurred, dtype=np.float32)

    if lighting_applied:
        h, w, _ = arr.shape
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        # Smooth uneven illumination / directional phone shadow gradient
        wx = rng.choice([-1.0, 1.0]) * rng.uniform(0.06, 0.14)
        wy = rng.choice([-1.0, 1.0]) * rng.uniform(0.05, 0.12)
        grad = 1.0 + wx * (xx - 0.5) + wy * (yy - 0.5)
        grad = np.clip(grad, 0.84, 1.04)
        arr = arr * grad[:, :, None]

    noisy = np.clip(arr + np_rng.normal(0.0, noise_sigma, size=arr.shape), 0, 255).astype(np.uint8)
    degraded = Image.fromarray(noisy, mode="RGB")

    params = {
        "capture_profile": profile,
        "rotation_deg": round(angle, 3),
        "gaussian_blur_radius": blur_radius,
        "noise_sigma": noise_sigma,
        "lighting_gradient": lighting_applied,
        "jpeg_quality": jpeg_quality,
    }
    return degraded, params


def validate_bbox(bbox: BoundingBox, img_size: tuple[int, int], doc_id: str) -> None:
    w, h = img_size
    if bbox.width <= 0 or bbox.height <= 0:
        raise ValueError(f"{doc_id}: invalid bbox dimensions {bbox}")
    if bbox.x < 0 or bbox.y < 0 or bbox.x + bbox.width > w or bbox.y + bbox.height > h:
        raise ValueError(f"{doc_id}: bbox {bbox} exceeds image bounds ({w}, {h})")


def clear_directory(path: Path) -> None:
    if path.exists():
        for entry in path.iterdir():
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()
    path.mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate hardened synthetic paystub & invoice forgery benchmark."
    )
    parser.add_argument("--n-docs", type=int, default=1000, help="Total number of documents to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Output data directory override.")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Train split ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio.")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test split ratio.")
    return parser.parse_args()


def resolve_data_dir(cli_dir: Optional[Path]) -> Path:
    if cli_dir is not None:
        return cli_dir.expanduser().resolve()
    env_dir = os.environ.get("DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return REPO_ROOT / "data"


def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    args = parse_args()

    ratio_sum = args.train_ratio + args.val_ratio + args.test_ratio
    if args.train_ratio <= 0 or args.val_ratio <= 0 or args.test_ratio <= 0 or abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must be positive and sum to 1.0 (got {ratio_sum:.6f}).")
    if args.n_docs <= 0:
        raise ValueError("--n-docs must be positive.")

    data_dir = resolve_data_dir(args.data_dir)
    raw_dir = data_dir / "raw"
    adv_dir = data_dir / "adversarial"
    metadata_path = data_dir / "metadata.jsonl"

    clear_directory(raw_dir)
    clear_directory(adv_dir)

    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    fake = Faker("en_US")
    Faker.seed(args.seed)

    specs = build_hardened_specs(
        n_docs=args.n_docs,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        rng=rng,
    )

    theme_keys = list(THEMES.keys())
    font_keys = list(FONT_PRESETS.keys())
    records: list[DocumentMetadata] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
            device_scale_factor=1,
        )
        page = context.new_page()

        try:
            for idx, spec in enumerate(specs, start=1):
                doc_id = f"doc_{idx:05d}"
                theme_key = rng.choice(theme_keys)
                font_key = rng.choice(font_keys)
                theme = THEMES[theme_key]

                if spec.doc_type == "paystub":
                    plan = render_paystub(
                        fake=fake,
                        rng=rng,
                        theme=theme,
                        font_key=font_key,
                        tamper_class=spec.tamper_class,
                        difficulty=spec.difficulty,
                    )
                else:
                    plan = render_invoice(
                        fake=fake,
                        rng=rng,
                        theme=theme,
                        font_key=font_key,
                        tamper_class=spec.tamper_class,
                        difficulty=spec.difficulty,
                    )

                page.set_content(plan.html_doc, wait_until="load")

                if plan.image_mutations:
                    assert plan.primary_edit_id is not None
                    img, target_bbox, tampered_bboxes, artifact_info = apply_image_mutations(
                        page=page,
                        tamper_class=spec.tamper_class,
                        difficulty=spec.difficulty,
                        mutations=plan.image_mutations,
                        primary_edit_id=plan.primary_edit_id,
                        rng=rng,
                        np_rng=np_rng,
                    )
                    plan.tamper_details.update(artifact_info)
                else:
                    raw_box = page.locator("#target-field").bounding_box()
                    if raw_box is None:
                        raise RuntimeError(f"{doc_id}: failed to locate #target-field bounding box.")
                    png_bytes = page.screenshot(type="png", full_page=False)
                    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
                    target_bbox = BoundingBox(
                        x=round(float(raw_box["x"]), 2),
                        y=round(float(raw_box["y"]), 2),
                        width=round(float(raw_box["width"]), 2),
                        height=round(float(raw_box["height"]), 2),
                    )
                    tampered_bboxes = [] if spec.tamper_class == "authentic" else [target_bbox]

                validate_bbox(target_bbox, img.size, doc_id)
                for tb in tampered_bboxes:
                    validate_bbox(tb, img.size, doc_id)

                raw_rel = f"raw/{doc_id}.png"
                img.save(data_dir / raw_rel, format="PNG")

                adv_rel: Optional[str] = None
                if spec.split == "test":
                    adv_img, adv_params = create_adversarial_copy(img, rng=rng, np_rng=np_rng)
                    adv_rel = f"adversarial/{doc_id}.jpg"
                    adv_img.save(
                        data_dir / adv_rel,
                        format="JPEG",
                        quality=adv_params["jpeg_quality"],
                    )
                    plan.tamper_details["adversarial_degradation"] = adv_params

                label: VerdictType = "authentic" if spec.tamper_class == "authentic" else "tampered"
                tamper_type_schema: TamperType = "none" if spec.tamper_class == "authentic" else spec.tamper_class

                records.append(
                    DocumentMetadata(
                        doc_id=doc_id,
                        split=spec.split,
                        doc_type=spec.doc_type,
                        image_path=raw_rel,
                        adversarial_image_path=adv_rel,
                        label=label,
                        tamper_type=tamper_type_schema,
                        difficulty=spec.difficulty,
                        target_field=plan.target_field,
                        target_bbox=target_bbox,
                        tampered_bboxes=tampered_bboxes,
                        original_value=plan.original_value,
                        displayed_value=plan.displayed_value,
                        theme=theme_key,
                        font_family=font_key,
                        tamper_details=plan.tamper_details,
                        seed=args.seed,
                    )
                )
        finally:
            context.close()
            browser.close()

    with metadata_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")

    print(f"Generated {len(records)} hardened documents -> {metadata_path}")
    print(f"  By doc_type:    {dict(sorted(Counter(r.doc_type for r in records).items()))}")
    print(f"  By label:       {dict(sorted(Counter(r.label for r in records).items()))}")
    print(f"  By tamper_type: {dict(sorted(Counter(r.tamper_type for r in records).items()))}")
    print(f"  By difficulty:  {dict(sorted(Counter(r.difficulty for r in records).items()))}")
    print(f"  By split:       {dict(sorted(Counter(r.split for r in records).items()))}")
    print(f"  Adversarial:    {sum(1 for r in records if r.adversarial_image_path is not None)} (test split only)")


if __name__ == "__main__":
    main()
