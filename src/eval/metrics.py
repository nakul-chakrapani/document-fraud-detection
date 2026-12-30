"""Evaluation metrics and Markdown reporting for document forgery detection.

On the balanced 40% authentic / 60% tampered evaluation split, raw Precision looks
artificially inflated relative to real-world fraud prevalence (1–5%). Accordingly,
False Positive Rate (FPR), Recall @ 5% FPR, and ROC-AUC are reported as headline metrics.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
from pydantic import BaseModel, Field
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, roc_curve

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.predictors import PredictionResult
from src.schemas import DocumentMetadata

EVAL_SUBTYPES: tuple[str, ...] = (
    "arithmetic_mismatch",
    "font_mismatch",
    "numeric_splice",
    "ai_inpainting",
)
EVAL_DIFFICULTIES: tuple[str, ...] = ("easy", "medium", "hard")


class SplitMetrics(BaseModel):
    """Aggregated evaluation metrics for a single split (e.g., clean or adversarial)."""

    split_name: str
    n_total: int
    n_valid: int
    n_errors: int
    schema_validity_rate: float = Field(..., description="Percentage of schema-valid responses (0-100).")
    false_positive_rate: float
    recall_at_5pct_fpr: Optional[float] = Field(
        default=None,
        description="Maximum tampered Recall achievable at FPR <= 0.05 on the ROC curve.",
    )
    threshold_at_5pct_fpr: Optional[float] = Field(
        default=None,
        description="Decision threshold corresponding to recall_at_5pct_fpr.",
    )
    roc_auc: Optional[float] = Field(default=None, description="ROC-AUC oriented toward tampered class.")
    tampered_f1: float
    tampered_recall: float
    tampered_precision: float
    difficulty_detection_recall: dict[str, Optional[float]] = Field(
        default_factory=dict,
        description="Fraction of tampered docs in each difficulty tier flagged as verdict='tampered'.",
    )
    difficulty_classification_recall: dict[str, Optional[float]] = Field(
        default_factory=dict,
        description="Fraction of tampered docs in each difficulty tier matching exact tamper_type.",
    )
    subtype_detection_recall: dict[str, Optional[float]] = Field(
        ...,
        description="Fraction of each tampered subtype flagged as verdict='tampered'.",
    )
    subtype_classification_recall: dict[str, Optional[float]] = Field(
        ...,
        description="Fraction of each tampered subtype matching the exact tamper_type label.",
    )
    mean_latency_ms: float
    p95_latency_ms: float
    total_cost_usd: float
    estimated_cost_per_10k_usd: float
    total_input_tokens: int
    total_output_tokens: int
    estimated_l4_compute_cost_per_10k_usd: Optional[float] = Field(
        default=None,
        description="Estimated GCP L4 GPU compute cost per 10k docs at $0.85/hr from measured latency.",
    )


def compute_metrics(
    metadata: list[DocumentMetadata],
    predictions: list[PredictionResult],
    split_name: str,
) -> SplitMetrics:
    """Compute FPR-anchored, subtype, difficulty, schema-validity, latency, and cost metrics."""
    if not metadata:
        raise ValueError("Cannot compute metrics on an empty metadata list.")

    meta_by_id: dict[str, DocumentMetadata] = {}
    for rec in metadata:
        if rec.doc_id in meta_by_id:
            raise ValueError(f"Duplicate doc_id in metadata: {rec.doc_id}")
        meta_by_id[rec.doc_id] = rec

    pred_by_id: dict[str, PredictionResult] = {}
    for pred in predictions:
        if pred.doc_id in pred_by_id:
            raise ValueError(f"Duplicate doc_id in predictions: {pred.doc_id}")
        pred_by_id[pred.doc_id] = pred

    missing = set(meta_by_id) - set(pred_by_id)
    if missing:
        raise ValueError(f"Missing predictions for doc_ids: {sorted(missing)[:5]}")

    y_true: list[int] = []
    y_pred: list[int] = []
    y_score: list[float] = []
    latencies: list[float] = []

    n_valid = 0
    n_errors = 0
    total_cost_usd = 0.0
    total_input_tokens = 0
    total_output_tokens = 0

    subtype_totals = {st: 0 for st in EVAL_SUBTYPES}
    subtype_detected = {st: 0 for st in EVAL_SUBTYPES}
    subtype_exact = {st: 0 for st in EVAL_SUBTYPES}

    diff_totals = {d: 0 for d in EVAL_DIFFICULTIES}
    diff_detected = {d: 0 for d in EVAL_DIFFICULTIES}
    diff_exact = {d: 0 for d in EVAL_DIFFICULTIES}

    for doc_id in sorted(meta_by_id):
        meta = meta_by_id[doc_id]
        pred = pred_by_id[doc_id]

        gt_tampered = 1 if meta.label == "tampered" else 0
        y_true.append(gt_tampered)
        latencies.append(pred.latency_ms)
        total_cost_usd += pred.estimated_cost_usd
        total_input_tokens += pred.input_tokens
        total_output_tokens += pred.output_tokens

        if pred.error is not None:
            n_errors += 1

        if pred.schema_valid and pred.verdict_obj is not None:
            n_valid += 1
            v = pred.verdict_obj
            pred_tampered = 1 if v.verdict == "tampered" else 0
            score = float(v.confidence) if pred_tampered == 1 else float(1.0 - v.confidence)
            pred_subtype = v.tamper_type
        else:
            # Invalid schema counts as missed (0) so recall cannot be gamed by failing outputs.
            pred_tampered = 0
            score = 0.5
            pred_subtype = None

        y_pred.append(pred_tampered)
        y_score.append(score)

        if meta.tamper_type in subtype_totals:
            st = meta.tamper_type
            subtype_totals[st] += 1
            if pred_tampered == 1:
                subtype_detected[st] += 1
            if pred_subtype == st:
                subtype_exact[st] += 1

        if gt_tampered == 1 and meta.difficulty in diff_totals:
            d = meta.difficulty
            diff_totals[d] += 1
            if pred_tampered == 1:
                diff_detected[d] += 1
            if pred_subtype == meta.tamper_type:
                diff_exact[d] += 1

    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=float)
    lat_arr = np.asarray(latencies, dtype=float)

    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))
    recall = float(recall_score(y_true_arr, y_pred_arr, zero_division=0))
    precision = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))

    neg_mask = y_true_arr == 0
    n_neg = int(neg_mask.sum())
    fp = int(((y_pred_arr == 1) & neg_mask).sum())
    fpr = float(fp / n_neg) if n_neg > 0 else 0.0

    roc_auc: Optional[float] = None
    recall_at_5pct_fpr: Optional[float] = None
    threshold_at_5pct_fpr: Optional[float] = None
    if len(set(y_true)) == 2:
        roc_auc = float(roc_auc_score(y_true_arr, y_score_arr))
        fpr_arr, tpr_arr, thr_arr = roc_curve(y_true_arr, y_score_arr)
        valid_mask = fpr_arr <= 0.05
        if np.any(valid_mask):
            valid_indices = np.flatnonzero(valid_mask)
            best_i = int(valid_indices[int(np.argmax(tpr_arr[valid_indices]))])
            recall_at_5pct_fpr = float(tpr_arr[best_i])
            raw_thr = float(thr_arr[best_i])
            if np.isinf(raw_thr):
                threshold_at_5pct_fpr = 1.0 if raw_thr > 0 else 0.0
            else:
                threshold_at_5pct_fpr = round(raw_thr, 4)

    subtype_detection_recall: dict[str, Optional[float]] = {
        st: (round(float(subtype_detected[st] / subtype_totals[st]), 4) if subtype_totals[st] > 0 else None)
        for st in EVAL_SUBTYPES
    }
    subtype_classification_recall: dict[str, Optional[float]] = {
        st: (round(float(subtype_exact[st] / subtype_totals[st]), 4) if subtype_totals[st] > 0 else None)
        for st in EVAL_SUBTYPES
    }
    difficulty_detection_recall: dict[str, Optional[float]] = {
        d: (round(float(diff_detected[d] / diff_totals[d]), 4) if diff_totals[d] > 0 else None)
        for d in EVAL_DIFFICULTIES
    }
    difficulty_classification_recall: dict[str, Optional[float]] = {
        d: (round(float(diff_exact[d] / diff_totals[d]), 4) if diff_totals[d] > 0 else None)
        for d in EVAL_DIFFICULTIES
    }

    n_total = len(meta_by_id)
    mean_latency = float(lat_arr.mean())
    p95_latency = float(np.percentile(lat_arr, 95))
    cost_per_10k = float((total_cost_usd / n_total) * 10_000.0)

    is_self_hosted = all(p.stage_used.startswith(("stage1", "stage2", "cascade")) for p in pred_by_id.values())
    l4_compute_per_10k: Optional[float] = None
    if is_self_hosted:
        # L4 VM rate: $0.85/hr -> compute cost per 10,000 sequential docs at measured mean latency.
        l4_compute_per_10k = round((mean_latency / 1000.0 / 3600.0) * 0.85 * 10_000.0, 2)

    return SplitMetrics(
        split_name=split_name,
        n_total=n_total,
        n_valid=n_valid,
        n_errors=n_errors,
        schema_validity_rate=round((n_valid / n_total) * 100.0, 2),
        false_positive_rate=round(fpr, 4),
        recall_at_5pct_fpr=round(recall_at_5pct_fpr, 4) if recall_at_5pct_fpr is not None else None,
        threshold_at_5pct_fpr=threshold_at_5pct_fpr,
        roc_auc=round(roc_auc, 4) if roc_auc is not None else None,
        tampered_f1=round(f1, 4),
        tampered_recall=round(recall, 4),
        tampered_precision=round(precision, 4),
        difficulty_detection_recall=difficulty_detection_recall,
        difficulty_classification_recall=difficulty_classification_recall,
        subtype_detection_recall=subtype_detection_recall,
        subtype_classification_recall=subtype_classification_recall,
        mean_latency_ms=round(mean_latency, 2),
        p95_latency_ms=round(p95_latency, 2),
        total_cost_usd=round(total_cost_usd, 6),
        estimated_cost_per_10k_usd=round(cost_per_10k, 2),
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
        estimated_l4_compute_cost_per_10k_usd=l4_compute_per_10k,
    )


def _fmt_opt_float(val: Optional[float], pct: bool = False) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.1f}%" if pct else f"{val:.4f}"


def _fmt_delta(a: Optional[float], b: Optional[float], unit: str = "", scale: float = 1.0) -> str:
    if a is None or b is None:
        return "N/A"
    d = (b - a) * scale
    if unit == "%":
        return f"{d:+.1f} pp"
    if unit == "ms":
        return f"{d:+.1f} ms"
    if unit == "$":
        return f"{d:+.2f}"
    if unit == "$4":
        return f"{d:+.4f}"
    return f"{d:+.4f}"


def format_markdown_table(metrics_by_split: dict[str, SplitMetrics]) -> str:
    """Format a Markdown comparison table leading with FPR-anchored headline metrics."""
    splits = list(metrics_by_split.keys())
    has_delta = "clean" in metrics_by_split and "adversarial" in metrics_by_split
    if has_delta:
        ordered = ["clean", "adversarial"] + [s for s in splits if s not in ("clean", "adversarial")]
    else:
        ordered = splits

    headers = ["Metric"] + ordered + (["Delta (adv - clean)"] if has_delta else [])
    sep = ["---"] + ["---:" for _ in range(len(headers) - 1)]

    def row(label: str, getter, delta_fn=None) -> str:
        vals = [getter(metrics_by_split[s]) for s in ordered]
        if has_delta:
            vals.append(delta_fn(metrics_by_split["clean"], metrics_by_split["adversarial"]) if delta_fn else "—")
        return "| " + " | ".join([label] + vals) + " |"

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
        row("Docs (valid / total)", lambda m: f"{m.n_valid} / {m.n_total}"),
        row(
            "**False Positive Rate (FPR)**",
            lambda m: f"{m.false_positive_rate:.4f}",
            lambda c, a: _fmt_delta(c.false_positive_rate, a.false_positive_rate),
        ),
        row(
            "**Recall @ 5% FPR**",
            lambda m: _fmt_opt_float(m.recall_at_5pct_fpr),
            lambda c, a: _fmt_delta(c.recall_at_5pct_fpr, a.recall_at_5pct_fpr),
        ),
        row(
            "**ROC-AUC**",
            lambda m: _fmt_opt_float(m.roc_auc),
            lambda c, a: _fmt_delta(c.roc_auc, a.roc_auc),
        ),
        row(
            "Tampered F1",
            lambda m: f"{m.tampered_f1:.4f}",
            lambda c, a: _fmt_delta(c.tampered_f1, a.tampered_f1),
        ),
        row(
            "Tampered Recall",
            lambda m: f"{m.tampered_recall:.4f}",
            lambda c, a: _fmt_delta(c.tampered_recall, a.tampered_recall),
        ),
        row(
            "Tampered Precision (40/60 split)*",
            lambda m: f"{m.tampered_precision:.4f}",
            lambda c, a: _fmt_delta(c.tampered_precision, a.tampered_precision),
        ),
    ]

    for diff in EVAL_DIFFICULTIES:
        lines.append(
            row(
                f"Difficulty: {diff} (detect / exact)",
                lambda m, d=diff: f"{_fmt_opt_float(m.difficulty_detection_recall.get(d))} / {_fmt_opt_float(m.difficulty_classification_recall.get(d))}",
                lambda c, a, d=diff: _fmt_delta(c.difficulty_detection_recall.get(d), a.difficulty_detection_recall.get(d)),
            )
        )

    for st in EVAL_SUBTYPES:
        lines.append(
            row(
                f"Subtype: {st} (detect / exact)",
                lambda m, s=st: f"{_fmt_opt_float(m.subtype_detection_recall.get(s))} / {_fmt_opt_float(m.subtype_classification_recall.get(s))}",
                lambda c, a, s=st: _fmt_delta(c.subtype_detection_recall.get(s), a.subtype_detection_recall.get(s)),
            )
        )

    lines.extend(
        [
            row(
                "JSON Schema Validity",
                lambda m: f"{m.schema_validity_rate:.1f}%",
                lambda c, a: _fmt_delta(c.schema_validity_rate, a.schema_validity_rate, unit="%"),
            ),
            row(
                "Latency Mean (ms)",
                lambda m: f"{m.mean_latency_ms:.1f}",
                lambda c, a: _fmt_delta(c.mean_latency_ms, a.mean_latency_ms, unit="ms"),
            ),
            row(
                "Latency p95 (ms)",
                lambda m: f"{m.p95_latency_ms:.1f}",
                lambda c, a: _fmt_delta(c.p95_latency_ms, a.p95_latency_ms, unit="ms"),
            ),
            row(
                "Run Cost (USD)",
                lambda m: f"${m.total_cost_usd:.4f}",
                lambda c, a: _fmt_delta(c.total_cost_usd, a.total_cost_usd, unit="$4"),
            ),
            row(
                "Est. Cost / 10k Docs (USD)",
                lambda m: f"${m.estimated_cost_per_10k_usd:,.2f}",
                lambda c, a: _fmt_delta(c.estimated_cost_per_10k_usd, a.estimated_cost_per_10k_usd, unit="$"),
            ),
        ]
    )
    if any(m.estimated_l4_compute_cost_per_10k_usd is not None for m in metrics_by_split.values()):
        lines.append(
            row(
                "Est. L4 Compute / 10k Docs ($0.85/hr)",
                lambda m: (
                    f"${m.estimated_l4_compute_cost_per_10k_usd:,.2f}"
                    if m.estimated_l4_compute_cost_per_10k_usd is not None
                    else "N/A"
                ),
                lambda c, a: _fmt_delta(
                    c.estimated_l4_compute_cost_per_10k_usd,
                    a.estimated_l4_compute_cost_per_10k_usd,
                    unit="$",
                ),
            )
        )
    lines.append(
        "\n*Note: Eval split is 40% authentic / 60% tampered; raw Precision is higher than at 1–5% real-world fraud prevalence. Anchor on **FPR** and **Recall @ 5% FPR**.*"
    )
    return "\n".join(lines)
