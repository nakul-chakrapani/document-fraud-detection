"""Calibrate single-stage and cascade routing thresholds for Stage 1 on the val split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from pydantic import BaseModel, Field
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage1.dataset import (
    DEFAULT_EFFNET_SIZE,
    DEFAULT_MODEL_NAME,
    SUBTYPE_LABELS,
    DocumentForgeryDataset,
    load_image_processor,
    load_split_records,
    resolve_checkpoint_dir,
    resolve_data_dir,
)
from src.stage1.model import build_stage1_model
from src.stage1.train import select_device


class ValSplitCalibrationSummary(BaseModel):
    n_docs: int
    roc_auc: Optional[float] = None
    recall_at_5pct_fpr: Optional[float] = None
    fpr_at_selected_threshold: float
    recall_at_selected_threshold: float
    subtype_acc: float


class Stage1Thresholds(BaseModel):
    """Saved calibration config loaded by Stage1Predictor and cascade routing."""

    backbone: str
    model_name: str
    checkpoint: str
    visual_only_calibrated: bool
    target_fpr: float = Field(..., description="Target max FPR used for single-stage threshold.")
    single_stage_threshold: float = Field(..., ge=0.0, le=1.0)
    cascade_t_low: float = Field(..., ge=0.0, le=1.0)
    cascade_t_high: float = Field(..., ge=0.0, le=1.0)
    expected_auto_authentic_rate: float = Field(..., description="Pct of val docs with p < t_low.")
    expected_auto_tampered_rate: float = Field(..., description="Pct of val docs with p >= t_high.")
    expected_escalation_rate: float = Field(..., description="Pct of val docs routed to Stage 2.")
    cascade_val_fnr_below_t_low: float
    cascade_val_fpr_above_t_high: float
    val_clean_metrics: ValSplitCalibrationSummary
    val_degraded_metrics: Optional[ValSplitCalibrationSummary] = None


@torch.inference_mode()
def run_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    y_true_all: list[np.ndarray] = []
    probs_all: list[np.ndarray] = []
    sub_true_all: list[np.ndarray] = []
    sub_pred_all: list[np.ndarray] = []

    for pixel_values, binary_labels, subtype_labels, _doc_ids in tqdm(loader, desc="Calibrating", unit="batch"):
        pixel_values = pixel_values.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            outputs = model(pixel_values)
        probs = torch.sigmoid(outputs["binary_logit"].float()).cpu().numpy()
        sub_pred = outputs["subtype_logits"].float().argmax(dim=-1).cpu().numpy()
        y_true_all.append(binary_labels.numpy().astype(int))
        probs_all.append(probs)
        sub_true_all.append(subtype_labels.numpy().astype(int))
        sub_pred_all.append(sub_pred.astype(int))

    return (
        np.concatenate(y_true_all),
        np.concatenate(probs_all),
        np.concatenate(sub_true_all),
        np.concatenate(sub_pred_all),
    )


def summarize_at_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    sub_true: np.ndarray,
    sub_pred: np.ndarray,
    threshold: float,
) -> ValSplitCalibrationSummary:
    preds = (probs >= threshold).astype(int)
    neg = y_true == 0
    pos = y_true == 1
    fpr = float(((preds == 1) & neg).sum() / neg.sum()) if int(neg.sum()) > 0 else 0.0
    rec = float(((preds == 1) & pos).sum() / pos.sum()) if int(pos.sum()) > 0 else 0.0
    roc_auc: Optional[float] = None
    rec5: Optional[float] = None
    if len(set(y_true.tolist())) == 2:
        roc_auc = round(float(roc_auc_score(y_true, probs)), 4)
        fpr_arr, tpr_arr, _ = roc_curve(y_true, probs)
        valid = fpr_arr <= 0.05
        rec5 = round(float(np.max(tpr_arr[valid])), 4) if np.any(valid) else 0.0
    return ValSplitCalibrationSummary(
        n_docs=int(len(y_true)),
        roc_auc=roc_auc,
        recall_at_5pct_fpr=rec5,
        fpr_at_selected_threshold=round(fpr, 4),
        recall_at_selected_threshold=round(rec, 4),
        subtype_acc=round(float((sub_true == sub_pred).mean()), 4),
    )


def sweep_thresholds(
    y_true: np.ndarray,
    probs: np.ndarray,
    target_fpr: float = 0.05,
    cascade_max_fnr: float = 0.02,
    cascade_max_fpr: float = 0.01,
) -> tuple[float, float, float]:
    """Sweep probability grid to find single-stage threshold and cascade [t_low, t_high]."""
    grid = np.linspace(0.0, 1.0, 1001)
    neg = y_true == 0
    pos = y_true == 1
    n_neg = max(1, int(neg.sum()))
    n_pos = max(1, int(pos.sum()))

    best_thr = 0.5
    best_rec = -1.0
    for thr in grid:
        preds = probs >= thr
        fpr = float((preds & neg).sum() / n_neg)
        if fpr <= target_fpr:
            rec = float((preds & pos).sum() / n_pos)
            if rec > best_rec:
                best_rec = rec
                best_thr = float(thr)

    t_low = 0.0
    for thr in grid:
        if thr > best_thr:
            break
        auto_auth_pos = int(((probs < thr) & pos).sum())
        if float(auto_auth_pos / n_pos) <= cascade_max_fnr:
            t_low = float(thr)

    t_high = 1.0
    for thr in grid:
        if thr < best_thr:
            continue
        auto_tamp_neg = int(((probs >= thr) & neg).sum())
        if float(auto_tamp_neg / n_neg) <= cascade_max_fpr:
            t_high = float(thr)
            break

    return round(best_thr, 4), round(t_low, 4), round(t_high, 4)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate Stage 1 thresholds strictly on val split.")
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--cascade-max-fnr", type=float, default=0.02)
    parser.add_argument("--cascade-max-fpr", type=float, default=0.01)
    parser.add_argument(
        "--visual-only-val",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Exclude arithmetic_mismatch from calibration (defaults to checkpoint's visual_only_train).",
    )
    parser.add_argument(
        "--no-degraded-val",
        action="store_true",
        help="Calibrate on clean val only (skip deterministic in-memory degraded val copies).",
    )
    parser.add_argument("--degrade-seed", type=int, default=12345)
    parser.add_argument("--limit", type=int, default=None, help="Optional val cap for smoke tests.")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_dir = resolve_checkpoint_dir(args.checkpoint_dir, default_subdir="stage1_effnet_b3")
    data_dir = resolve_data_dir(args.data_dir)
    ckpt_path = ckpt_dir / "best.pt"
    config_path = ckpt_dir / "config.json"

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = select_device(args.device)
    use_bf16 = device.type == "cuda"

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else ckpt.get("config", {})
    backbone = str(cfg.get("backbone", "siglip2"))
    model_name = str(cfg.get("model_name", DEFAULT_MODEL_NAME))
    dropout = float(cfg.get("dropout", 0.2))
    in_channels = int(cfg.get("in_channels", 6 if backbone == "efficientnet_b3" else 3))
    image_size_raw = cfg.get("image_size", list(DEFAULT_EFFNET_SIZE if backbone == "efficientnet_b3" else (512, 512)))
    image_size = (int(image_size_raw[0]), int(image_size_raw[1]))
    subtype_labels = cfg.get("subtype_labels", list(SUBTYPE_LABELS))
    visual_only = bool(cfg.get("visual_only_train", False)) if args.visual_only_val is None else args.visual_only_val

    model = build_stage1_model(
        backbone=backbone,
        model_name=model_name,
        num_subtypes=len(subtype_labels),
        dropout=dropout,
        pretrained=False,
        in_channels=in_channels,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    processor = load_image_processor(model_name) if backbone == "siglip2" else None

    exclude = {"arithmetic_mismatch"} if visual_only else None
    val_records = load_split_records(data_dir, split="val", limit=args.limit, exclude_subtypes=exclude)

    clean_ds = DocumentForgeryDataset(
        val_records,
        data_dir=data_dir,
        processor=processor,
        backbone=backbone,
        image_size=image_size,
        use_adversarial=False,
        augment=False,
    )
    clean_loader = DataLoader(clean_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    y_clean, p_clean, st_clean, sp_clean = run_inference(model, clean_loader, device, use_bf16)

    has_saved_adv_val = all(bool(r.adversarial_image_path) for r in val_records)
    y_all, p_all = y_clean, p_clean
    y_deg = p_deg = st_deg = sp_deg = None

    if has_saved_adv_val:
        deg_ds = DocumentForgeryDataset(
            val_records,
            data_dir=data_dir,
            processor=processor,
            backbone=backbone,
            image_size=image_size,
            use_adversarial=True,
            augment=False,
        )
        deg_loader = DataLoader(deg_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        y_deg, p_deg, st_deg, sp_deg = run_inference(model, deg_loader, device, use_bf16)
        y_all = np.concatenate([y_clean, y_deg])
        p_all = np.concatenate([p_clean, p_deg])
    elif not args.no_degraded_val:
        deg_ds = DocumentForgeryDataset(
            val_records,
            data_dir=data_dir,
            processor=processor,
            backbone=backbone,
            image_size=image_size,
            use_adversarial=False,
            augment=False,
            on_the_fly_degrade_seed=args.degrade_seed,
        )
        deg_loader = DataLoader(deg_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        y_deg, p_deg, st_deg, sp_deg = run_inference(model, deg_loader, device, use_bf16)
        y_all = np.concatenate([y_clean, y_deg])
        p_all = np.concatenate([p_clean, p_deg])

    single_thr, t_low, t_high = sweep_thresholds(
        y_true=y_all,
        probs=p_all,
        target_fpr=args.target_fpr,
        cascade_max_fnr=args.cascade_max_fnr,
        cascade_max_fpr=args.cascade_max_fpr,
    )

    clean_summary = summarize_at_threshold(y_clean, p_clean, st_clean, sp_clean, single_thr)
    deg_summary = (
        summarize_at_threshold(y_deg, p_deg, st_deg, sp_deg, single_thr)
        if y_deg is not None and p_deg is not None and st_deg is not None and sp_deg is not None
        else None
    )

    auto_auth_mask = p_all < t_low
    auto_tamp_mask = p_all >= t_high
    esc_mask = (~auto_auth_mask) & (~auto_tamp_mask)

    n_pos_all = max(1, int((y_all == 1).sum()))
    n_neg_all = max(1, int((y_all == 0).sum()))
    fnr_below = float((auto_auth_mask & (y_all == 1)).sum() / n_pos_all)
    fpr_above = float((auto_tamp_mask & (y_all == 0)).sum() / n_neg_all)

    thresholds = Stage1Thresholds(
        backbone=backbone,
        model_name=model_name,
        checkpoint=ckpt_path.name,
        visual_only_calibrated=visual_only,
        target_fpr=args.target_fpr,
        single_stage_threshold=single_thr,
        cascade_t_low=t_low,
        cascade_t_high=t_high,
        expected_auto_authentic_rate=round(float(auto_auth_mask.mean() * 100.0), 2),
        expected_auto_tampered_rate=round(float(auto_tamp_mask.mean() * 100.0), 2),
        expected_escalation_rate=round(float(esc_mask.mean() * 100.0), 2),
        cascade_val_fnr_below_t_low=round(fnr_below, 4),
        cascade_val_fpr_above_t_high=round(fpr_above, 4),
        val_clean_metrics=clean_summary,
        val_degraded_metrics=deg_summary,
    )

    out_path = ckpt_dir / "thresholds.json"
    out_path.write_text(thresholds.model_dump_json(indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved calibrated thresholds -> {out_path} (backbone={backbone}, visual_only={visual_only})")
    print(f"  Single-stage threshold (<= {args.target_fpr*100:.1f}% FPR): {single_thr:.4f}")
    print(f"  Cascade band [t_low, t_high]: [{t_low:.4f}, {t_high:.4f}]")
    print(
        f"  Routing: auto_auth={thresholds.expected_auto_authentic_rate:.1f}% | "
        f"escalate_stage2={thresholds.expected_escalation_rate:.1f}% | "
        f"auto_tamp={thresholds.expected_auto_tampered_rate:.1f}%"
    )
    print(f"  Val clean:    AUC={clean_summary.roc_auc}, Rec@5%FPR={clean_summary.recall_at_5pct_fpr}, FPR={clean_summary.fpr_at_selected_threshold}")
    if deg_summary is not None:
        print(f"  Val degraded: AUC={deg_summary.roc_auc}, Rec@5%FPR={deg_summary.recall_at_5pct_fpr}, FPR={deg_summary.fpr_at_selected_threshold}")


if __name__ == "__main__":
    main()
