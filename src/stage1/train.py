"""Train Stage 1 SigLIP 2 vision-encoder triage classifier."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage1.dataset import (
    DEFAULT_MODEL_NAME,
    SUBTYPE_LABELS,
    DocumentForgeryDataset,
    load_image_processor,
    load_split_records,
    resolve_checkpoint_dir,
    resolve_data_dir,
)
from src.stage1.model import SigLIP2ForgeryClassifier


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(cli_device: Optional[str] = None) -> torch.device:
    if cli_device:
        return torch.device(cli_device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_val_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    subtype_true: np.ndarray,
    subtype_pred: np.ndarray,
    avg_loss: float,
) -> dict[str, Optional[float]]:
    metrics: dict[str, Optional[float]] = {
        "val_loss": round(float(avg_loss), 5),
        "val_roc_auc": None,
        "val_recall_at_5pct_fpr": None,
        "val_fpr_at_0_5": None,
        "val_subtype_acc": round(float((subtype_true == subtype_pred).mean()), 4),
    }

    preds_05 = (probs >= 0.5).astype(int)
    neg_mask = y_true == 0
    if int(neg_mask.sum()) > 0:
        metrics["val_fpr_at_0_5"] = round(float(((preds_05 == 1) & neg_mask).sum() / neg_mask.sum()), 4)

    if len(set(y_true.tolist())) == 2:
        metrics["val_roc_auc"] = round(float(roc_auc_score(y_true, probs)), 4)
        fpr_arr, tpr_arr, _ = roc_curve(y_true, probs)
        valid = fpr_arr <= 0.05
        if np.any(valid):
            metrics["val_recall_at_5pct_fpr"] = round(float(np.max(tpr_arr[valid])), 4)
        else:
            metrics["val_recall_at_5pct_fpr"] = 0.0

    return metrics


def _ranking_key(metrics: dict[str, Optional[float]]) -> tuple[float, float, float]:
    rec5 = metrics.get("val_recall_at_5pct_fpr")
    auc = metrics.get("val_roc_auc")
    loss = metrics.get("val_loss")
    if rec5 is not None and auc is not None:
        return (rec5, auc, -(loss if loss is not None else 1e9))
    return (-1.0, -1.0, -(loss if loss is not None else 1e9))


def build_optimizer_and_scheduler(
    model: SigLIP2ForgeryClassifier,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
    remaining_epochs: int,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    groups = model.get_param_groups(
        backbone_lr=backbone_lr,
        head_lr=head_lr,
        weight_decay=weight_decay,
    )
    optimizer = torch.optim.AdamW(groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, remaining_epochs),
    )
    return optimizer, scheduler


def save_checkpoint(
    path: Path,
    model: SigLIP2ForgeryClassifier,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    best_key: tuple[float, float, float],
    metrics: dict[str, Optional[float]],
    config: dict[str, Any],
) -> None:
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "backbone_frozen": model.is_backbone_frozen(),
        "best_key": list(best_key),
        "metrics": metrics,
        "config": config,
    }
    torch.save(payload, path)


@torch.inference_mode()
def evaluate_epoch(
    model: SigLIP2ForgeryClassifier,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
    bce_loss_fn: nn.Module,
    ce_loss_fn: nn.Module,
    subtype_loss_weight: float,
) -> dict[str, Optional[float]]:
    model.eval()
    total_loss = 0.0
    n_samples = 0
    y_true_all: list[np.ndarray] = []
    probs_all: list[np.ndarray] = []
    sub_true_all: list[np.ndarray] = []
    sub_pred_all: list[np.ndarray] = []

    for pixel_values, binary_labels, subtype_labels, _doc_ids in loader:
        pixel_values = pixel_values.to(device, non_blocking=True)
        binary_labels = binary_labels.to(device, non_blocking=True)
        subtype_labels = subtype_labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            outputs = model(pixel_values)
            loss_bin = bce_loss_fn(outputs["binary_logit"], binary_labels)
            loss_sub = ce_loss_fn(outputs["subtype_logits"], subtype_labels)
            loss = loss_bin + subtype_loss_weight * loss_sub

        batch_size = int(binary_labels.size(0))
        total_loss += float(loss.detach().cpu()) * batch_size
        n_samples += batch_size

        probs = torch.sigmoid(outputs["binary_logit"].float()).cpu().numpy()
        sub_pred = outputs["subtype_logits"].float().argmax(dim=-1).cpu().numpy()
        y_true_all.append(binary_labels.cpu().numpy().astype(int))
        probs_all.append(probs)
        sub_true_all.append(subtype_labels.cpu().numpy().astype(int))
        sub_pred_all.append(sub_pred.astype(int))

    avg_loss = total_loss / max(1, n_samples)
    return compute_val_metrics(
        y_true=np.concatenate(y_true_all),
        probs=np.concatenate(probs_all),
        subtype_true=np.concatenate(sub_true_all),
        subtype_pred=np.concatenate(sub_pred_all),
        avg_loss=avg_loss,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Stage 1 SigLIP 2 forgery triage classifier.")
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--subtype-loss-weight", type=float, default=0.3)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument(
        "--pos-weight",
        type=str,
        default="auto",
        help="Positive class weight for BCEWithLogitsLoss ('auto' = n_neg/n_pos, 'none', or float).",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", type=Path, default=None, help="Path to checkpoint (.pt) to resume from.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 1-epoch verification pass (4 train + 4 val samples, batch_size=2).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if args.smoke_test:
        args.epochs = 1
        args.batch_size = 2
        args.num_workers = 0
        default_subdir = "stage1_siglip2_smoke"
        train_limit: Optional[int] = 4
        val_limit: Optional[int] = 4
    else:
        default_subdir = "stage1_siglip2"
        train_limit = None
        val_limit = None

    data_dir = resolve_data_dir(args.data_dir)
    output_dir = resolve_checkpoint_dir(args.output_dir, default_subdir=default_subdir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = select_device(args.device)
    use_bf16 = device.type == "cuda"
    print(f"Stage 1 training device={device}, bf16_autocast={use_bf16}, seed={args.seed}")

    train_records = load_split_records(data_dir, split="train", limit=train_limit)
    val_records = load_split_records(data_dir, split="val", limit=val_limit)

    n_pos = sum(1 for r in train_records if r.label == "tampered")
    n_neg = len(train_records) - n_pos
    if args.pos_weight.lower() == "auto":
        pos_weight_val: Optional[float] = (n_neg / n_pos) if n_pos > 0 else 1.0
    elif args.pos_weight.lower() == "none":
        pos_weight_val = None
    else:
        pos_weight_val = float(args.pos_weight)
    print(
        f"Loaded train={len(train_records)} (neg={n_neg}, pos={n_pos}, pos_weight={pos_weight_val}) | "
        f"val={len(val_records)}"
    )

    processor = load_image_processor(args.model_name)
    train_ds = DocumentForgeryDataset(
        records=train_records,
        data_dir=data_dir,
        processor=processor,
        use_adversarial=False,
        augment=True,
    )
    val_ds = DocumentForgeryDataset(
        records=val_records,
        data_dir=data_dir,
        processor=processor,
        use_adversarial=False,
        augment=False,
    )

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    model = SigLIP2ForgeryClassifier(
        model_name=args.model_name,
        num_subtypes=len(SUBTYPE_LABELS),
        dropout=args.dropout,
        pretrained=True,
    ).to(device)

    pos_weight_tensor = (
        torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
        if pos_weight_val is not None
        else None
    )
    bce_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    ce_loss_fn = nn.CrossEntropyLoss()

    config: dict[str, Any] = {
        "model_name": args.model_name,
        "subtype_labels": list(SUBTYPE_LABELS),
        "dropout": args.dropout,
        "backbone_lr": args.backbone_lr,
        "head_lr": args.head_lr,
        "weight_decay": args.weight_decay,
        "subtype_loss_weight": args.subtype_loss_weight,
        "freeze_backbone_epochs": args.freeze_backbone_epochs,
        "pos_weight": round(pos_weight_val, 6) if pos_weight_val is not None else None,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "seed": args.seed,
        "smoke_test": args.smoke_test,
    }

    start_epoch = 1
    best_key: tuple[float, float, float] = (-1.0, -1.0, -1e9)
    best_metrics: dict[str, Optional[float]] = {}

    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        if ckpt.get("backbone_frozen", False):
            model.freeze_backbone()
        else:
            model.unfreeze_backbone()
        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_key = tuple(float(x) for x in ckpt.get("best_key", [-1.0, -1.0, -1e9]))  # type: ignore[assignment]
        optimizer, scheduler = build_optimizer_and_scheduler(
            model=model,
            backbone_lr=args.backbone_lr,
            head_lr=args.head_lr,
            weight_decay=args.weight_decay,
            remaining_epochs=max(1, args.epochs - start_epoch + 1),
        )
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        print(f"Resumed from {args.resume} at epoch {start_epoch} (best_key={best_key})")
    else:
        if args.freeze_backbone_epochs > 0:
            model.freeze_backbone()
            print(f"Freezing vision backbone for warmup epochs 1..{args.freeze_backbone_epochs}")
            initial_sched_epochs = min(args.freeze_backbone_epochs, args.epochs)
        else:
            model.unfreeze_backbone()
            initial_sched_epochs = args.epochs
        optimizer, scheduler = build_optimizer_and_scheduler(
            model=model,
            backbone_lr=args.backbone_lr,
            head_lr=args.head_lr,
            weight_decay=args.weight_decay,
            remaining_epochs=initial_sched_epochs,
        )

    best_path = output_dir / "best.pt"
    last_path = output_dir / "last.pt"
    config_path = output_dir / "config.json"

    for epoch in range(start_epoch, args.epochs + 1):
        if model.is_backbone_frozen() and epoch > args.freeze_backbone_epochs:
            print(f"Epoch {epoch}: unfreezing vision backbone (backbone_lr={args.backbone_lr}, head_lr={args.head_lr})")
            model.unfreeze_backbone()
            optimizer, scheduler = build_optimizer_and_scheduler(
                model=model,
                backbone_lr=args.backbone_lr,
                head_lr=args.head_lr,
                weight_decay=args.weight_decay,
                remaining_epochs=max(1, args.epochs - epoch + 1),
            )

        model.train()
        running_loss = 0.0
        n_seen = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [train]", unit="batch")
        for pixel_values, binary_labels, subtype_labels, _doc_ids in pbar:
            pixel_values = pixel_values.to(device, non_blocking=True)
            binary_labels = binary_labels.to(device, non_blocking=True)
            subtype_labels = subtype_labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                outputs = model(pixel_values)
                loss_bin = bce_loss_fn(outputs["binary_logit"], binary_labels)
                loss_sub = ce_loss_fn(outputs["subtype_logits"], subtype_labels)
                loss = loss_bin + args.subtype_loss_weight * loss_sub

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss detected at epoch {epoch}: {loss.item()}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            batch_size = int(binary_labels.size(0))
            running_loss += float(loss.detach().cpu()) * batch_size
            n_seen += batch_size
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                bin=f"{loss_bin.item():.4f}",
                sub=f"{loss_sub.item():.4f}",
            )

        scheduler.step()
        train_loss = running_loss / max(1, n_seen)

        val_metrics = evaluate_epoch(
            model=model,
            loader=val_loader,
            device=device,
            use_bf16=use_bf16,
            bce_loss_fn=bce_loss_fn,
            ce_loss_fn=ce_loss_fn,
            subtype_loss_weight=args.subtype_loss_weight,
        )
        print(
            f"Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['val_loss']} | val_roc_auc={val_metrics['val_roc_auc']} | "
            f"val_rec@5%fpr={val_metrics['val_recall_at_5pct_fpr']} | "
            f"val_fpr@0.5={val_metrics['val_fpr_at_0_5']} | "
            f"val_sub_acc={val_metrics['val_subtype_acc']}"
        )

        save_checkpoint(
            path=last_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_key=best_key,
            metrics=val_metrics,
            config=config,
        )

        cur_key = _ranking_key(val_metrics)
        if cur_key > best_key:
            best_key = cur_key
            best_metrics = dict(val_metrics)
            save_checkpoint(
                path=best_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_key=best_key,
                metrics=val_metrics,
                config=config,
            )
            config_out = dict(config)
            config_out["best_epoch"] = epoch
            config_out["best_val_metrics"] = best_metrics
            config_path.write_text(json.dumps(config_out, indent=2) + "\n", encoding="utf-8")
            print(f"  -> Saved new best checkpoint to {best_path}")

    print(f"Training complete. Best checkpoint: {best_path} | Config: {config_path}")


if __name__ == "__main__":
    main()
