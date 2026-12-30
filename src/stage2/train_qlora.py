"""QLoRA fine-tuning script for Stage 2 Qwen/Qwen3-VL-8B-Instruct on a single 24GB GPU (L4)."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from dotenv import load_dotenv
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage1.dataset import resolve_checkpoint_dir, resolve_data_dir
from src.stage2.dataset import (
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    DEFAULT_STAGE2_MODEL,
    Qwen3VLDataCollator,
    Stage2VLMDataset,
    load_qwen3vl_processor,
)

LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            moved[k] = v.to(device, non_blocking=True)
        else:
            moved[k] = v
    return moved


@torch.inference_mode()
def evaluate_val_loss(
    model: Any,
    val_loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for batch in tqdm(val_loader, desc="Eval [val]", unit="batch", leave=False):
        batch = _move_batch_to_device(batch, device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            outputs = model(**batch)
            loss = outputs.loss
        total_loss += float(loss.detach().cpu())
        n_batches += 1
    return total_loss / max(1, n_batches)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen3-VL-8B-Instruct with 4-bit QLoRA for document forgery verdicts."
    )
    parser.add_argument("--model-name", type=str, default=DEFAULT_STAGE2_MODEL)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--min-pixels", type=int, default=DEFAULT_MIN_PIXELS)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--aug-profile", choices=["mild", "none"], default="mild")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=None, help="Optional optimizer-step cap (e.g., --max-steps 2).")
    parser.add_argument("--eval-limit", type=int, default=None, help="Optional cap on val samples per epoch.")
    parser.add_argument("--resume", type=Path, default=None, help="Optional existing LoRA adapter dir to resume.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    args = parse_args()
    set_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Stage 2 QLoRA training requires a CUDA GPU (e.g., GCP L4 24GB). "
            "Run this script on your GPU VM with requirements-gpu.txt installed."
        )

    # Lazy GPU-only imports so --help works cleanly on local CPU dev machines.
    import bitsandbytes as bnb
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForImageTextToText,
        BitsAndBytesConfig,
        get_cosine_schedule_with_warmup,
    )

    data_dir = resolve_data_dir(args.data_dir)
    output_dir = resolve_checkpoint_dir(args.output_dir, default_subdir="stage2_qwen3vl_lora")
    last_dir = output_dir / "last_adapter"
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_limit = args.eval_limit
    if args.max_steps is not None and eval_limit is None:
        eval_limit = 8

    print(
        f"Stage 2 QLoRA training | model={args.model_name} | epochs={args.epochs} | "
        f"bs={args.batch_size}x{args.grad_accum_steps} | lr={args.learning_rate} | "
        f"max_pixels={args.max_pixels} | max_steps={args.max_steps} | seed={args.seed}"
    )

    processor = load_qwen3vl_processor(
        model_name_or_path=args.model_name,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )

    train_ds = Stage2VLMDataset.from_split(
        data_dir=data_dir,
        split="train",
        augment=(args.aug_profile != "none"),
        aug_profile=args.aug_profile,
    )
    val_ds = Stage2VLMDataset.from_split(
        data_dir=data_dir,
        split="val",
        limit=eval_limit,
        augment=False,
    )
    print(f"Loaded train={len(train_ds)} | val={len(val_ds)}")

    collator = Qwen3VLDataCollator(processor)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=True,
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base_model = AutoModelForImageTextToText.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(
        base_model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    if args.resume is not None:
        print(f"Resuming LoRA adapter from {args.resume}")
        model = PeftModel.from_pretrained(base_model, str(args.resume), is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGET_MODULES,
        )
        model = get_peft_model(base_model, lora_config)

    model.print_trainable_parameters()

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum_steps)
    total_steps = args.max_steps if args.max_steps is not None else steps_per_epoch * args.epochs
    warmup_steps = max(1, int(round(total_steps * args.warmup_ratio)))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.PagedAdamW8bit(
        trainable_params,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max(1, total_steps),
    )

    device = torch.device("cuda:0")
    best_val_loss = float("inf")
    global_step = 0
    history: list[dict[str, Any]] = []

    config_out: dict[str, Any] = {
        "model_name": args.model_name,
        "min_pixels": args.min_pixels,
        "max_pixels": args.max_pixels,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": LORA_TARGET_MODULES,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "aug_profile": args.aug_profile,
        "seed": args.seed,
        "max_steps": args.max_steps,
    }

    stop_training = False
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_micro = 0
        n_batches = len(train_loader)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [train]", unit="batch")
        for micro_step, batch in enumerate(pbar, start=1):
            batch = _move_batch_to_device(batch, device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model(**batch)
                loss = outputs.loss

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, step {global_step}: {loss.item()}")

            (loss / args.grad_accum_steps).backward()
            running_loss += float(loss.detach().cpu())
            n_micro += 1

            is_update = (micro_step % args.grad_accum_steps == 0) or (micro_step == n_batches)
            if is_update:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                lr_now = float(scheduler.get_last_lr()[0])
                pbar.set_postfix(step=global_step, loss=f"{loss.item():.4f}", lr=f"{lr_now:.2e}")

                if args.max_steps is not None and global_step >= args.max_steps:
                    stop_training = True
                    break

        train_loss = running_loss / max(1, n_micro)
        val_loss = evaluate_val_loss(model, val_loader, device)
        print(
            f"Epoch {epoch}/{args.epochs} (step {global_step}) | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f}"
        )
        history.append(
            {
                "epoch": epoch,
                "global_step": global_step,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
            }
        )

        # Always save latest adapter for safe resumption
        last_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(last_dir))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(str(output_dir))
            processor.save_pretrained(str(output_dir))
            config_out["best_epoch"] = epoch
            config_out["best_val_loss"] = round(best_val_loss, 5)
            config_out["history"] = history
            (output_dir / "training_config.json").write_text(
                json.dumps(config_out, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"  -> Saved new best LoRA adapter + processor to {output_dir}")

        if stop_training:
            print(f"Reached --max-steps {args.max_steps}; stopping early.")
            break

    print(f"Training complete. Best val_loss={best_val_loss:.4f} -> {output_dir}")


if __name__ == "__main__":
    main()
