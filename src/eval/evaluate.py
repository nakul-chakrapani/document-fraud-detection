"""CLI evaluation runner for document forgery detection predictors."""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.metrics import SplitMetrics, compute_metrics, format_markdown_table
from src.eval.predictors import (
    BasePredictor,
    GeminiFrontierPredictor,
    OpenAIPredictor,
    PredictionResult,
)
from src.schemas import DocumentMetadata

CLASS_ORDER = (
    "none",
    "arithmetic_mismatch",
    "font_mismatch",
    "numeric_splice",
    "ai_inpainting",
)
DIFFICULTY_ORDER = ("easy", "medium", "hard")
DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-4-hydrogen",
    "openai": "gpt-6-luna",
    "stage1": "stage1_effnet_b3",
    "stage2": "stage2_qwen3vl_lora",
}


class EvaluationSummary(BaseModel):
    """Top-level JSON summary written to results/{run_name}_summary.json."""

    run_name: str
    predictor: str
    model: str
    timestamp_utc: str
    limit: Optional[int] = None
    data_dir: str
    splits: dict[str, SplitMetrics] = Field(default_factory=dict)


def resolve_data_dir(cli_dir: Optional[Path]) -> Path:
    if cli_dir is not None:
        return cli_dir.expanduser().resolve()
    env_dir = os.environ.get("DATA_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return REPO_ROOT / "data"


def resolve_results_dir(cli_dir: Optional[Path]) -> Path:
    if cli_dir is not None:
        return cli_dir.expanduser().resolve()
    return REPO_ROOT / "results"


def select_stratified_subset(records: list[DocumentMetadata], limit: int) -> list[DocumentMetadata]:
    """Select up to `limit` records via deterministic round-robin across tamper classes."""
    if limit >= len(records):
        return records
    if limit <= 0:
        raise ValueError("--limit must be positive.")

    buckets: dict[str, list[DocumentMetadata]] = defaultdict(list)
    for rec in sorted(records, key=lambda r: r.doc_id):
        buckets[rec.tamper_type].append(rec)

    # Round-robin difficulties inside each tampered class so small --limit slices cover tiers
    for key, items in buckets.items():
        if key == "none":
            continue
        diff_groups: dict[str, list[DocumentMetadata]] = defaultdict(list)
        for item in items:
            diff_groups[item.difficulty].append(item)
        interleaved: list[DocumentMetadata] = []
        d_idx = 0
        while len(interleaved) < len(items):
            added = False
            for d_name in DIFFICULTY_ORDER:
                group = diff_groups.get(d_name, [])
                if d_idx < len(group):
                    interleaved.append(group[d_idx])
                    added = True
            if not added:
                # Include any unexpected difficulty labels safely
                for d_name in sorted(diff_groups):
                    if d_name in DIFFICULTY_ORDER:
                        continue
                    group = diff_groups[d_name]
                    if d_idx < len(group):
                        interleaved.append(group[d_idx])
                        added = True
            if not added:
                break
            d_idx += 1
        buckets[key] = interleaved

    ordered_keys = [k for k in CLASS_ORDER if k in buckets] + [
        k for k in sorted(buckets) if k not in CLASS_ORDER
    ]
    selected: list[DocumentMetadata] = []
    idx = 0
    while len(selected) < limit:
        added_any = False
        for key in ordered_keys:
            if len(selected) >= limit:
                break
            if idx < len(buckets[key]):
                selected.append(buckets[key][idx])
                added_any = True
        if not added_any:
            break
        idx += 1

    return sorted(selected, key=lambda r: r.doc_id)


def load_test_metadata(data_dir: Path, limit: Optional[int] = None) -> list[DocumentMetadata]:
    meta_path = data_dir / "metadata.jsonl"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")

    test_records: list[DocumentMetadata] = []
    with meta_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = DocumentMetadata.model_validate_json(line)
            if rec.split == "test":
                test_records.append(rec)

    if not test_records:
        raise ValueError(f"No test-split records found in {meta_path}")

    test_records.sort(key=lambda r: r.doc_id)
    if limit is not None:
        return select_stratified_subset(test_records, limit)
    return test_records


def load_existing_predictions(
    jsonl_path: Path,
    valid_doc_ids: set[str],
) -> tuple[dict[str, PredictionResult], bool]:
    """Load already-saved predictions from a JSONL file for safe resumption.

    Returns (existing_by_id, needs_repair) where needs_repair is True if any
    line was malformed or the file did not end with a newline.
    """
    if not jsonl_path.is_file():
        return {}, False

    existing: dict[str, PredictionResult] = {}
    needs_repair = False
    raw_bytes = jsonl_path.read_bytes()
    if raw_bytes and not raw_bytes.endswith(b"\n"):
        needs_repair = True

    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                pred = PredictionResult.model_validate_json(line)
            except (ValidationError, ValueError) as exc:
                needs_repair = True
                print(
                    f"Warning: skipping malformed line {line_no} in {jsonl_path}: {exc}",
                    file=sys.stderr,
                )
                continue
            if pred.doc_id in valid_doc_ids:
                existing[pred.doc_id] = pred
    return existing, needs_repair


def repair_jsonl(jsonl_path: Path, records: dict[str, PredictionResult]) -> None:
    """Atomically rewrite JSONL with valid newline-terminated records before appending."""
    tmp_path = jsonl_path.with_suffix(jsonl_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for pred in records.values():
            fh.write(pred.model_dump_json() + "\n")
        fh.flush()
    tmp_path.replace(jsonl_path)


def build_predictor(args: argparse.Namespace) -> BasePredictor:
    if args.predictor == "gemini":
        return GeminiFrontierPredictor(
            model=args.model,
            input_cost_per_1m=args.input_cost_per_1m,
            output_cost_per_1m=args.output_cost_per_1m,
        )
    if args.predictor == "openai":
        return OpenAIPredictor(
            model=args.model,
            input_cost_per_1m=args.input_cost_per_1m,
            output_cost_per_1m=args.output_cost_per_1m,
        )
    if args.predictor == "stage1":
        from src.eval.stage1_predictor import Stage1Predictor

        ckpt_path = args.checkpoint or (REPO_ROOT / "checkpoints" / "stage1_effnet_b3" / "best.pt")
        return Stage1Predictor(
            checkpoint_path=ckpt_path,
            thresholds_path=args.thresholds,
            device=args.device,
        )
    if args.predictor == "stage2":
        from src.eval.stage2_predictor import Stage2Predictor

        ckpt_path = args.checkpoint or (REPO_ROOT / "checkpoints" / "stage2_qwen3vl_lora")
        return Stage2Predictor(
            checkpoint_path=ckpt_path,
            base_model=args.base_model,
        )
    raise ValueError(f"Unsupported provider: {args.predictor}")


def default_run_name(predictor: str, model: str, limit: Optional[int]) -> str:
    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "-", model).strip("-")
    if limit is not None:
        return f"{safe_model}_limit{limit}"
    return safe_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a document forgery detector on held-out clean and adversarial test splits."
    )
    parser.add_argument(
        "--provider",
        "--predictor",
        dest="predictor",
        choices=["gemini", "openai", "stage1", "stage2"],
        default="gemini",
        help="Model provider backend to evaluate.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name (defaults: 'gemini-4-hydrogen', 'gpt-6-luna', 'stage1_effnet_b3', 'stage2_qwen3vl_lora').",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["clean", "adversarial"],
        default=["clean", "adversarial"],
        help="Evaluation splits to run.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional stratified cap on test documents (for quick smoke tests).",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Output filename prefix under results/.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Override DATA_DIR.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Override output results directory.",
    )
    parser.add_argument(
        "--input-cost-per-1m",
        type=float,
        default=None,
        help="Optional override for input token pricing (USD per 1M tokens).",
    )
    parser.add_argument(
        "--output-cost-per-1m",
        type=float,
        default=None,
        help="Optional override for output token pricing (USD per 1M tokens).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing per-split JSONL files instead of resuming from saved doc_ids.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of concurrent worker threads for API calls (e.g., 4-5 for Gemini API).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to Stage 1 checkpoint (.pt) when --provider stage1.",
    )
    parser.add_argument(
        "--thresholds",
        type=Path,
        default=None,
        help="Optional path to Stage 1 thresholds.json (defaults beside --checkpoint).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional torch device override for Stage 1 (cuda/mps/cpu).",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="Optional base HF model override for Stage 2 Qwen3-VL.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    args = parse_args()

    if args.workers < 1:
        raise ValueError("--workers must be >= 1.")

    if args.model is None:
        if args.predictor == "stage1" and args.checkpoint is not None:
            args.model = args.checkpoint.expanduser().resolve().parent.name
        elif args.predictor == "stage2" and args.checkpoint is not None:
            resolved_ckpt = args.checkpoint.expanduser().resolve()
            args.model = resolved_ckpt.name if resolved_ckpt.is_dir() else resolved_ckpt.parent.name
        else:
            args.model = DEFAULT_MODELS[args.predictor]

    data_dir = resolve_data_dir(args.data_dir)
    results_dir = resolve_results_dir(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    run_name = args.run_name or default_run_name(args.predictor, args.model, args.limit)
    test_records = load_test_metadata(data_dir=data_dir, limit=args.limit)
    predictor = build_predictor(args)

    metrics_by_split: dict[str, SplitMetrics] = {}

    target_ids = {rec.doc_id for rec in test_records}

    for split in args.splits:
        out_jsonl = results_dir / f"{run_name}_{split}.jsonl"
        if args.overwrite:
            predictions_by_id: dict[str, PredictionResult] = {}
            file_mode = "w"
        else:
            predictions_by_id, needs_repair = load_existing_predictions(out_jsonl, target_ids)
            if needs_repair:
                repair_jsonl(out_jsonl, predictions_by_id)
            file_mode = "a"
            if predictions_by_id:
                print(
                    f"Resuming [{split}]: skipping {len(predictions_by_id)} / {len(test_records)} "
                    f"already saved doc_ids in {out_jsonl}"
                )

        pending_jobs: list[tuple[DocumentMetadata, Path]] = []
        for rec in test_records:
            if rec.doc_id in predictions_by_id:
                continue
            if split == "clean":
                img_path = data_dir / rec.image_path
            else:
                if not rec.adversarial_image_path:
                    raise ValueError(
                        f"Test record {rec.doc_id} is missing adversarial_image_path."
                    )
                img_path = data_dir / rec.adversarial_image_path
            if not img_path.is_file():
                raise FileNotFoundError(f"Image not found for {rec.doc_id} ({split}): {img_path}")
            pending_jobs.append((rec, img_path))

        with out_jsonl.open(file_mode, encoding="utf-8") as fh:
            if args.workers == 1 or len(pending_jobs) <= 1:
                for rec, img_path in tqdm(pending_jobs, desc=f"Evaluating [{split}]", unit="doc"):
                    pred = predictor.predict(image_path=img_path, doc_id=rec.doc_id)
                    predictions_by_id[rec.doc_id] = pred
                    fh.write(pred.model_dump_json() + "\n")
                    fh.flush()
            else:
                with ThreadPoolExecutor(max_workers=args.workers) as executor:
                    future_to_doc = {
                        executor.submit(predictor.predict, img_path, rec.doc_id): rec.doc_id
                        for rec, img_path in pending_jobs
                    }
                    try:
                        for future in tqdm(
                            as_completed(future_to_doc),
                            total=len(future_to_doc),
                            desc=f"Evaluating [{split}] ({args.workers}w)",
                            unit="doc",
                        ):
                            pred = future.result()
                            predictions_by_id[pred.doc_id] = pred
                            fh.write(pred.model_dump_json() + "\n")
                            fh.flush()
                    except BaseException:
                        for fut in future_to_doc:
                            fut.cancel()
                        raise

        predictions = [predictions_by_id[rec.doc_id] for rec in test_records]
        split_metrics = compute_metrics(
            metadata=test_records,
            predictions=predictions,
            split_name=split,
        )
        metrics_by_split[split] = split_metrics
        print(f"Saved raw predictions -> {out_jsonl}")

    table_md = format_markdown_table(metrics_by_split)
    print(f"\n### Evaluation Summary: `{run_name}`\n")
    print(table_md)

    summary = EvaluationSummary(
        run_name=run_name,
        predictor=args.predictor,
        model=args.model,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        limit=args.limit,
        data_dir=str(data_dir.relative_to(REPO_ROOT)) if data_dir.is_relative_to(REPO_ROOT) else data_dir.name,
        splits=metrics_by_split,
    )
    summary_path = results_dir / f"{run_name}_summary.json"
    summary_path.write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved summary JSON -> {summary_path}")


if __name__ == "__main__":
    main()
