---
trigger: always_on
description: Core engineering standards, ML invariants, and local-vs-remote GPU conventions for the two-stage document forgery cascade MVP.
---

# Project Standards: Explainable Document Forgery Cascade

## 1. Architecture & Scope
- This repo implements a two-stage financial document forgery detection cascade:
  - **Stage 1 (`src/stage1/`):** Fast vision encoder (`SigLIP 2` or `EfficientNet-B3`) for low-latency triage.
  - **Stage 2 (`src/stage2/`):** `Qwen3-VL-8B-Instruct` with LoRA served via `vLLM` using structured JSON outputs.
  - **Serving & Demo (`src/api/`):** FastAPI inference service + minimal Streamlit UI.

## 2. Local Dev vs. Remote GPU (RunPod / Lightning.ai)
- **Strict dependency separation:** Never install CUDA-only packages (`vllm`, `bitsandbytes`, `unsloth`, `flash-attn`, CUDA `torch`) into the local CPU environment. Keep `requirements-local.txt` (data gen, evals, API, Streamlit) separate from `requirements-gpu.txt` (Stage 1/2 training, vLLM).
- **No hardcoded paths:** Resolve all data and checkpoint paths relative to the repo root or via environment variables (`DATA_DIR`, `CHECKPOINT_DIR`). Never hardcode `/Users/...` or `/workspace/...`.
- **Remote-ready training scripts:** All training scripts (`src/stage1/train.py`, `src/stage2/train_lora.py`) must accept CLI arguments or YAML configs, support resuming from checkpoints, set deterministic random seeds (`seed=42`), and save final LoRA adapters cleanly to `CHECKPOINT_DIR` for easy syncing back from RunPod or Lightning.ai.
- **Secrets & endpoints:** Always load `HF_TOKEN`, `VLLM_BASE_URL`, and frontier API keys from `.env` via `os.environ`. Never hardcode keys or commit `.env`.

## 3. Data & Anti-Leakage Invariants
- Never mix `train`, `val`, and `test` splits. Split assignment in `data/metadata.jsonl` is the single source of truth.
- Never apply horizontal flips during Stage 1 or Stage 2 image augmentation (mirrored financial documents are unrealistic).
- Keep `data/adversarial/` strictly held out for evaluation—never include degraded/JPEG-recompressed test images in training.

## 4. Schemas & Structured Outputs
- Always use **Pydantic v2** (`BaseModel`) for all API contracts, Stage 2 VLM outputs, and eval records.
- Stage 2 VLM responses must strictly conform to:
  - `verdict`: `Literal["authentic", "tampered"]`
  - `confidence`: `float` (0.0 to 1.0)
  - `tamper_type`: `Literal["none", "arithmetic_mismatch", "font_mismatch", "numeric_splice", "ai_inpainting"]`
  - `suspected_region`: `str`
  - `explanation`: `str`

## 5. Evaluation & Observability
- Every evaluation run in `src/eval/` must log and report:
  1. Tampered F1, Recall, and **False Positive Rate (FPR)**
  2. ROC-AUC (where continuous scores exist)
  3. JSON schema validity rate (%)
  4. Latency (mean and **p95 ms**)
  5. Estimated cost per 10,000 documents
- Always evaluate on both the clean `test` split and the `adversarial` split separately so robustness drops are visible.
