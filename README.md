# Explainable Financial Document Forgery Cascade

A two-stage, self-hosted financial document forgery detection cascade pairing fast low-latency visual triage with explainable multimodal reasoning and structured JSON outputs.

## Architecture
- **Stage 1 (`src/stage1/`):** Fast vision encoder (`SigLIP 2` or `EfficientNet-B3`) for low-latency triage and escalation scoring.
- **Stage 2 (`src/stage2/`):** `Qwen3-VL-8B-Instruct` with LoRA served via `vLLM` enforcing strict Pydantic v2 JSON verdicts (`verdict`, `confidence`, `tamper_type`, `suspected_region`, `explanation`).
- **Evaluation Harness (`src/eval/`):** Unified CLI comparing frontier cloud VLM baselines (`gemini-3.5-flash-lite`, `gemini-4-hydrogen`, etc.) against local Stage 1 / Stage 2 / cascade predictors on clean and degraded adversarial splits.
- **Serving & Demo (`src/api/`):** FastAPI inference service + minimal Streamlit UI.

## Hardened Synthetic Benchmark (`src/data_gen/generate_docs.py`)
Documents (50% paystubs, 50% commercial invoices) are rendered via headless Chromium + Faker + exact `Decimal` arithmetic across randomized corporate themes, fonts, and benign real-world clutter (status stamps/watermarks like `PAID`, `COPY`, `DIRECT DEPOSIT`, optional invoice discounts, variable table depths).

- **Class distribution (40% authentic / 60% tampered):**
  - `40%` `none` (authentic)
  - `15%` `arithmetic_mismatch` (easy final-total inflation, medium subtle delta, hard upstream row/tax math error where bottom summaries reconcile)
  - `15%` `font_mismatch` (easy cross-category swap, medium same-category lookalike swap, hard mid-table lookalike font edit; all math-consistent)
  - `15%` `numeric_splice` (easy single-field splice; medium/hard **math-consistent multi-field splices** with feathered seams and subtle noise/JPEG residuals)
  - `15%` `ai_inpainting` (easy local fill smoothing; medium/hard **math-consistent multi-field** texture smoothing, mottling, and faint halo/chromatic fringe artifacts)
- **Difficulty tiers (within each tampered class):** `30% easy` / `35% medium` / `35% hard`.
- **Splits (`data/metadata.jsonl`):** `70% train` / `15% val` / `15% test`, stratified across `(doc_type, tamper_type, difficulty)` with zero split leakage.
- **Held-out adversarial split (`data/adversarial/`):** Generated **only for `test` documents** (50% `office_scan` with mild rotation/blur/noise + JPEG Q60–75; 50% `mobile_photo` with stronger rotation, uneven lighting/shadow gradient, blur/noise + JPEG Q45–65). Horizontal flips are never applied.

## Evaluation Methodology & Class Prevalence Note
We intentionally use a **40% authentic / 60% tampered** split so each of the 4 forgery categories accounts for `15%` of the dataset—giving strong training signal per class and stable subtype/difficulty recall estimates on the held-out test set.

> **Important:** Because **60%** of the evaluation set is tampered, raw **Precision** looks artificially high compared to production fintech/underwriting pipelines where true fraud prevalence is typically **1–5%**. Accordingly, our headline evaluation metrics are:
> - **False Positive Rate (FPR)**
> - **Recall @ 5% FPR** (from the ROC curve)
> - **ROC-AUC**
>
> Every run evaluates **`clean`** and **`adversarial`** splits separately and logs subtype recall, difficulty-tier recall (`easy` / `medium` / `hard`), JSON schema validity %, mean & p95 latency (ms), and estimated cost per 10,000 documents.

## Quickstart (Local CPU Dev)
```bash
# 1. Activate local venv & install CPU dependencies (no CUDA packages locally)
source .venv/bin/activate
pip install -r requirements-local.txt
playwright install chromium

# 2. Generate the hardened 1,000-document benchmark
python src/data_gen/generate_docs.py --n-docs 1000 --seed 42

# 3. Add your API key to .env (gitignored)
echo "GEMINI_API_KEY=<your_key>" > .env

# 4. Smoke test (stratified 10-doc slice covering all 5 classes & difficulty tiers)
python src/eval/evaluate.py --predictor gemini --model gemini-3.5-flash-lite --splits clean adversarial --limit 10
python src/eval/evaluate.py --predictor gemini --model gemini-4-hydrogen --splits clean adversarial --limit 10

# 5. Full held-out test evaluation (150 clean + 150 adversarial docs)
python src/eval/evaluate.py --predictor gemini --model gemini-3.5-flash-lite --splits clean adversarial
python src/eval/evaluate.py --predictor gemini --model gemini-4-hydrogen --splits clean adversarial
```

## Environment Separation
- `requirements-local.txt`: data generation, evaluation harness, FastAPI, Streamlit (CPU only).
- `requirements-gpu.txt` (added in training phases): Stage 1/2 training and `vLLM` serving on RunPod / Lightning.ai.
- All paths are resolved relative to the repo root or via environment variables (`DATA_DIR`, `CHECKPOINT_DIR`).
