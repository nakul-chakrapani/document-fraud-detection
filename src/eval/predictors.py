"""Evaluation predictors and structured output wrappers for document forgery detection."""

from __future__ import annotations

import base64
import os
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.schemas import ForgeryVerdict

FORENSIC_SYSTEM_PROMPT = """You are a senior financial document forensics examiner.
Inspect the provided financial document image (paystub or commercial invoice) for tampering and return a strict JSON verdict.

CRITICAL: Sophisticated forgeries often reconcile ALL arithmetic so totals still add up. Do not mark a document authentic solely because the math balances—always audit BOTH visual forensics AND upstream row-level calculations.

Check all four forgery categories carefully:
1. Visual splices (tamper_type="numeric_splice"): Look at final totals AND interior rows (e.g., Bonus, Regular Pay, line items, Subtotal, Tax) for paste seams, feathered/rectangular tint mismatches, slight misalignment, scale jitter, or localized JPEG/noise residuals. Multi-field splices may be fully math-consistent.
2. Font or baseline mismatches (tamper_type="font_mismatch"): Compare font family (including subtle same-category lookalikes), font size, weight, letter spacing, vertical baseline alignment, and ink shade of BOTH final totals AND interior table cells against neighboring rows. Math is exact on font mismatches.
3. AI inpainting / generative fill (tamper_type="ai_inpainting"): Look around numeric values (totals and/or reconciled interior rows) for localized glyph softening, texture smoothing, background tone mottling, faint ringing halos, or subtle chromatic fringing typical of erase-and-inpaint edits. Multi-field inpainting may be fully math-consistent.
4. Arithmetic inconsistencies (tamper_type="arithmetic_mismatch"): Audit EVERY calculation explicitly, not just the final total.
   - Paystub: Verify Hours * Rate = Current for each row, sum earnings to Gross Pay, sum deductions to Total Deductions, verify Gross Pay - Total Deductions = Net Pay, and verify YTD columns.
   - Invoice: Verify Qty * Unit Price = Amount for EVERY line item, sum line items to Subtotal, verify Sales Tax = Subtotal * Tax Rate %, check any Discount subtraction or Shipping addition, and verify Subtotal + Sales Tax - Discount + Shipping = Amount Due / Grand Total.
5. If ALL row-level and summary arithmetic checks are exact AND every numeric field is visually, typographically, and texturally consistent (ignoring benign status stamps/watermarks like PAID, COPY, or DIRECT DEPOSIT), classify as verdict="authentic", tamper_type="none", suspected_region="none".

Set confidence (0.0 to 1.0) to reflect your calibrated probability that your predicted verdict is correct. Provide a concise explanation citing the specific arithmetic discrepancy or visual/font/inpainting anomaly observed."""

FORENSIC_USER_PROMPT = (
    "Inspect this financial document thoroughly—including interior line items and final totals—"
    "for visual splices, font/baseline mismatches, AI inpainting artifacts, and upstream or summary "
    "arithmetic inconsistencies. Return the JSON verdict."
)

# USD per 1,000,000 tokens: (input_cost_per_1m, output_cost_per_1m)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-helium": (1.50, 7.50),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-4-neon": (3.00, 15.00),
    "gemini-4-carbon": (4.00, 20.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6.1-terra": (1.00, 5.00),
}

TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}


class PredictionResult(BaseModel):
    """Per-document evaluation record capturing verdict, validity, latency, and cost."""

    doc_id: str = Field(..., description="Unique document identifier matching DocumentMetadata.")
    verdict_obj: Optional[ForgeryVerdict] = Field(
        default=None,
        description="Validated ForgeryVerdict if parsing succeeded, else None.",
    )
    schema_valid: bool = Field(..., description="Whether output strictly matched ForgeryVerdict.")
    latency_ms: float = Field(..., ge=0.0, description="End-to-end prediction latency in ms.")
    input_tokens: int = Field(default=0, ge=0, description="Prompt/input token count.")
    output_tokens: int = Field(default=0, ge=0, description="Output (incl. thinking) token count.")
    estimated_cost_usd: float = Field(default=0.0, ge=0.0, description="Estimated API cost in USD.")
    stage_used: str = Field(..., description="Cascade stage or predictor identifier.")
    error: Optional[str] = Field(default=None, description="Error details when prediction failed.")


class BasePredictor(ABC):
    """Abstract interface implemented by baseline, Stage 1, Stage 2, and cascade predictors."""

    @abstractmethod
    def predict(self, image_path: Path, doc_id: str) -> PredictionResult:
        """Run inference on a single document image and return a PredictionResult."""


def compute_token_cost_usd(
    input_tokens: int,
    output_tokens: int,
    input_cost_per_1m: float,
    output_cost_per_1m: float,
) -> float:
    return (input_tokens * input_cost_per_1m + output_tokens * output_cost_per_1m) / 1_000_000.0


def _infer_mime_type(image_path: Path) -> str:
    suffix = image_path.suffix.lower()
    if suffix == ".png":
        return "image/png"
    if suffix in (".jpg", ".jpeg"):
        return "image/jpeg"
    if suffix == ".webp":
        return "image/webp"
    raise ValueError(f"Unsupported image extension: {image_path.suffix}")


def _is_transient_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    try:
        from google.genai import errors as genai_errors

        if isinstance(exc, genai_errors.APIError):
            code = getattr(exc, "code", None)
            return code in TRANSIENT_HTTP_CODES
    except ImportError:
        pass
    return False


class GeminiFrontierPredictor(BasePredictor):
    """Frontier VLM baseline using Google GenAI SDK with strict JSON schema output."""

    def __init__(
        self,
        model: str = "gemini-4-hydrogen",
        api_key: Optional[str] = None,
        input_cost_per_1m: Optional[float] = None,
        output_cost_per_1m: Optional[float] = None,
    ) -> None:
        load_dotenv(REPO_ROOT / ".env")
        resolved_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not resolved_key:
            raise EnvironmentError(
                "GEMINI_API_KEY is not set. Add GEMINI_API_KEY=<your_key> to .env "
                "at the repository root or export it in your environment."
            )

        if input_cost_per_1m is None or output_cost_per_1m is None:
            if model not in MODEL_PRICING_PER_1M:
                raise ValueError(
                    f"No pricing registered for model '{model}'. "
                    "Pass input_cost_per_1m and output_cost_per_1m explicitly."
                )
            default_in, default_out = MODEL_PRICING_PER_1M[model]
            input_cost_per_1m = default_in if input_cost_per_1m is None else input_cost_per_1m
            output_cost_per_1m = default_out if output_cost_per_1m is None else output_cost_per_1m

        from google import genai
        from google.genai import types

        self._genai = genai
        self._types = types
        self._client = genai.Client(api_key=resolved_key)
        self.model = model
        self.input_cost_per_1m = float(input_cost_per_1m)
        self.output_cost_per_1m = float(output_cost_per_1m)
        self.stage_used = "frontier_gemini"

    @retry(
        retry=retry_if_exception(_is_transient_error),
        stop=stop_after_attempt(4),
        wait=wait_exponential_jitter(initial=1.0, max=30.0),
        reraise=True,
    )
    def _call_api(self, image_bytes: bytes, mime_type: str):
        config = self._types.GenerateContentConfig(
            system_instruction=FORENSIC_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=ForgeryVerdict,
            temperature=0.0,
        )
        return self._client.models.generate_content(
            model=self.model,
            contents=[
                self._types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                FORENSIC_USER_PROMPT,
            ],
            config=config,
        )

    def predict(self, image_path: Path, doc_id: str) -> PredictionResult:
        mime_type = _infer_mime_type(image_path)
        image_bytes = image_path.read_bytes()

        start = time.perf_counter()
        input_tokens = 0
        output_tokens = 0
        cost_usd = 0.0

        try:
            response = self._call_api(image_bytes=image_bytes, mime_type=mime_type)
            latency_ms = (time.perf_counter() - start) * 1000.0

            usage = getattr(response, "usage_metadata", None)
            if usage is not None:
                input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
                candidates_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
                thoughts_tokens = int(getattr(usage, "thoughts_token_count", 0) or 0)
                output_tokens = candidates_tokens + thoughts_tokens
                cost_usd = compute_token_cost_usd(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    input_cost_per_1m=self.input_cost_per_1m,
                    output_cost_per_1m=self.output_cost_per_1m,
                )

            raw_text = getattr(response, "text", None)
            if not raw_text:
                return PredictionResult(
                    doc_id=doc_id,
                    verdict_obj=None,
                    schema_valid=False,
                    latency_ms=round(latency_ms, 3),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    estimated_cost_usd=cost_usd,
                    stage_used=self.stage_used,
                    error="Empty response text from Gemini API.",
                )

            try:
                verdict_obj = ForgeryVerdict.model_validate_json(raw_text)
                return PredictionResult(
                    doc_id=doc_id,
                    verdict_obj=verdict_obj,
                    schema_valid=True,
                    latency_ms=round(latency_ms, 3),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    estimated_cost_usd=cost_usd,
                    stage_used=self.stage_used,
                    error=None,
                )
            except (ValidationError, ValueError) as parse_exc:
                return PredictionResult(
                    doc_id=doc_id,
                    verdict_obj=None,
                    schema_valid=False,
                    latency_ms=round(latency_ms, 3),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    estimated_cost_usd=cost_usd,
                    stage_used=self.stage_used,
                    error=f"Schema validation failed: {parse_exc}",
                )
        except Exception as exc:
            # Propagate non-transient API auth/model-not-found errors immediately on smoke tests
            from google.genai import errors as genai_errors

            if isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) in (400, 401, 403, 404):
                raise
            latency_ms = (time.perf_counter() - start) * 1000.0
            return PredictionResult(
                doc_id=doc_id,
                verdict_obj=None,
                schema_valid=False,
                latency_ms=round(latency_ms, 3),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                estimated_cost_usd=cost_usd,
                stage_used=self.stage_used,
                error=f"{type(exc).__name__}: {exc}",
            )


def _is_transient_openai_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    try:
        import openai

        if isinstance(
            exc,
            (
                openai.RateLimitError,
                openai.APITimeoutError,
                openai.APIConnectionError,
                openai.InternalServerError,
            ),
        ):
            return True
        if isinstance(exc, openai.APIStatusError):
            return exc.status_code == 429 or exc.status_code >= 500
    except ImportError:
        pass
    return False


class OpenAIPredictor(BasePredictor):
    """Frontier VLM baseline using OpenAI Responses API (Standard tier) with structured output."""

    def __init__(
        self,
        model: str = "gpt-6-luna",
        api_key: Optional[str] = None,
        input_cost_per_1m: Optional[float] = None,
        output_cost_per_1m: Optional[float] = None,
    ) -> None:
        load_dotenv(REPO_ROOT / ".env")
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not resolved_key:
            raise EnvironmentError(
                "OPENAI_API_KEY is not set. Add OPENAI_API_KEY=<your_key> to .env "
                "at the repository root or export it in your environment."
            )

        if input_cost_per_1m is None or output_cost_per_1m is None:
            if model not in MODEL_PRICING_PER_1M:
                raise ValueError(
                    f"No pricing registered for model '{model}'. "
                    "Pass input_cost_per_1m and output_cost_per_1m explicitly."
                )
            default_in, default_out = MODEL_PRICING_PER_1M[model]
            input_cost_per_1m = default_in if input_cost_per_1m is None else input_cost_per_1m
            output_cost_per_1m = default_out if output_cost_per_1m is None else output_cost_per_1m

        from openai import OpenAI

        # Disable SDK internal retries so tenacity owns the exact retry budget (up to 3 retries).
        self._client = OpenAI(api_key=resolved_key, max_retries=0)
        self.model = model
        self.input_cost_per_1m = float(input_cost_per_1m)
        self.output_cost_per_1m = float(output_cost_per_1m)
        self.stage_used = "frontier_openai"

    @retry(
        retry=retry_if_exception(_is_transient_openai_error),
        stop=stop_after_attempt(4),
        wait=wait_exponential_jitter(initial=1.0, max=30.0),
        reraise=True,
    )
    def _call_api(self, data_uri: str):
        return self._client.responses.parse(
            model=self.model,
            instructions=FORENSIC_SYSTEM_PROMPT,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": FORENSIC_USER_PROMPT},
                        {"type": "input_image", "image_url": data_uri},
                    ],
                }
            ],
            text_format=ForgeryVerdict,
        )

    def predict(self, image_path: Path, doc_id: str) -> PredictionResult:
        mime_type = _infer_mime_type(image_path)
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        data_uri = f"data:{mime_type};base64,{encoded}"

        start = time.perf_counter()
        input_tokens = 0
        output_tokens = 0
        cost_usd = 0.0

        try:
            response = self._call_api(data_uri=data_uri)
            latency_ms = (time.perf_counter() - start) * 1000.0

            usage = getattr(response, "usage", None)
            if usage is not None:
                input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
                # OpenAI Responses API output_tokens already includes reasoning_tokens.
                output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
                cost_usd = compute_token_cost_usd(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    input_cost_per_1m=self.input_cost_per_1m,
                    output_cost_per_1m=self.output_cost_per_1m,
                )

            parsed = getattr(response, "output_parsed", None)
            if isinstance(parsed, ForgeryVerdict):
                return PredictionResult(
                    doc_id=doc_id,
                    verdict_obj=parsed,
                    schema_valid=True,
                    latency_ms=round(latency_ms, 3),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    estimated_cost_usd=cost_usd,
                    stage_used=self.stage_used,
                    error=None,
                )

            raw_text = getattr(response, "output_text", None)
            if not raw_text:
                return PredictionResult(
                    doc_id=doc_id,
                    verdict_obj=None,
                    schema_valid=False,
                    latency_ms=round(latency_ms, 3),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    estimated_cost_usd=cost_usd,
                    stage_used=self.stage_used,
                    error="Empty or refused parsed output from OpenAI Responses API.",
                )

            try:
                verdict_obj = ForgeryVerdict.model_validate_json(raw_text)
                return PredictionResult(
                    doc_id=doc_id,
                    verdict_obj=verdict_obj,
                    schema_valid=True,
                    latency_ms=round(latency_ms, 3),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    estimated_cost_usd=cost_usd,
                    stage_used=self.stage_used,
                    error=None,
                )
            except (ValidationError, ValueError) as parse_exc:
                return PredictionResult(
                    doc_id=doc_id,
                    verdict_obj=None,
                    schema_valid=False,
                    latency_ms=round(latency_ms, 3),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    estimated_cost_usd=cost_usd,
                    stage_used=self.stage_used,
                    error=f"Schema validation failed: {parse_exc}",
                )
        except Exception as exc:
            # Propagate non-transient API auth/bad-request/model-not-found errors immediately.
            import openai

            if isinstance(exc, openai.APIStatusError) and exc.status_code in (400, 401, 403, 404):
                raise
            latency_ms = (time.perf_counter() - start) * 1000.0
            return PredictionResult(
                doc_id=doc_id,
                verdict_obj=None,
                schema_valid=False,
                latency_ms=round(latency_ms, 3),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                estimated_cost_usd=cost_usd,
                stage_used=self.stage_used,
                error=f"{type(exc).__name__}: {exc}",
            )
