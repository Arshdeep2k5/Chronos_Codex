"""Gemini-backed implementation of the Chronos LLM provider contract."""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import google.generativeai as genai

from chronos.core.telemetry import (
    ContextTelemetry,
    ExecutionTelemetry,
    LLMResponse,
    TokenUsage,
    parse_context_telemetry,
)
from .provider import LLMProvider

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-1.5-pro"


def _extract_text_safely(response: Any) -> str:
    """Safely extract text content from a Gemini response without crashing on safety blocks."""
    if response is None:
        return ""

    prompt_feedback = getattr(response, "prompt_feedback", None)
    if prompt_feedback:
        block_reason = getattr(prompt_feedback, "block_reason", None)
        reason_name = getattr(block_reason, "name", str(block_reason))
        reason_val = getattr(block_reason, "value", block_reason)
        if (
            reason_name not in (
                "0",
                "BLOCK_REASON_UNSPECIFIED",
                "BLOCKED_REASON_UNSPECIFIED",
                "None",
                "",
            )
            and reason_val != 0
        ):
            logger.warning("Gemini prompt blocked: %s", reason_name)
            return ""

    candidates = getattr(response, "candidates", None)
    if not candidates:
        logger.warning("Gemini returned empty candidates")
        return ""

    first_candidate = candidates[0]
    finish_reason = getattr(first_candidate, "finish_reason", None)
    finish_reason_name = getattr(finish_reason, "name", str(finish_reason))
    if finish_reason and finish_reason_name in (
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "3",
    ):
        logger.warning(
            "Gemini candidate blocked by safety filter: finish_reason=%s, safety_ratings=%s",
            finish_reason_name,
            getattr(first_candidate, "safety_ratings", []),
        )
        return ""

    content = getattr(first_candidate, "content", None)
    if content and getattr(content, "parts", None):
        parts_text = [
            getattr(part, "text", "")
            for part in content.parts
            if getattr(part, "text", None)
        ]
        if parts_text:
            return "".join(parts_text)

    try:
        return getattr(response, "text", "") or ""
    except Exception as exc:
        logger.warning("Failed to access response.text: %s", exc)
        return ""


def _extract_token_usage(response: Any) -> TokenUsage:
    """Extract token usage counts from Gemini GenerateContentResponse safely."""
    usage_metadata = getattr(response, "usage_metadata", None)
    if not usage_metadata:
        return TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)

    try:
        raw_prompt = getattr(usage_metadata, "prompt_token_count", 0)
        prompt_tokens = max(0, int(raw_prompt or 0))
    except (ValueError, TypeError):
        prompt_tokens = 0

    try:
        raw_completion = getattr(usage_metadata, "candidates_token_count", 0)
        completion_tokens = max(0, int(raw_completion or 0))
    except (ValueError, TypeError):
        completion_tokens = 0

    try:
        raw_total = getattr(usage_metadata, "total_token_count", None)
        if raw_total is None or int(raw_total or 0) <= 0:
            total_tokens = prompt_tokens + completion_tokens
        else:
            total_tokens = max(0, int(raw_total))
    except (ValueError, TypeError):
        total_tokens = prompt_tokens + completion_tokens

    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


_UNSET = object()


class GeminiProvider(LLMProvider):
    """Use Gemini for memory extraction and engineering-history Q&A."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = _UNSET,  # type: ignore[assignment]
    ) -> None:
        """Configure Gemini with dynamic model selection and API key resolution."""
        # 1. Resolve API key
        if api_key is _UNSET:
            resolved_key = os.environ.get("GEMINI_API_KEY")
            if not resolved_key:
                try:
                    from chronos.config import get_config

                    cfg = get_config()
                    if "gemini" in cfg.providers and cfg.providers["gemini"].api_key:
                        resolved_key = cfg.providers["gemini"].api_key
                    elif cfg.active_provider == "gemini":
                        resolved_key = cfg.active_api_key
                except Exception:
                    pass
        else:
            resolved_key = api_key

        if not resolved_key or not resolved_key.strip():
            raise ValueError("GEMINI_API_KEY must be set to use GeminiProvider")

        self.api_key = resolved_key.strip()
        genai.configure(api_key=self.api_key)

        # 2. Resolve Model Name
        if model is None:
            resolved_model = os.environ.get("GEMINI_MODEL")
            if not resolved_model:
                try:
                    from chronos.config import get_config

                    cfg = get_config()
                    if "gemini" in cfg.providers and cfg.providers["gemini"].model:
                        resolved_model = cfg.providers["gemini"].model
                    elif cfg.active_provider == "gemini":
                        resolved_model = cfg.active_model
                except Exception:
                    pass
            chosen_model = (resolved_model or DEFAULT_GEMINI_MODEL).strip()
        else:
            chosen_model = model.strip()

        if not chosen_model:
            raise ValueError("Gemini model name cannot be empty.")
        self.model_name = chosen_model
        self.model = genai.GenerativeModel(self.model_name)
        self.last_telemetry: ExecutionTelemetry | None = None

    def _get_model(self, system_instruction: str | None = None) -> genai.GenerativeModel:
        """Create a GenerativeModel instance with optional system instruction."""
        if system_instruction:
            try:
                return genai.GenerativeModel(
                    self.model_name,
                    system_instruction=system_instruction,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to initialize GenerativeModel with native system_instruction: %s. Using default model.",
                    exc,
                )
        return genai.GenerativeModel(self.model_name)

    def extract_memories(self, system_prompt: str, content: str) -> str:
        """Extract engineering memories as JSON using Gemini structured output."""
        start_time = time.perf_counter()
        model = self._get_model(system_instruction=system_prompt)
        user_prompt = f"Git commit content to analyze:\n{content}"

        response = None
        try:
            response = model.generate_content(
                user_prompt,
                generation_config={"response_mime_type": "application/json"},
            )
        except Exception as exc:
            logger.warning("Gemini generate_content with system_instruction failed: %s; attempting fallback", exc)
            try:
                fallback_model = genai.GenerativeModel(self.model_name)
                combined_prompt = f"System instructions:\n{system_prompt}\n\nGit commit content to analyze:\n{content}"
                response = fallback_model.generate_content(
                    combined_prompt,
                    generation_config={"response_mime_type": "application/json"},
                )
            except Exception as fallback_exc:
                logger.warning("Gemini extraction fallback also failed: %s", fallback_exc)
                response = None

        latency = max(0.0, time.perf_counter() - start_time)
        tokens = _extract_token_usage(response)
        self.last_telemetry = ExecutionTelemetry(
            provider="gemini",
            model=self.model_name,
            latency_seconds=latency,
            tokens=tokens,
            context=ContextTelemetry(),
        )

        extracted_text = _extract_text_safely(response)
        return extracted_text if extracted_text.strip() else "{}"

    def answer_question(self, system_prompt: str, context: str, question: str) -> LLMResponse:
        """Return a synthesized answer grounded in engineering history with telemetry."""
        start_time = time.perf_counter()
        model = self._get_model(system_instruction=system_prompt)
        user_prompt = (
            f"Historical engineering context:\n{context}\n\n"
            f"Developer question:\n{question}"
        )

        response = None
        extracted_text = ""
        try:
            response = model.generate_content(user_prompt)
            extracted_text = _extract_text_safely(response)
        except Exception as exc:
            logger.warning("Gemini answer_question failed: %s; attempting fallback", exc)
            try:
                fallback_model = genai.GenerativeModel(self.model_name)
                combined_prompt = (
                    f"System instructions:\n{system_prompt}\n\n"
                    f"Historical engineering context:\n{context}\n\n"
                    f"Developer question:\n{question}"
                )
                response = fallback_model.generate_content(combined_prompt)
                extracted_text = _extract_text_safely(response)
            except Exception as fallback_exc:
                logger.error("Gemini answer_question fallback failed: %s", fallback_exc)
                extracted_text = ""

        latency = max(0.0, time.perf_counter() - start_time)
        tokens = _extract_token_usage(response)
        context_telemetry = parse_context_telemetry(context)

        execution_telemetry = ExecutionTelemetry(
            provider="gemini",
            model=self.model_name,
            latency_seconds=latency,
            tokens=tokens,
            context=context_telemetry,
        )
        self.last_telemetry = execution_telemetry

        if not extracted_text.strip():
            answer_text = (
                "Unable to synthesize answer: Gemini response was blocked by safety filters "
                "or produced no valid candidates."
            )
        else:
            answer_text = extracted_text

        return LLMResponse(answer_text, telemetry=execution_telemetry)
