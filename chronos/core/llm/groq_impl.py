"""Groq-backed implementation of the Chronos LLM provider contract."""

from __future__ import annotations

import os
import time
from typing import Any

from groq import Groq

from chronos.core.telemetry import (
    ContextTelemetry,
    ExecutionTelemetry,
    LLMResponse,
    TokenUsage,
    parse_context_telemetry,
)
from .provider import LLMProvider

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"


def _extract_usage(usage: Any) -> tuple[int, int, int]:
    """Extract (prompt_tokens, completion_tokens, total_tokens) safely with non-negative clamping."""
    if usage is None:
        return 0, 0, 0
    try:
        if isinstance(usage, dict):
            p = max(0, int(usage.get("prompt_tokens") or 0))
            c = max(0, int(usage.get("completion_tokens") or 0))
            raw_t = usage.get("total_tokens")
            t = max(0, int(raw_t)) if raw_t is not None and int(raw_t or 0) > 0 else (p + c)
            return p, c, t
        p = max(0, int(getattr(usage, "prompt_tokens", 0) or 0))
        c = max(0, int(getattr(usage, "completion_tokens", 0) or 0))
        raw_t = getattr(usage, "total_tokens", None)
        t = max(0, int(raw_t)) if raw_t is not None and int(raw_t or 0) > 0 else (p + c)
        return p, c, t
    except (ValueError, TypeError):
        return 0, 0, 0


_UNSET = object()


class GroqProvider(LLMProvider):
    """Use Groq chat completions for memory extraction and Q&A."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = _UNSET,  # type: ignore[assignment]
    ) -> None:
        """Create a Groq client using resolved API key and model."""
        if api_key is _UNSET:
            resolved_key = os.environ.get("GROQ_API_KEY")
            if not resolved_key:
                try:
                    from chronos.config import get_config

                    cfg = get_config()
                    if "groq" in cfg.providers and cfg.providers["groq"].api_key:
                        resolved_key = cfg.providers["groq"].api_key
                    elif cfg.active_provider == "groq":
                        resolved_key = cfg.active_api_key
                except Exception:
                    pass
        else:
            resolved_key = api_key

        if not resolved_key or not resolved_key.strip():
            raise ValueError("GROQ_API_KEY must be set to use GroqProvider")

        self.api_key = resolved_key.strip()

        resolved_model = model or os.environ.get("GROQ_MODEL")
        if not resolved_model:
            try:
                from chronos.config import get_config

                cfg = get_config()
                if "groq" in cfg.providers and cfg.providers["groq"].model:
                    resolved_model = cfg.providers["groq"].model
                elif cfg.active_provider == "groq":
                    resolved_model = cfg.active_model
            except Exception:
                pass

        self.model = (resolved_model or DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL

        try:
            self.client = Groq(api_key=self.api_key)
        except TypeError:
            self.client = Groq()

        self.last_telemetry: ExecutionTelemetry | None = None

    def extract_memories(self, system_prompt: str, content: str) -> str:
        """Extract engineering memories as a JSON object."""
        start_time = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.model,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        )
        latency = max(0.0, time.perf_counter() - start_time)
        usage = getattr(response, "usage", None)
        p, c, t = _extract_usage(usage)
        self.last_telemetry = ExecutionTelemetry(
            provider="groq",
            model=self.model,
            latency_seconds=latency,
            tokens=TokenUsage(prompt_tokens=p, completion_tokens=c, total_tokens=t),
            context=ContextTelemetry(),
        )
        return response.choices[0].message.content or ""

    def answer_question(self, system_prompt: str, context: str, question: str) -> LLMResponse:
        """Return a synthesized answer grounded in engineering history."""
        start_time = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": f"Historical engineering context:\n{context}\n\nQuestion:\n{question}",
                },
            ],
        )
        latency = max(0.0, time.perf_counter() - start_time)
        usage = getattr(response, "usage", None)
        p, c, t = _extract_usage(usage)
        telemetry = ExecutionTelemetry(
            provider="groq",
            model=self.model,
            latency_seconds=latency,
            tokens=TokenUsage(prompt_tokens=p, completion_tokens=c, total_tokens=t),
            context=parse_context_telemetry(context),
        )
        self.last_telemetry = telemetry
        text = response.choices[0].message.content or ""
        return LLMResponse(text, telemetry=telemetry)
