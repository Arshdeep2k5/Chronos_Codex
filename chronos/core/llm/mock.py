"""Offline provider used when no hosted LLM API key is configured."""

from __future__ import annotations

import json
import re
import time

from chronos.core.telemetry import (
    ContextTelemetry,
    ExecutionTelemetry,
    LLMResponse,
    TokenUsage,
    parse_context_telemetry,
)
from .provider import LLMProvider

# ---------------------------------------------------------------------------
# Keyword heuristics used by the local extractor
# ---------------------------------------------------------------------------
_FAILURE_RE = re.compile(
    r"\b(fail(?:ure|ed|ing)?|bug|error|crash|broke|broken|incident|issue|regression"
    r"|data\s+loss|corrupt|unreliable|reliability\s+issue)\b",
    re.IGNORECASE,
)
_DECISION_RE = re.compile(
    r"\b(decision|decided|chose|choose|switched?|migrat(?:ed|ing|ion)|tradeoff|trade-off"
    r"|adopted?|prefer(?:red)?|instead\s+of|because|rationale|approach)\b",
    re.IGNORECASE,
)
_CONSTRAINT_RE = re.compile(
    r"\b(must|shall|should|require[sd]?|constraint|invariant|guarantee|always|never"
    r"|forbidden|mandatory|contract|enforce[sd]?|persist(?:ent|ence)?)\b",
    re.IGNORECASE,
)
_PATTERN_RE = re.compile(
    r"\b(pattern|convention|standard|template|reuse|abstraction|interface|protocol"
    r"|strategy|factory|singleton|observer|adapter|facade)\b",
    re.IGNORECASE,
)

# Lines that are clearly noise (whitespace-only, diff headers, file paths, etc.)
_NOISE_RE = re.compile(
    r"^(\s*[-+]{3}\s|@@|index\s|diff\s|Binary|commit\s|Author:|Date:|$)|\s*$",
    re.IGNORECASE,
)

# Fragments: ends with a conjunction / colon, or is just a label like "Decision:"
_FRAGMENT_RE = re.compile(
    r"(?:\bbecause$|\bwhere$|\band$|\bor$|\bif$|\bwhen$|:$)",
    re.IGNORECASE,
)

# Starts with a bullet/list marker — likely an excerpt, not a complete statement
_BULLET_RE = re.compile(r"^[-*•]\s")

# Comment- or role-style lines are often instruction-like noise in diffs.
_ROLE_PREFIX_RE = re.compile(r"^(?:#\s*|(?:system|assistant|user|developer)\s*:\s*)", re.IGNORECASE)

# Minimum word count for a meaningful engineering statement
_MIN_WORDS = 6
# Minimum character length (kept as secondary guard)
_MIN_LEN = 20


def _classify(text: str) -> str | None:
    """Return the best memory type for *text*, or None if it has no signal."""
    if _FAILURE_RE.search(text):
        return "failure"
    if _DECISION_RE.search(text):
        return "decision"
    if _CONSTRAINT_RE.search(text):
        return "constraint"
    if _PATTERN_RE.search(text):
        return "pattern"
    return None


def _is_complete_statement(text: str) -> bool:
    """Return False for sentence fragments that cannot stand alone."""
    stripped = text.strip()
    if len(stripped) < _MIN_LEN:
        return False
    if _ROLE_PREFIX_RE.match(stripped):
        return False
    if len(stripped.split()) < _MIN_WORDS:
        return False
    if _FRAGMENT_RE.search(stripped):
        return False
    if _BULLET_RE.match(stripped):
        return False
    return True


def _sentences(text: str) -> list[str]:
    """Split *text* on sentence boundaries and return complete statements."""
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if _is_complete_statement(p.strip())]


def _extract_from_content(content: str) -> list[dict]:
    """
    Heuristically parse a formatted commit block (as produced by
    MemoryExtractor._format_commit) and return memory dicts grounded
    entirely in the literal text — no fabrication.
    """
    candidates: list[tuple[str, str]] = []  # (statement, type)

    # ---- pass 1: commit message (before the diff section) --------------------
    in_diff = False
    for line in content.splitlines():
        if line.startswith("File diffs:") or line.startswith("--- "):
            in_diff = True
        if in_diff:
            break
        for sentence in _sentences(line):
            memory_type = _classify(sentence)
            if memory_type:
                candidates.append((sentence, memory_type))

    # ---- pass 2: added lines in diffs (strip leading "+") --------------------
    for line in content.splitlines():
        if not line.startswith("+"):
            continue
        stripped = line[1:].strip()
        if _NOISE_RE.match(stripped):
            continue
        for sentence in _sentences(stripped):
            memory_type = _classify(sentence)
            if memory_type:
                candidates.append((sentence, memory_type))

    # Deduplicate by statement (case-insensitive), prefer earlier entries
    seen: set[str] = set()
    memories: list[dict] = []
    for statement, memory_type in candidates:
        key = statement.lower()
        if key not in seen:
            seen.add(key)
            # Confidence is moderate: extracted from literal text without
            # semantic reasoning. A real LLM provider scores more nuanced.
            memories.append(
                {
                    "type": memory_type,
                    "statement": statement,
                    "confidence_score": 0.6,
                }
            )

    return memories


class MockProvider(LLMProvider):
    """Offline provider: heuristic extraction, no fabrication, no network."""

    def __init__(self, model: str = "mock-extractor", api_key: str | None = None) -> None:
        """Initialize mock provider with model identifier and telemetry state."""
        self.model = model or "mock-extractor"
        self.last_telemetry: ExecutionTelemetry | None = None

    def extract_memories(self, system_prompt: str, content: str) -> str:
        """
        Extract engineering memories from *content* using keyword heuristics.

        Statements are drawn verbatim from the commit message and diff additions;
        nothing is invented. A real LLM provider will produce higher-quality,
        more nuanced extractions. Set GROQ_API_KEY, GEMINI_API_KEY, or
        OPENAI_API_KEY to enable semantic extraction.
        """
        start_time = time.perf_counter()
        # Activity synthesis uses this same interface with a different JSON
        # contract than memory extraction.
        if "engineering activity" in system_prompt.lower():
            result = json.dumps(
                {
                    "summary": "Recorded an engineering activity from repository evidence.",
                    "intent_reasoning": "The activity was synthesized from the supplied repository evidence.",
                }
            )
        else:
            memories = _extract_from_content(content)
            result = json.dumps({"memories": memories})

        latency = max(0.0, time.perf_counter() - start_time)
        self.last_telemetry = ExecutionTelemetry(
            provider="mock",
            model=self.model,
            latency_seconds=latency,
            tokens=TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
            context=ContextTelemetry(),
        )
        return result

    def answer_question(self, system_prompt: str, context: str, question: str) -> LLMResponse:
        """Explain that semantic answers need a configured hosted provider."""
        start_time = time.perf_counter()
        message = (
            "Chronos is running in mock mode, so it cannot synthesize a historical "
            "answer. Set GROQ_API_KEY, GEMINI_API_KEY, or OPENAI_API_KEY and try again."
        )
        latency = max(0.0, time.perf_counter() - start_time)
        telemetry = ExecutionTelemetry(
            provider="mock",
            model=self.model,
            latency_seconds=latency,
            tokens=TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
            context=parse_context_telemetry(context),
        )
        self.last_telemetry = telemetry
        return LLMResponse(message, telemetry=telemetry)
