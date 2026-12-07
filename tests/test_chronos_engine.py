"""Unit and integration coverage for the core Chronos engine."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace
import sys

# The repository's package root is one level above this test module.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chronos.core.evidence.base import EvidenceBuffer
from chronos.core.archaeology import RawCommitContext
from chronos.core.extractor import MemoryExtractor
from chronos.core.evidence.models import (
    EngineeringActivity,
    EvidenceItem,
    EvidenceKind,
)
from chronos.core.llm.provider import LLMProvider, get_llm_provider
from chronos.core.llm.mock import MockProvider
from chronos.core.context_builder import ContextBuilder
from chronos.core.context_engine import ContextEngine, ContextRequest
from chronos.core.query import SupportingEvidence
from chronos.core.prompt_builder import PromptBuilder
from chronos.core.reasoning import ReasoningEngine
from chronos.core.synthesizer import ActivitySynthesizer
from chronos.utils.prompts import ANSWER_PROMPT
from chronos.memory.models import (
    ConfidenceState,
    EngineeringMemory,
    Evidence,
    MemoryType,
    is_durable_engineering_statement,
    normalize_memory_type,
)
from chronos.memory.schema import MemoryStore


def _memory(
    memory_type: MemoryType,
    statement: str,
    confidence_score: float = 0.9,
    file_path: str = "payments.py",
) -> EngineeringMemory:
    """Create a small, valid memory fixture."""
    return EngineeringMemory(
        type=memory_type,
        statement=statement,
        confidence_score=confidence_score,
        evidence=Evidence(
            commit_hash="commit-123",
            files_affected=[file_path],
            source_type="commit",
        ),
    )


def test_memory_status_validation() -> None:
    """Confidence thresholds should always derive the correct status."""
    assert _memory(MemoryType.DECISION, "High confidence decision", 0.8).status == ConfidenceState.ACTIVE
    assert _memory(MemoryType.CONSTRAINT, "Medium confidence constraint", 0.5).status == ConfidenceState.UNVERIFIED
    assert _memory(MemoryType.FAILURE, "Low confidence failure", 0.49).status == ConfidenceState.IGNORED


def test_memory_type_normalization() -> None:
    """Provider-friendly type labels should map safely to the canonical enum."""
    assert normalize_memory_type("implementation rationale") == MemoryType.DECISION
    assert normalize_memory_type("design pattern") == MemoryType.PATTERN
    assert normalize_memory_type("unknown category") is None


def test_generic_change_summaries_are_not_durable_memories() -> None:
    """Change-log language should stay out of canonical retrieval and timelines."""
    assert not is_durable_engineering_statement("Refactor code in chronos/core")
    assert not is_durable_engineering_statement("Files query.py and schema.py were modified")
    assert not is_durable_engineering_statement("Multiple file modifications occurred")


def test_extractor_normalizes_provider_memory_type_synonyms() -> None:
    """A valid provider synonym must produce canonical memory instead of a warning."""
    class RationaleProvider(LLMProvider):
        def extract_memories(self, system_prompt: str, content: str) -> str:
            return json.dumps(
                {
                    "memories": [
                        {
                            "type": "implementation rationale",
                            "statement": "SQLite remains canonical during retrieval fallback.",
                            "confidence_score": 0.9,
                        }
                    ]
                }
            )

        def answer_question(self, system_prompt: str, context: str, question: str) -> str:
            return ""

    memories = MemoryExtractor(RationaleProvider()).process_commit(
        RawCommitContext(
            commit_hash="abc123",
            message="feat: stabilize retrieval",
            date="2026-01-01T00:00:00+00:00",
            author="Chronos Test",
            diffs={"chronos/core/query.py": "+ fallback"},
        )
    )

    assert [memory.type for memory in memories] == [MemoryType.DECISION]


def test_evidence_models() -> None:
    """Evidence and synthesized activity models should create UUID-backed records."""
    item = EvidenceItem(
        collector_id="test_collector",
        kind=EvidenceKind.FILE_MODIFICATION,
        payload={"path": "chronos/core/query.py", "operation": "modified"},
    )
    activity = EngineeringActivity(
        session_id="session-1",
        summary="Added semantic memory retrieval.",
        intent_reasoning="Developers need concise context for related code.",
        provenance="EXPLICIT_AGENT_REPORT",
        evidence_ids=[item.id],
        files_affected=["chronos/core/query.py"],
    )

    assert item.id
    assert item.timestamp.tzinfo is not None
    assert activity.id
    assert activity.evidence_ids == [item.id]
    assert activity.created_at.tzinfo is not None


def test_evidence_buffer() -> None:
    """The buffer should safely accumulate and selectively clear concurrent items."""
    buffer = EvidenceBuffer()
    items = [
        EvidenceItem(
            collector_id="test_collector",
            kind=EvidenceKind.FILE_MODIFICATION,
            payload={"path": f"module_{index}.py"},
        )
        for index in range(10)
    ]

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(buffer.add_item, items))

    buffered = buffer.get_buffered_items()
    assert {item.id for item in buffered} == {item.id for item in items}
    buffer.clear_items([items[0].id, items[1].id])
    assert {item.id for item in buffer.get_buffered_items()} == {
        item.id for item in items[2:]
    }


def test_sqlite_memory_store(tmp_path) -> None:
    """SQLite persistence should round-trip and retrieve memories by file."""
    database_path = tmp_path / "chronos.db"
    memory = _memory(
        MemoryType.DECISION,
        "Payment retries require database idempotency locks.",
        file_path="payments.py",
    )

    with MemoryStore(str(database_path)) as store:
        tables = {
            row[0]
            for row in store._connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert {"memories", "evidence_files"}.issubset(tables)

        store.save_memory(memory)
        assert store.get_memory(memory.id) == memory
        assert store.get_memories_by_file("payments.py") == [memory]
        assert store.get_memories_by_file("unknown.py") == []


def test_prompt_builder() -> None:
    """Prompt construction should group headings and retain at most eight active items."""
    memories = [
        _memory(MemoryType.DECISION, "Decision one"),
        _memory(MemoryType.CONSTRAINT, "Constraint one"),
        _memory(MemoryType.FAILURE, "Failure one"),
        _memory(MemoryType.PATTERN, "Pattern one"),
        *[
            _memory(MemoryType.DECISION, f"Decision {index}")
            for index in range(2, 7)
        ],
    ]

    system_prompt, user_prompt = PromptBuilder.build_context_prompt(
        memories, "Implement safe payment retries"
    )

    for header in (
        "HISTORICAL DECISIONS",
        "MANDATORY CONSTRAINTS",
        "PAST FAILURES",
        "ENGINEERING PATTERNS",
    ):
        assert header in system_prompt
    assert "Decision one" in system_prompt
    assert "Decision 5" in system_prompt
    assert "Decision 6" not in system_prompt
    assert user_prompt == "Implement safe payment retries"


def test_answer_prompt_requests_structured_sections() -> None:
    """The answer prompt should guide LLMs toward a consistent UX format."""
    for heading in (
        "What Chronos found",
        "Why it matters",
        "What evidence supports this",
        "Confidence / caveat",
    ):
        assert heading in ANSWER_PROMPT


def test_mock_llm_provider() -> None:
    """The offline provider should emit parseable extraction JSON and an answer."""
    provider = MockProvider()
    # Generic content with no keyword signal should produce an empty memory list.
    extraction_generic = json.loads(provider.extract_memories("system", "no signal here"))
    assert extraction_generic == {"memories": []}

    # Content with explicit engineering signal should produce at least one memory.
    commit_content = (
        "Commit: abc123\nAuthor: dev\nDate: 2026\n"
        "Commit message:\nCache-only storage failed because persistence could not guarantee durability.\n"
        "File diffs:\n"
    )
    extraction_with_signal = json.loads(provider.extract_memories("system", commit_content))
    assert isinstance(extraction_with_signal.get("memories"), list)
    assert len(extraction_with_signal["memories"]) >= 1
    for mem in extraction_with_signal["memories"]:
        assert mem["type"] in {"decision", "constraint", "failure", "pattern"}
        assert isinstance(mem["statement"], str) and len(mem["statement"]) > 0
        assert 0.0 <= mem["confidence_score"] <= 1.0

    synthesis = json.loads(
        provider.extract_memories(
            "You synthesize raw developer-work evidence into one engineering activity.",
            "repository evidence",
        )
    )
    assert set(synthesis) == {"summary", "intent_reasoning"}
    assert all(isinstance(value, str) and value for value in synthesis.values())

    answer = provider.answer_question("system", "context", "question")
    assert isinstance(answer, str)
    assert "mock mode" in answer


def test_groq_provider_defaults_to_supported_model(monkeypatch) -> None:
    """GroqProvider should default to a supported production model."""
    from chronos.core.llm import groq_impl

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    captured: dict[str, object] = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured["kwargs"] = kwargs
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content='{"memories": []}')
                    )
                ]
            )

    class FakeGroq:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(groq_impl, "Groq", FakeGroq)

    provider = groq_impl.GroqProvider()
    provider.extract_memories("system", "content")

    assert provider.model == "llama-3.3-70b-versatile"
    assert captured["kwargs"]["model"] == "llama-3.3-70b-versatile"


def test_groq_provider_honors_model_override(monkeypatch) -> None:
    """Operators should be able to pin a different Groq model without code changes."""
    from chronos.core.llm import groq_impl

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "qwen/qwen3.6-27b")

    class FakeCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content='{"memories": []}')
                    )
                ]
            )

    class FakeGroq:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(groq_impl, "Groq", FakeGroq)

    provider = groq_impl.GroqProvider()

    assert provider.model == "qwen/qwen3.6-27b"


def test_mock_provider_selection_keeps_cli_output_clean(monkeypatch, capsys) -> None:
    """Intentional offline fallback should not print a startup warning on every command."""
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    provider = get_llm_provider()

    assert isinstance(provider, MockProvider)
    assert capsys.readouterr().out == ""


def test_synthesizer_trigger(tmp_path) -> None:
    """Explicit explanations and Git commits should independently trigger synthesis."""
    with MemoryStore(str(tmp_path / "chronos.db")) as store:
        provider = MockProvider()
        reasoning_engine = ReasoningEngine(store, provider)

        explicit_buffer = EvidenceBuffer()
        explicit_buffer.add_item(
            EvidenceItem(
                collector_id="test_collector",
                kind=EvidenceKind.EXPLICIT_EXPLANATION,
                payload={"text": "Documented why payment retries need locking."},
            )
        )
        explicit_synthesizer = ActivitySynthesizer(
            explicit_buffer, store, provider, reasoning_engine
        )
        assert explicit_synthesizer.should_synthesize()

        commit_buffer = EvidenceBuffer()
        commit_buffer.add_item(
            EvidenceItem(
                collector_id="test_collector",
                kind=EvidenceKind.GIT_COMMIT,
                payload={"commit_hash": "abc123"},
            )
        )
        commit_synthesizer = ActivitySynthesizer(
            commit_buffer, store, provider, reasoning_engine
        )
        assert commit_synthesizer.should_synthesize()


def test_git_status_filters_runtime_only_changes() -> None:
    """Runtime directories should never make a commit cycle meaningful."""
    status = "?? .chronos/chronos.db\n?? .pytest_cache/v/cache/nodeids\n M venv/lib.py\n"
    assert not ActivitySynthesizer._status_has_meaningful_changes(status)


def test_git_status_detects_source_file_changes() -> None:
    """A source-file status line should remain eligible for commit processing."""
    assert ActivitySynthesizer._status_has_meaningful_changes(" M chronos/core/query.py\n")


def test_git_status_handles_empty_worktree() -> None:
    """An empty porcelain response represents a normal no-change cycle."""
    assert not ActivitySynthesizer._status_has_meaningful_changes("")


def test_synthesizer_skips_clean_worktree_without_provider_call(tmp_path, monkeypatch) -> None:
    """A clean cycle clears eligible evidence without synthesis or Git commit."""
    class FailingProvider(LLMProvider):
        def extract_memories(self, system_prompt: str, content: str) -> str:
            raise AssertionError("provider must not run for a clean worktree")

        def answer_question(self, system_prompt: str, context: str, question: str) -> str:
            return ""

    buffer = EvidenceBuffer()
    buffer.add_item(
        EvidenceItem(
            collector_id="test",
            kind=EvidenceKind.EXPLICIT_EXPLANATION,
            payload={"text": "Explain this intentional source change."},
        )
    )
    provider = FailingProvider()
    with MemoryStore(str(tmp_path / "chronos.db")) as store:
        synthesizer = ActivitySynthesizer(
            buffer, store, provider, ReasoningEngine(store, provider)
        )
        monkeypatch.setattr(synthesizer, "_tests_pass", lambda: True)
        monkeypatch.setattr(
            synthesizer, "_meaningful_repository_paths", lambda: []
        )
        assert synthesizer.synthesize_activity() is None
    assert buffer.get_buffered_items() == []


def test_synthesizer_processes_activity_without_committing_by_default(tmp_path, monkeypatch) -> None:
    """Default synthesis should derive activity without writing a Git commit."""
    class MinimalProvider(LLMProvider):
        def extract_memories(self, system_prompt: str, content: str) -> str:
            if "engineering activity" in system_prompt.lower():
                return json.dumps(
                    {
                        "summary": "Chronos synthesizes activity without committing by default.",
                        "intent_reasoning": "Default daemon mode should avoid repository writes.",
                    }
                )
            return json.dumps(
                {
                    "memories": [
                        {
                            "type": "decision",
                            "statement": "Chronos records activity-derived memory before commit gating.",
                            "confidence_score": 0.9,
                        }
                    ]
                }
            )

        def answer_question(self, system_prompt: str, context: str, question: str) -> str:
            return ""

    buffer = EvidenceBuffer()
    buffer.add_item(
        EvidenceItem(
            collector_id="test",
            kind=EvidenceKind.EXPLICIT_EXPLANATION,
            payload={"text": "Explain the rationale for safe synthesis."},
        )
    )
    provider = MinimalProvider()
    with MemoryStore(str(tmp_path / "chronos.db")) as store:
        synth = ActivitySynthesizer(
            buffer, store, provider, ReasoningEngine(store, provider), commit_enabled=False
        )
        monkeypatch.setattr(synth, "_meaningful_repository_paths", lambda: ["chronos/core/query.py"])
        monkeypatch.setattr(synth, "_tests_pass", lambda: (_ for _ in ()).throw(AssertionError("tests should not run without commit mode")))
        monkeypatch.setattr(synth, "_commit_activity", lambda summary, paths: (_ for _ in ()).throw(AssertionError("commit should not run without commit mode")))

        activity = synth.synthesize_activity()

    assert activity is not None
    assert activity.summary


def test_context_engine_ranks_and_selects_existing_query_results() -> None:
    """Context generation should reuse query retrieval and cap selected memories."""
    memories = [
        _memory(MemoryType.DECISION, "Decision", file_path="api.py"),
        _memory(MemoryType.CONSTRAINT, "Constraint", file_path="payments.py"),
        _memory(MemoryType.FAILURE, "Failure", file_path="payments.py"),
    ]

    class FakeQueryEngine:
        def retrieve_relevant_memories(self, query: str):
            assert query == "update payments"
            return memories

        def retrieve_supporting_evidence(
            self, memories, query: str, active_files, changed_files
        ):
            return SupportingEvidence()

    request = ContextRequest(
        operation="edit", changed_files=["payments.py"], prompt="update payments"
    )
    result = ContextEngine(FakeQueryEngine()).generate_context(request)
    assert [memory.type for memory in result.memories[:2]] == [
        MemoryType.CONSTRAINT,
        MemoryType.FAILURE,
    ]
    assert not result.warnings


def test_context_builder_caps_eight_memories() -> None:
    """Selection is bounded even when retrieval returns a larger result set."""
    memories = [_memory(MemoryType.PATTERN, f"Pattern {index}") for index in range(10)]
    selected = ContextBuilder.select(memories, ContextRequest(operation="summarize"))
    assert len(selected) == 8
