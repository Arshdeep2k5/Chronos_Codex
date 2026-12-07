<div align="center">

<img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+"/>
<img src="https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge" alt="MIT License"/>
<img src="https://img.shields.io/badge/OpenAI_Hackathon-2026-412991?style=for-the-badge&logo=openai&logoColor=white" alt="OpenAI Hackathon"/>
<img src="https://img.shields.io/badge/Storage-SQLite%20%2B%20ChromaDB-003B57?style=for-the-badge" alt="SQLite + ChromaDB"/>
<img src="https://img.shields.io/badge/CLI-Typer%20%2B%20Rich-FF69B4?style=for-the-badge" alt="Typer + Rich"/>

<br/><br/>

# Chronos

### An engineering memory system that converts Git history into structured knowledge — so AI coding agents understand *why* a codebase evolved, not just what it looks like today.

<br/>

```
Git remembers what changed.
Chronos remembers why.
```

</div>

---

## Table of Contents

- [Project Summary](#project-summary)
- [Key Capabilities](#key-capabilities)
- [Why Chronos Matters for AI Coding Agents](#why-chronos-matters-for-ai-coding-agents)
- [Demo Flow](#demo-flow)
- [The Problem](#the-problem)
- [What Chronos Does](#what-chronos-does)
- [How It's Different](#how-its-different)
- [Why Existing AI Tools Forget](#why-existing-ai-tools-forget)
- [Engineering Memory Model](#engineering-memory-model)
- [Architecture](#architecture)
- [Retrieval Pipeline](#retrieval-pipeline)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Continuous Mode vs Batch Indexing](#continuous-mode-vs-batch-indexing)
- [CLI Reference](#cli-reference)
- [Example Sessions](#example-sessions)
- [LLM Provider Support](#llm-provider-support)
- [Repository Layout](#repository-layout)
- [Why This Helps AI Agents](#why-this-helps-ai-agents)
- [Current Limitations](#current-limitations)
- [Technical Notes](#technical-notes)

---

## Project Summary

Chronos is an **engineering memory layer** for AI coding agents. It sits between a Git repository and any LLM, transforming commit history into structured, retrievable engineering knowledge.

When an AI agent answers a question about a codebase, it normally sees only the current state of the source files. Chronos adds the missing historical dimension:

- It **mines** Git commits and diffs to extract durable engineering knowledge.
- It **classifies** that knowledge into four typed memory categories: decisions, constraints, failures, and patterns.
- It **stores** extracted memories in a local SQLite catalog, indexed for semantic retrieval with ChromaDB.
- It **retrieves** relevant historical context and injects it into the LLM's prompt before it answers.

The goal is straightforward: an AI agent that understands *why* code was written the way it was makes better suggestions than one that can only read *what* the code does today.

---

## When To Use Chronos

Use Chronos when you want an LLM to answer questions like:

- Why was this architecture chosen?
- What constraint caused this implementation?
- What failure led to this pattern being avoided?
- What should I not break while changing this file?

Chronos is most useful on repos with real Git history and decisions worth preserving. It is less useful on tiny, brand-new, or mostly documentation-only projects.

---

## What You Get On First Run

- `chronos index .` mines recent commits and stores durable memories locally.
- `chronos ask` turns a question into a history-aware answer.
- `chronos explain` summarizes why a file exists the way it does.
- `chronos run --dry-run` watches a workspace and shows what would be synthesized without writing commits.
- `chronos doctor` tells you whether your repo, provider, and daemon are ready.

If Chronos finds little or no useful history, it will say so instead of pretending to know.

---

## Key Capabilities

- Converts Git history into typed, confidence-scored engineering memory
- Extracts architectural decisions from commit messages and diffs
- Retrieves constraints that are still active in the codebase
- Surfaces previous failures so agents do not repeat them
- Explains why code evolved, not just what it does today
- Backs every answer with source snippets, Git evidence, and component relationships
- Continuous background mode (`chronos run`) capturing live development activity
- Runs entirely locally — SQLite + ChromaDB, no external database servers required
- Supports Groq, Gemini, OpenAI, and a built-in mock provider
- Produces structured Markdown context ready for injection into any LLM prompt

---

## Why Chronos Matters for AI Coding Agents

AI coding agents operate across three layers of a repository's history:

| Layer | What it contains | Who uses it |
|---|---|---|
| Current code | What exists right now | Every AI assistant today |
| Git history | What changed and when | Version control tools |
| Engineering memory | **Why decisions were made** | Chronos |

Without the third layer, AI agents are blind to intent. They can read the code, but they cannot read the reasoning behind it. This causes three concrete failure modes:

1. **Repeating failed approaches** — An agent implementing retry logic does not know a prior retry mechanism caused duplicate payments and was removed.
2. **Violating active constraints** — An agent refactoring a storage layer does not know a PostgreSQL migration was attempted and reverted due to an environmental constraint.
3. **Ignoring prior decisions** — An agent redesigning a module does not know the current structure was chosen after evaluating two other approaches.

Chronos addresses this by extracting engineering intent from Git history at index time and injecting it as structured context at query time. The LLM receives specific, typed, confidence-scored facts — not a raw dump of commit messages.

---

## Demo Flow

**Step 1 — Index the repository**

```bash
chronos index .
```

Chronos walks the commit log, reads each commit message and diff, and uses an LLM to extract durable engineering knowledge. Results are stored locally in `.chronos/`.

**Step 2 — Ask an engineering question**

```bash
chronos ask "Why was this architecture chosen?"
```

**Step 3 — Chronos retrieves structured context**

Before the LLM answers, Chronos assembles:

| Context type | Example |
|---|---|
| Engineering decisions | Why SQLite was chosen over PostgreSQL |
| Active constraints | Write operations must remain idempotent |
| Previous failures | Redis retry logic caused duplicate payments |
| Recurring patterns | All persistence layers use the repository pattern |
| Git evidence | Commit `8f32a9b` — diff showing the schema change |
| Source evidence | Bounded code excerpt from the relevant module |

**Step 4 — The LLM produces a history-aware answer**

The answer is grounded in your repository's actual engineering history, not the model's general training data. If no relevant memory exists, Chronos says so explicitly.

---

## The Problem

Every AI coding assistant today operates on a **snapshot**. It can tell you *what* your code does right now. It cannot tell you:

- Why you abandoned the Redis retry logic that caused duplicate payments
- What constraint forced you off PostgreSQL and onto SQLite
- Which architectural decision made that module the way it is today
- What failure pattern your test suite was written to prevent

That context exists — in your commit messages, your diffs, the rationale your team wrote three months ago. But it is buried in thousands of lines of Git history that no assistant can reason over efficiently.

**The result:** AI agents propose changes that violate proven constraints, reintroduce patterns you already failed with, and ignore decisions your team spent weeks reaching.

---

## What Chronos Does

Chronos is a **local CLI middleware** that sits between your Git repository and any LLM. It mines your commit history, extracts durable engineering knowledge, stores it in a structured local catalog, and injects that knowledge into the LLM's context before it answers.

```mermaid
flowchart LR
    A[Git Repository] -->|commits + diffs| B[Chronos]
    B -->|structured memory| C[(Local Catalog)]
    C -->|retrieved context| D[LLM]
    E[Developer Query] --> D
    D -->|history-aware answer| F[Response]
```

Instead of retrieving **files**, Chronos retrieves **knowledge**:

| What RAG retrieves | What Chronos retrieves |
|---|---|
| File contents matching a query | Engineering decisions behind a component |
| Nearest embedding neighbors | Architectural constraints still in force |
| Code snippets | Failures and the lessons they produced |
| Documentation text | Recurring patterns with their rationale |

Every retrieval is backed by source snippets, Git commit evidence, component relationship graphs, and a chronological engineering timeline — assembled and injected as structured Markdown before the LLM sees your question.

---

## How It's Different

### Not RAG over code

Standard RAG embeds your source files and retrieves chunks that are semantically similar to your query. The problem: source code does not contain the *why*. Embedding `payments.py` returns function signatures and logic. It does not return the decision to switch away from Redis, the constraint that prevents parallel writes, or the failure that necessitated idempotency keys.

Chronos does not embed your source files. It extracts **statements of engineering intent** from commit messages and diffs, validates them, assigns confidence scores, and stores them as typed knowledge — then retrieves that knowledge when you query.

### Not embeddings over Git history

Embedding raw commit messages is closer, but still too noisy. Most commits are churn: `fix lint`, `update deps`, `refactor for clarity`. They do not express durable engineering facts. Chronos uses an LLM at **index time** to read commit messages and diffs together, reject superficial changes, and extract only statements that encode real decisions, real constraints, real failures, and real patterns. A confidence scoring system then classifies each memory and prevents low-quality extractions from entering retrieval.

### Not a general chatbot

Chronos does not answer questions from training data. Every answer is grounded in evidence from your specific repository. If the commit history does not support a claim, Chronos says so rather than generating a plausible-sounding invention.

---

## Why Existing AI Tools Forget

Existing AI tools focus exclusively on current code snapshot analysis. Chronos introduces a dedicated engineering memory pipeline designed to retain context across development cycles:

| Capability | Standard AI Code Assistants | RAG / Embeddings over Code | Chronos |
|---|---|---|---|
| Reads current source files | Yes | Yes | Yes |
| Reads historical Git commits & diffs | No | No | Yes |
| Explains current implementation | Yes | Yes | Yes |
| Explains architectural design decisions | No | No | Yes |
| Surfaces past constraints & invariants | No | No | Yes |
| Learns from rejected/failed approaches | No | No | Yes |
| Precomputes structured knowledge | No | No | Yes |

---

## Engineering Memory Model

Each piece of knowledge Chronos extracts is an **`EngineeringMemory`** — a structured, validated, confidence-scored record:

```json
{
  "id": "3f7a1b9c-...",
  "type": "constraint",
  "statement": "SQLite is used instead of PostgreSQL because the service must run without a database server in developer and CI environments.",
  "confidence_score": 0.91,
  "status": "ACTIVE",
  "related_memories": ["9a2c..."],
  "evidence": {
    "commit_hash": "8f32a9b",
    "files_affected": ["storage/db.py", "requirements.txt"],
    "source_type": "commit"
  }
}
```

**Four memory types** capture distinct categories of engineering knowledge:

```mermaid
mindmap
  root((Engineering Memory))
    DECISION
      Architectural choices
      Design rationale
      Technology selections
    CONSTRAINT
      Invariants that must hold
      Environmental requirements
      Integration boundaries
    FAILURE
      Bugs that were fixed
      Approaches that were abandoned
      Performance problems encountered
    PATTERN
      Recurring implementation approaches
      Established conventions
      Proven structures
```

**Confidence states** control what enters retrieval:

```mermaid
flowchart LR
    A[Extracted Memory] --> B{Confidence Score}
    B -->|greater than or equal 0.8| C[ACTIVE\nUsed in retrieval]
    B -->|0.5 to 0.79| D[UNVERIFIED\nUsed with lower weight]
    B -->|less than 0.5| E[IGNORED\nExcluded from context]
    style C fill:#16a34a,color:#fff
    style D fill:#ca8a04,color:#fff
    style E fill:#dc2626,color:#fff
```

Memories are never deleted. Low-confidence records are filtered out of AI context, preserving a complete audit trail.

---

## Architecture

Chronos consists of four stages: **archaeology**, **extraction**, **storage**, and **retrieval**.

```mermaid
flowchart TD
    A[(Git Repository)] -->|iter_commits + diffs| B

    subgraph INDEXING ["Indexing  —  chronos index ."]
        B["ArchaeologyEngine\ncommit hash · message · author · diffs"]
        B -->|RawCommitContext| C["MemoryExtractor\nLLM Provider Layer"]
        C -->|JSON memories| D["Validation Layer\nPydantic · confidence scoring"]
        D -->|EngineeringMemory| E
    end

    subgraph STORAGE ["Storage  —  .chronos/"]
        E[(SQLite\nrelational store)]
        F[(ChromaDB\nvector index)]
        E -. "upserts statements" .-> F
    end

    subgraph RETRIEVAL ["Retrieval  —  chronos ask / explain"]
        G[QueryEngine] -->|semantic query| F
        G -->|lexical fallback| E
        G --> H["ContextEngine\nranking · selection"]
        H --> I["ContextRenderer\nMarkdown assembly"]
        I -->|structured context| J["LLM Provider\nanswer_question"]
    end

    F -->|memory IDs| G
    J --> K[Developer]
    K -->|question| G
```

### End-to-End Retrieval Flow

Chronos processes developer requests through a clean 6-stage pipeline:

`Git History / File Events` → `Memory Extraction` → `Hybrid Storage (SQLite + ChromaDB)` → `Relevance Ranking` → `Markdown Context Assembly` → `LLM Answer`

### Key Design Decisions

- **Why SQLite?** SQLite provides zero-dependency local persistence, atomic transactional guarantees, and instant relational graph queries linking memories to file evidence without external database server setup.
- **Why immutable engineering memories?** Preserves a complete historical audit trail. Confidence scoring (`ACTIVE`, `UNVERIFIED`, `IGNORED`) filters low-signal facts out of retrieval without destroying record provenance.
- **Why precompute memories during indexing?** Heavy LLM extraction happens once during indexing. Runtime developer queries retrieve pre-processed structured facts with minimal latency.
- **Why bounded context budgets?** Enforces strict length limits on raw diffs (~1,200 chars) and source excerpts (~700 chars) to prevent prompt window bloat and keep context dense and high-signal.
- **Why provider-agnostic LLM layer?** The abstract `LLMProvider` interface decouples storage and retrieval logic from model vendors, allowing seamless switching between Groq, Gemini, OpenAI, or local mocks.

---

## Retrieval Pipeline

When you run `chronos ask` or `chronos explain`, the following pipeline assembles context before the LLM generates its answer:

```mermaid
sequenceDiagram
    participant Dev as Developer
    participant CE as ContextEngine
    participant QE as QueryEngine
    participant Chroma as ChromaDB
    participant SQLite as SQLite
    participant Ranker as ContextRanker
    participant Renderer as ContextRenderer
    participant LLM as LLM Provider

    Dev->>CE: question / file path
    CE->>QE: retrieve_relevant_memories(query)
    QE->>Chroma: semantic similarity search
    alt Chroma available
        Chroma-->>QE: memory IDs (ranked)
    else Chroma unavailable
        QE->>SQLite: lexical fallback search
        SQLite-->>QE: scored memory rows
    end
    QE->>SQLite: load EngineeringMemory records
    QE-->>CE: candidate memories (confidence >= 0.5)

    CE->>Ranker: score_and_sort(memories, request)
    Note over Ranker: boosts: file overlap +2.0,confidence score +1.0,recency (1/age_days)
    Ranker-->>CE: ranked memories

    CE->>QE: retrieve_supporting_evidence(memories, query)
    QE->>SQLite: activity timeline (linked to memories)
    QE->>SQLite: related activities (file overlap)
    QE-->>CE: activities + source snippets + git diffs + component graph

    CE->>Renderer: render_to_markdown(ContextResult)
    Renderer-->>LLM: structured Markdown context block
    LLM-->>Dev: history-aware answer
```

The assembled context passed to the LLM contains up to six sections:

| Section | Contents |
|---|---|
| `DECISION / CONSTRAINT / FAILURE / PATTERN` | Typed, confidence-scored memory statements with commit attribution |
| `ENGINEERING ACTIVITY TIMELINE` | Synthesized summaries of coherent engineering sessions |
| `RELATED COMPONENTS` | Direct import-graph edges from relevant source files |
| `SOURCE EVIDENCE` | Bounded code excerpts (~700 chars) around query-relevant symbols |
| `GIT EVIDENCE` | Real commit metadata and bounded diffs (~1,200 chars) from relevant commits |
| Warnings | Explicit notice when no relevant memory was found |

---

## Installation

**Requirements:** Python 3.11+, Git, one LLM API key (or none, for mock mode)

```bash
# Clone the repository
git clone https://github.com/your-org/chronos.git
cd chronos

# Install (editable)
pip install -e .

# Configure a provider (pick one)
cp .env.example .env
# Edit .env and uncomment one of:
#   GROQ_API_KEY=...
#   GEMINI_API_KEY=...
#   OPENAI_API_KEY=...
```

Chronos stores its knowledge catalog in `.chronos/` at the root of each repository it indexes. This directory is safe to add to `.gitignore`.

## Setup Checklist

Use this when you want the shortest path from clone to a working first run:

1. Install the package with `pip install -e .`
2. Configure one provider key, or accept mock/offline mode for evaluation
3. Run `chronos doctor` to verify repo, provider, and daemon readiness
4. Run `chronos index .` inside a Git repository with some history
5. Ask a question with `chronos ask "Why was this design chosen?"`

---

## Quick Start

```bash
# 1. Navigate to a Git repository with meaningful history
cd /path/to/your/project

# 2. Verify readiness
chronos doctor

# 3. Index the commit history
chronos index .

# 4. Ask a question grounded in that history
chronos ask "Why is SQLite used instead of a full database server?"

# 5. Explain the engineering history of a specific file
chronos explain payments.py

# 6. Check daemon behavior in dry-run mode
chronos run --dry-run
```

If you are not sure what to ask next after indexing, try one of these:

- `chronos ask "Why was this design chosen?"`
- `chronos ask "What constraint should I preserve here?"`
- `chronos explain chronos/core/query.py`
- `chronos explain chronos/core/synthesizer.py`

---

## Continuous Mode vs Batch Indexing

Chronos supports two modes of knowledge capture:

| Metric | Batch Indexing (`chronos index`) | Continuous Mode (`chronos run`) |
|---|---|---|
| **Primary Goal** | Mine existing Git commit history | Capture live development session intent |
| **When to Use** | First setup on a repository or after pulling commits | Active coding sessions as files are modified |
| **Execution** | One-time synchronous CLI command | Background process daemon (`--background` / `-b`) |
| **Input Source** | Historic Git commits and unified diffs | File modification events (via `watchdog`) |
| **Trigger Unit** | Scans up to 50 latest commits | Batches edits (≥ 3 files) or explicit commit boundaries |
| **Automations** | Catalog generation & vector indexing | Derives memories; commit creation is opt-in |

### Using Continuous Mode (`chronos run`)

Start the Chronos background daemon to watch your workspace in real time:

```bash
# Run in background daemon mode
chronos run --background

# Allow Chronos to create Git commits while synthesizing
chronos run --background --commit

# Watch and synthesize without writing commits
chronos run --background --dry-run

# Check daemon status and PID
chronos status

# Gracefully stop the daemon
chronos stop
```

---

## CLI Reference

```
chronos [COMMAND] [ARGS]
```

| Command | Arguments | Description |
|---|---|---|
| `index` | `[repo_path]` (default: `.`) | Mine commit history and build the local memory catalog |
| `ask` | `"<question>"` | Answer a question using semantically retrieved engineering history |
| `explain` | `<file_path>` | Show recorded engineering decisions and constraints for a file |
| `run` | `[path] [--background] [--commit] [--dry-run]` | Run the filesystem evidence-collection daemon |
| `status` | — | Show lifecycle state for the current project |
| `doctor` | — | Check repo readiness, provider status, and daemon state |
| `diagnose` | — | Alias for `doctor` |
| `stop` | — | Gracefully stop a running daemon |
| `config` | `[provider \| show \| set ...]` | Manage Chronos provider configuration, keys, and telemetry |

### `chronos index`

Walks the repository's commit log (indexing the **latest 50 commits** by default, newest first). This limit is a deliberate MVP optimization to ensure fast local performance and prevent context window exhaustion. It extracts commit messages and file diffs, sending each to the configured LLM provider for memory extraction.

The CLI prints a short stage-by-stage progress summary while it works so users can see whether it is detecting the repository, mining commits, extracting memories, or storing results.

> The continuous daemon no longer creates Git commits by default. Use `--commit` explicitly if you want Chronos to stage and commit synthesized activity.

```
$ chronos index .

Mining Git history and extracting memories...

┌─────────────────────────────┐
│     Chronos Memory Catalog  │
├──────────────────┬──────────┤
│ Memory Type      │ Cataloged │
├──────────────────┼──────────┤
│ Decision         │        12 │
│ Constraint       │         8 │
│ Failure          │         5 │
│ Pattern          │         9 │
└──────────────────┴──────────┘
```

> **Note on Indexing Limits:** The default limit of 50 commits is currently set within `ArchaeologyEngine.mine_commits(max_commits=50)` to balance local execution speed with context density. To index deeper histories, increase `max_commits` in code or run `chronos run` during ongoing work.

### `chronos ask`

Runs the full retrieval pipeline against the local catalog and returns a history-grounded answer.

```bash
chronos ask "Why was the Redis-based retry mechanism removed?"
```

### `chronos explain`

Retrieves all memories whose commit evidence references the specified file, ranks them, assembles a context block, and renders it as a formatted engineering history panel.

```bash
chronos explain chronos/core/query.py
```

---

## Example Sessions

### Asking why a technology was chosen

```
$ chronos ask "Why does this project use SQLite instead of PostgreSQL?"

╭─────────────────────────── Chronos Answer ────────────────────────────╮
│                                                                        │
│ Based on the engineering history for this repository:                  │
│                                                                        │
│ SQLite was selected as the canonical storage layer because Chronos     │
│ must run entirely locally without requiring a database server process. │
│ This constraint was established early in the project and is reflected  │
│ in commit 8f32a9b, which replaced an earlier PostgreSQL dependency.    │
│                                                                        │
│ The constraint remains active (confidence: 0.91). ChromaDB is used     │
│ alongside SQLite for semantic indexing only; SQLite remains the        │
│ authoritative record store and serves as the fallback when ChromaDB   │
│ is unavailable.                                                        │
│                                                                        │
│ Source: CONSTRAINT memory · commit 8f32a9b · storage/db.py            │
╰────────────────────────────────────────────────────────────────────────╯
```

### Explaining a file's engineering history

```
$ chronos explain chronos/core/query.py

╭──────────── Engineering History: chronos/core/query.py ────────────────╮
│                                                                         │
│ ## DECISION                                                             │
│ - QueryEngine uses hybrid retrieval: ChromaDB for semantic search with  │
│   a lexical SQLite fallback — commit · core/query.py                    │
│                                                                         │
│ ## CONSTRAINT                                                           │
│ - Chroma queries are executed on a daemon thread with a 5-second        │
│   timeout to prevent embedding backend failures from blocking the CLI   │
│   — commit · core/query.py                                              │
│ - Source evidence is bounded to 700 characters and 2 files per query   │
│   to stay within LLM context budgets — commit · core/query.py           │
│                                                                         │
│ ## PATTERN                                                              │
│ - Related components are derived from import-graph edges in source      │
│   files rather than from stored metadata — commit · core/query.py       │
│                                                                         │
│ ## GIT EVIDENCE                                                         │
│ ### `8f32a9b` — feat: add hybrid retrieval with chromadb fallback       │
│ Direct Git evidence: author; 2026-07-12; core/query.py                  │
╰─────────────────────────────────────────────────────────────────────────╯
```

### Asking about a past failure

```
$ chronos ask "Were there any problems with the original evidence synthesis approach?"

╭─────────────────────────── Chronos Answer ────────────────────────────╮
│                                                                        │
│ The engineering history records one relevant failure:                  │
│                                                                        │
│ Early synthesis attempted to create an activity record for every       │
│ individual file modification event. This produced a large volume of    │
│ low-signal database records. The boundary detector was introduced to   │
│ require a minimum batch size (3 modified files) or an explicit Git     │
│ commit before synthesis triggers.                                      │
│                                                                        │
│ Source: FAILURE memory · confidence 0.87 · core/synthesizer.py        │
╰────────────────────────────────────────────────────────────────────────╯
```

---

## LLM Provider Support

Chronos detects your configured provider from environment variables at startup. Priority order: **Groq → Gemini → OpenAI → Mock**.

| Provider | Environment Variable | Notes |
|---|---|---|
| Groq | `GROQ_API_KEY` | Fast inference; recommended for indexing large histories |
| Google Gemini | `GEMINI_API_KEY` | `google-generativeai` SDK |
| OpenAI | `OPENAI_API_KEY` | `openai` SDK |
| Mock | *(none required)* | Deterministic offline responses for testing |

The `LLMProvider` abstract base class exposes exactly two methods:

```python
def extract_memories(self, system_prompt: str, content: str) -> str:
    """Return a JSON string of extracted engineering memories."""

def answer_question(self, system_prompt: str, context: str, question: str) -> str:
    """Return a history-grounded answer."""
```

Adding a new provider requires implementing these two methods and registering the class in `provider.py`.

---

## Repository Layout

```
chronos/
├── .env.example              # API key configuration template
├── build_backend.py          # PEP 517 / PEP 660 compliant build backend
├── pyproject.toml            # Package metadata and entry points
├── requirements.txt          # Pinned runtime dependencies
├── docs/
│   ├── audit_report.md       # Security audit, red-team & remediation report
│   └── RED_TEAM_ANALYSIS.md  # Adversarial evaluation findings
└── chronos/
    ├── cli.py                # Typer CLI: index · ask · explain · run · config · status · stop
    ├── config/               # Provider configuration CLI & ConfigManager
    ├── core/
    │   ├── archaeology.py    # Git history mining (ArchaeologyEngine)
    │   ├── context_builder.py# Memory selection budget
    │   ├── context_engine.py # Retrieval orchestration (ContextEngine)
    │   ├── extractor.py      # Commit → EngineeringMemory (MemoryExtractor)
    │   ├── lifecycle.py      # Daemon process state management
    │   ├── query.py          # Hybrid retrieval engine (QueryEngine)
    │   ├── ranker.py         # In-memory relevance ranking (ContextRanker)
    │   ├── reasoning.py      # Activity → memory derivation (ReasoningEngine)
    │   ├── synthesizer.py    # Evidence synthesis daemon (ActivitySynthesizer)
    │   ├── telemetry.py      # No-op telemetry shim (ChromaDB override)
    │   ├── evidence/
    │   │   ├── base.py       # Thread-safe evidence buffer
    │   │   ├── boundary.py   # Semantic activity boundary detection
    │   │   ├── filesystem_collector.py  # Watchdog-based file event collector
    │   │   └── models.py     # EvidenceItem · EngineeringActivity
    │   └── llm/
    │       ├── provider.py   # LLMProvider ABC + factory
    │       ├── openai_impl.py
    │       ├── groq_impl.py
    │       ├── gemini_impl.py
    │       ├── consistency.py# Confidence calibration
    │       └── mock.py       # Offline test provider
    ├── memory/
    │   ├── models.py         # EngineeringMemory · MemoryType · ConfidenceState
    │   └── schema.py         # SQLite persistence (MemoryStore)
    └── utils/
        ├── prompts.py        # Centralized LLM prompt templates
        └── renderer.py       # ContextResult → Markdown (ContextRenderer)
```

---

## Why This Helps AI Agents

AI coding agents have two failure modes that Chronos directly addresses:

**1. Proposing changes that violate still-active constraints**

An agent editing a storage layer does not know that a PostgreSQL migration was attempted and reverted two months ago because of an environmental constraint. It will propose PostgreSQL again. With Chronos, the retrieval pipeline surfaces that `CONSTRAINT` memory before the agent generates code.

**2. Reintroducing patterns that already failed**

An agent implementing a retry mechanism will not know that a previous retry implementation caused duplicate payments and had to be removed. Chronos surfaces the `FAILURE` memory that explains exactly what went wrong and why.

The context Chronos injects is structured rather than raw: typed, confidence-scored, commit-attributed, and pre-filtered. The LLM receives specific engineering facts, not an unstructured dump of history for it to summarize.

```mermaid
flowchart LR
    subgraph without ["Without Chronos"]
        A1[AI Agent] -->|only sees current code| B1[Proposes changes]
        B1 --> C1["May violate constraints\nMay reintroduce failures"]
    end

    subgraph with ["With Chronos"]
        A2[AI Agent] -->|receives structured history| B2[Proposes changes]
        B2 --> C2["Aware of decisions\nAware of constraints\nAware of failures\nAware of patterns"]
    end
```

Chronos does not replace the agent. It equips it.

---

## Current Limitations

Chronos is designed as a focused engineering memory middleware. Current architectural boundaries include:

- **Historical Index Depth**: Batch indexing (`chronos index`) defaults to the 50 most recent Git commits.
- **Repository-Local Scope**: Knowledge stores (`.chronos/`) operate per Git repository; multi-repository memory graphs are not yet linked.
- **Git Working Tree Requirement**: Chronos must run inside a valid non-bare Git repository.
- **Deduplication Heuristics**: Memory deduplication relies on a token-overlap ratio (≥ 80%) rather than full semantic graph unification.
- **Context Budget Caps**: Query context limits supporting code snippets to 2 files (~700 chars each) and Git evidence to 2 commits (~1,200 chars diff each).

---

## Technical Notes

- **Storage location:** `.chronos/chronos.db` (SQLite) and `.chronos/chroma_store/` (ChromaDB vector index) are created at the project root on first use.
- **Chroma telemetry:** Chronos overrides ChromaDB's default telemetry with a no-op implementation. No usage data leaves your machine.
- **Context budget:** Source evidence is bounded to 700 characters per file (2 files maximum). Git diff evidence is bounded to 1,200 characters per commit (2 commits maximum). These limits protect LLM context budgets.
- **Duplicate suppression:** The `ReasoningEngine` detects existing active memories with 80% or greater token overlap and strengthens the existing record rather than creating a duplicate.
- **Lexical fallback:** If ChromaDB is unavailable or times out (5-second threshold), `QueryEngine` falls back to scored lexical matching over the SQLite store. No query silently returns empty results.
- **Concurrency, security & build hardening (`docs/audit_report.md`):** Uses SQLite WAL mode with `busy_timeout=5000`, atomic Chroma/SQLite rollback, `filelock`-guarded daemon PID lifecycle, case-insensitive dotfile path rejection, dynamic code-fence sanitization against indirect prompt injection, and PEP 517/660 editable wheel support (`build_backend.py`).

---

## License

MIT — see `LICENSE` for details.

---

<div align="center">

**OpenAI Hackathon 2026** · Built with Python 3.11, GitPython, ChromaDB, SQLite, Pydantic, Typer, and Rich.

*Git remembers what changed. Chronos remembers why.*

</div>
