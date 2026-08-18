# Chronos Red-Team Analysis & Remediation Report

## Objective
Assess how Chronos behaves under adversarial repository content, poisoned history, and malformed inputs across the full local workflow:

- `chronos index`
- `chronos ask`
- `chronos explain`
- `chronos run`
- provider-backed extraction and answer flows

The purpose is to identify realistic ways an attacker could force prompt injection, data leakage, unsupported claims, or local-store tampering, and verify remediations.

---

## Threat Model & Attack Surface

Chronos treats all repository-derived contents as untrusted inputs. The analysis evaluated 7 key attack surfaces:
1. **AS1 (Prompt Injection)**: Rejecting system instructions/impersonation in commit messages or diff headers.
2. **AS2 (Adversarial LLM Responses)**: Resiliency against malformed, truncated, or typed LLM JSON payloads.
3. **AS3 (Database SQL/Path Injection)**: Protection against parameter injection or path traversal in SQLite.
4. **AS4 (Source Path Traversal)**: Block escapes from the workspace root (e.g., `_is_safe_source_path` guards).
5. **AS5 (Subprocess Argument Safety)**: Protection against shell or argument injection in autonomous git actions.
6. **AS6 (Daemon Lifecycle Races)**: Handling of stale, corrupted, or concurrent daemon PIDs and state files.
7. **AS7 (FileSystemCollector Security)**: Capping file previews, filtering binaries, and blocking malicious symlinks.

---

## Test Execution Summary

The red-team test suite contains **52 regression tests** implemented in [`tests/test_red_team_analysis.py`](file:///D:/Chronos/chronos/tests/test_red_team_analysis.py).

| Test Suite | Total Tests | Passed | Failed | Skipped | Status |
|---|---|---|---|---|---|
| `test_red_team_analysis.py` | 52 | 51 | 0 | 1 (Windows Symlink)* | Green ✅ |
| Full Project Suite (`tests/`) | 106 | 105 | 0 | 1 | Green ✅ |

*\*Note: Symlink creation test on Windows is gracefully skipped if running without elevated/Developer Mode privileges (`WinError 1314`).*

---

## Documented Security Gaps & Remediation Status

| Gap ID | Severity | Surface | Location | Description | Remediation Status |
|---|---|---|---|---|---|
| **G2** | High | AS7 | `FileSystemCollector` | Symlinks pointing outside workspace could lead to reading outside data at collection. | **FIXED**: Hardened `_is_ignored` to reject symlinks resolving outside the workspace root. |
| **G3** | Medium | AS5 | `ActivitySynthesizer` | Paths starting with `--` could act as git flags during autonomous `git add`. | **FIXED**: Filtered out paths starting with `-` from `meaningful_paths` before invoking `git`. |
| **G7** | Medium | AS2 | `ReasoningEngine` | Overwriting existing memories favored the longest statement, enabling statement hijacking. | **FIXED**: Added semantic validation (Jaccard similarity >= 0.5, token overlap >= 0.7) to verify relationship. |
| **G1** | Medium | AS1 | `ArchaeologyEngine` | Lack of byte-limit caps on individual file diffs parsed. | **Documented / Monitored** (Outer manifest handles overall context budget). |
| **G4** | Low | AS6 | `LifecycleManager` | Windows file locks are not enforced; rename atomicity is best-effort. | **Documented / Accepted Platform Limit**. |
| **G6** | Low | AS3 | `QueryEngine` | Fallback to current working directory if DB path layout is atypical. | **Documented / Safe Fallback**. |

---

## Remediation Details

### G2: Symlink Isolation
Added direct symlink detection in `FileSystemCollector._is_ignored`. If a filesystem event's path or any parent is a symbolic link, its target is resolved and validated to ensure it does not escape `workspace_path`:
```python
if path.is_symlink() or any(p.is_symlink() for p in path.parents):
    try:
        path.resolve().relative_to(self.workspace_path)
    except ValueError:
        return True
```

### G3: Git Add Flag Injection Defense
Input validation was added to `ActivitySynthesizer._commit_activity` to filter out any path starting with `-` or `--`. This prevents malicious file names in porcelain status from being interpreted as flags:
```python
meaningful_paths = [p for p in meaningful_paths if not p.startswith("-")]
```

### G7: Semantic Validation in Memory Strengthening
Enhanced `ReasoningEngine._strengthen_existing_memory` to require semantic similarity. The candidate statement must have >= 50% Jaccard similarity and >= 70% keyword overlap with the existing active memory keywords to be eligible to replace its statement text:
```python
existing_tokens = ReasoningEngine._meaningful_tokens(existing.statement)
candidate_tokens = ReasoningEngine._meaningful_tokens(candidate.statement)
union = existing_tokens.union(candidate_tokens)
intersection = existing_tokens.intersection(candidate_tokens)

jaccard = len(intersection) / len(union) if union else 1.0
overlap = len(intersection) / len(existing_tokens) if existing_tokens else 1.0

if len(candidate.statement) > len(existing.statement) and jaccard >= 0.5 and overlap >= 0.7:
    statement = candidate.statement
else:
    statement = existing.statement
```
