# Changelog

All notable changes to this project will be documented in this file.

## [2026-12-07] Security Audit Remediation, Config CLI & Packaging Sync

### Added
- Added `chronos config` CLI (`chronos/config/`) for managing LLM providers, masked API keys, and telemetry settings (`ExecutionTelemetry`).
- Added explicit offline `MockProvider` warning banner and interactive credential setup prompts in `chronos/cli.py`.
- Added comprehensive security audit and adversarial evaluation report (`docs/audit_report.md`) plus adversarial, telemetry, config, provider, CLI startup, and stress-harness test suites (`tests/`).
- Added PEP 660 editable install hooks (`get_requires_for_build_editable`, `prepare_metadata_for_build_editable`, `build_editable`) and `PKG-INFO` sdist support in `build_backend.py`.

### Changed
- Hardened SQLite concurrency (WAL mode, `busy_timeout`, atomic dual-store rollback in `chronos/memory/schema.py`), daemon lifecycle locking (`chronos/core/lifecycle.py`), filesystem boundary validation (`filesystem_collector.py`), and prompt/context sanitization (`context_renderer`, `prompt_builder.py`, `extractor.py`, `query.py`, `reasoning.py`, `synthesizer.py`).
- Updated LLM provider implementations (`groq_impl.py`, `gemini_impl.py`, `openai_impl.py`, `mock.py`, `provider.py`) and `README.md` CLI/layout/technical documentation.
