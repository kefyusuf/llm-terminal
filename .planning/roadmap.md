# AI Model Explorer — Active Roadmap

**Baseline revision:** `1ed39958b5208cdb8a2cb5d7b196e8b76c130901` (#261)
**Status:** personal tool; work tracked as GitHub issues, merged step by step

This file is the human-owned roadmap. Active work is the open-issue list
below; everything else is completed baseline. Update it when roadmap work
merges so completed work never reads as an active TODO
(`docs/maintenance.md`). Current state for the next agent lives in
`.planning/continuation.md`.

## Active work

No tracked issues are open. New work starts as a GitHub issue with
acceptance criteria, then lands as small PRs with exact-head CI evidence.

## Delivery principles

1. Prefer small, reversible PRs with a single acceptance contract.
2. Treat exact-head CI evidence as the merge gate. A new head SHA invalidates prior green evidence.
3. Preserve existing public contracts unless the PR explicitly changes them.
4. Add focused regression coverage for every correctness fix before merge.
5. Keep provider failures observable: no silent false-success paths.
6. Review documentation after every successful merge. Update affected docs in the same PR when practical; otherwise open an immediate narrow docs follow-up before unrelated feature work.
7. Raise quality gates only when the repository already passes them; do not weaken tests or exclusions to make a gate green.

## Completed baseline

Implemented and verified; do not re-open as generic tasks:

- Modular TUI controllers sharing one search-results state; Textual-independent `SearchOrchestrator` with bounded workers and cancellation polling.
- Provider capability metadata as the authority for search, pagination, installed-list, and download behavior; structured `ProviderError` diagnostics preserved through orchestration. All five providers inherit `BaseProvider` (#239).
- Shared search service (`src/ai_model_explorer/search/search_service.py`) for CLI and REST: provider dispatch, use-case/min-fit filters, score sorting, structured-error forwarding (#247). Decomposition of orchestrator/provider search functions (#252).
- Shared pooled `requests.Session` per thread (`src/ai_model_explorer/core/http_client.py`) with retry/backoff; metadata cache on lock-guarded shared SQLite connection with WAL + busy timeout and fetch-under-lock reads (#231, #232).
- In-process download manager: bounded thread pool, per-job cancellation, exclusive DB ownership for recovery, lock-free I/O paths, abortable Ollama streams, etag-scoped resumable HF partials with SHA-256 verification (#231–#233, #250).
- Endpoint URL validation, Ollama command quoting/name validation, localhost API host checking, credential-free diagnostics probes, SecretStr HF token storage, and secret redaction in logs/failure details (#201–#209, #228, #240).
- TUI hardening (#234–#237): worker-flag guards and registry locking, captured search page, startup Ollama race fix, CSS-variable theming applied at startup with clean cycling, modal Escape/80x24/WCAG-AA fixes, idle poll gate, off-UI-thread download actions and clipboard copy.
- CI hardening: SHA-pinned actions, `pip-audit --require-hashes`, bandit via ruff, full-module mypy gate, branch coverage at 80, verify matrix 3.11–3.14 (#192, #207, #224).
- Keep a Changelog format, documented release process, and `v1.0.1` tag (#198, #225).
- Plan Mode parameter-count estimates (#195) and bounded HF listing timeout (#189, closed).
- Agent context: `AGENTS.md` entry point (#217), continuation split (#220), generated codebase context with meta-prompt (#219), `context-check` CI gate (#218).
- Single-namespace src layout `src/ai_model_explorer` with `ai-model-explorer-api` script (#248); pyproject-sourced dependency locks with drift gate (#249).
- Dependency majors: rich 15 (#215), psutil 7 (#241), nvidia-ml-py 13 (#242), huggingface_hub 2.x (#243, #244), textual 8.2.8 (#246).
- Architecture (#194): shared search service for CLI/REST with logging wired and redacted; all providers on BaseProvider; plain fit fields with markup confined to the app layer; orchestrator/provider search functions decomposed. The TUI keeps its streaming orchestrator by design (progress callbacks + mid-flight cancellation differ from the sequential service).
- Security/dependency round (#256–#261, 2026-12-26): Windows locks regenerated natively to the Linux-proven patched versions (all 38 Dependabot alerts closed), PyYAML 6.0.5 on both platforms (CVE-2026-142207), mypy 2.5.0, ruff 0.17.8, urllib3 2.8.1, huggingface_hub 2.8.0 — every lock change generated per-OS, never hand-edited.
