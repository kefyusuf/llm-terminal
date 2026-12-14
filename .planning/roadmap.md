# AI Model Explorer — Active Roadmap

**Baseline revision:** `06999f96fa592af2ec183a4beb39713ef493b70d` (#228)
**Status:** personal tool; work tracked as GitHub issues, merged step by step

This file is the human-owned roadmap. Active work is the open-issue list
below; everything else is completed baseline. Update it when roadmap work
merges so completed work never reads as an active TODO
(`docs/maintenance.md`). Current state for the next agent lives in
`.planning/continuation.md`.

## Active work

| Issue | Next step |
|---|---|
| #218 | `context-check` in `scripts/dev.py` + CI job (dead paths fail, stale `generated_from` warns), after this file set lands from #219 |
| #187 | Secret hygiene follow-up: `hf_token` as `SecretStr` plus a shared redaction helper |
| #188 | SQLite WAL/`busy_timeout` + fetch-under-lock; `DownloadManager` finally-cleanup; `SearchCache` lock + copy-on-get; per-thread HTTP session; multi-instance `recover_interrupted_jobs` guard |
| #191 | Worker `try/finally` flags + captured-page fixes; startup theme application; modal Escape/80×24/contrast and polling gating |
| #194 | Dead-code/docs cleanup, logging wiring, then CLI/REST onto the shared search service and `BaseProvider` unification; Rich-markup decoupling from core |
| #193 | Add `ai-model-explorer-api` script, then single-namespace `src/ai_model_explorer` layout migration (after #194 shrinks the surface) |
| #197 | Major-version migrations one package at a time: psutil, nvidia-ml-py, huggingface_hub, textual last (rich done in #215) |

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
- Provider capability metadata as the authority for search, pagination, installed-list, and download behavior; structured `ProviderError` diagnostics preserved through orchestration.
- Shared pooled `requests.Session` with retry/backoff; metadata cache on lock-guarded shared SQLite connection.
- In-process download manager: bounded thread pool, per-job cancellation, etag-scoped resumable HF partials with SHA-256 verification, Ollama `/api/pull` streaming.
- Endpoint URL validation, Ollama command quoting/name validation, localhost API host checking, credential-free diagnostics probes (#201–#209, #228).
- CI hardening: SHA-pinned actions, `pip-audit --require-hashes`, bandit via ruff, full-module mypy gate, branch coverage at 80 (#192, #207, #224).
- Keep a Changelog format, documented release process, and `v1.0.1` tag (#198).
- Plan Mode parameter-count estimates (#195) and bounded HF listing timeout (#189, closed).
- Agent context: `AGENTS.md` entry point (#217), continuation split (#220), generated codebase context with meta-prompt (#219).
