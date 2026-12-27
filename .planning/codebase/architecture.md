---
generated: true
generated_from: 43ba9d8f2b231a8dfa6fd6dd735d6fc923894d15
generated_at: 2026-12-15
generator: .agents/prompts/refresh-context.md@v1
sources: [pyproject.toml, src/llm_model_explorer/main.py, src/llm_model_explorer/cli.py, src/llm_model_explorer/api_server.py, src/llm_model_explorer/tui_app.py, src/llm_model_explorer/search/search_orchestrator.py, src/llm_model_explorer/search/search_service.py, src/llm_model_explorer/providers/base.py, src/llm_model_explorer/downloads/manager.py, src/llm_model_explorer/config.py]
---

# Architecture

AI Model Explorer discovers models from five provider sources, scores them
against local hardware, and downloads them in-process. The same provider
and scoring code backs three surfaces: the Textual TUI, the Click CLI, and
a localhost REST API.

## Entry points

- `src/llm_model_explorer/main.py` — TUI launch (`tui_app.AIModelViewer`); also the `AIMODEL_SMOKE=1`
  headless smoke mode used by the smoke lane. Console: `llm-model-explorer`.
- `src/llm_model_explorer/cli.py` — Click group `cli` (`system`, `search`, `fit`, `recommend`,
  `cache-stats`, `doctor`); diagnostics go to stderr, JSON contracts to
  stdout. Console: `llm-model-explorer-cli`.
- `src/llm_model_explorer/api_server.py` — localhost REST API (`run_server()`); `/api/v1/models`,
  hardware plan, provider discovery. Rejects requests whose `Host` header
  does not name the local server.

## Search and scoring flow

1. The TUI calls `src/llm_model_explorer/search/search_orchestrator.SearchOrchestrator`, which fans
   out to providers concurrently (bounded workers), groups results
   deterministically, and preserves partial failures as structured errors.
   The CLI and REST API delegate to the shared sequential service
   `src/llm_model_explorer/search/search_service.search_models` (provider
   dispatch, use-case/min-fit filters, score sorting, structured-error
   forwarding); the TUI orchestrator is retained for progress streaming
   and cancellation.
2. Each provider returns a `src/llm_model_explorer/providers/base.SearchResult` (results, legacy
   error strings, additive `structured_errors`, `has_more_pages`).
   `src/llm_model_explorer/providers/capabilities.py` declares per-provider capabilities
   (pagination authority, download support) so callers do not guess.
3. Providers enrich rows via `src/llm_model_explorer/core/scoring.enrich_result_with_scores`
   (fit, mode, size estimates from `src/llm_model_explorer/core/model_intelligence.py` and
   `src/llm_model_explorer/core/utils.py`). Search results are cached in SQLite
   (`src/llm_model_explorer/core/cache_db.py`, `src/llm_model_explorer/search/search_cache.py`) with stale fallback.

## Downloads

- `src/llm_model_explorer/downloads/manager.DownloadManager` owns a bounded thread pool
  (`config.settings.download_max_workers`), per-job state, and cancellation
  events; `src/llm_model_explorer/downloads/store.py` persists jobs in SQLite
  (`download_db_path` in `src/llm_model_explorer/config.py`).
- `src/llm_model_explorer/downloads/backends.py` executes transfers: Hugging Face via
  `huggingface_hub` streaming with etag-scoped resumable partials and
  SHA-256 verification before the partial is moved into place; Ollama via
  the local `/api/pull` stream. `src/llm_model_explorer/downloads/download_manager.py` builds and
  validates the command/target for a job (HF target-file validation,
  full-SHA revision pinning, Ollama model-name validation).
- `src/llm_model_explorer/downloads/preflight.py` reserves disk space and verifies resolved
  destinations; `src/llm_model_explorer/downloads/download_lifecycle.py` holds cancellation and
  `ollama run` quoting helpers. There is no out-of-process download
  service anymore.

## Hardware and endpoints

- `src/llm_model_explorer/core/hardware.py` probes CPU/GPU/RAM: psutil for memory/CPU, NVML
  (`nvidia-ml-py`) for NVIDIA GPUs with vendor fallbacks, registry/sysctl
  probes with timeouts. Probe failures degrade, never crash search.
- Local provider endpoints come from `src/llm_model_explorer/config.py` settings or env vars
  (`ollama_api_base`, `LMSTUDIO_HOST`, `DOCKER_MODEL_RUNNER_HOST`) and are
  validated as plain http(s) base URLs by `src/llm_model_explorer/core/endpoint_url.py`.
- `src/llm_model_explorer/core/diagnostics.py` implements the `doctor` probe: no credentials, no
  redirects, no .netrc, bounded reads, allowlisted output fields.

## State locations

Runtime data (caches, download DB, downloaded models) lives under the
per-user application-data directory from `src/llm_model_explorer/config.py` (`platformdirs`),
with legacy repo-local legacy data directory files migrated on first use. Nothing
writes into the source tree at runtime.

## Trust boundaries

- The REST API binds loopback and checks the `Host` header (#201).
- External command inputs are validated/quoted before reaching
  subprocesses (`ollama pull/rm/run`, HF downloads) (#209, #228).
- Scraped Ollama registry HTML is untrusted input: model names are
  validated before candidacy, detail URLs are quoted, redirects are not
  followed, and bodies are capped (`src/llm_model_explorer/providers/ollama_provider.py`).
