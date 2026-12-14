---
generated: true
generated_from: 06999f96fa592af2ec183a4beb39713ef493b70d
generated_at: 2026-12-15
generator: .agents/prompts/refresh-context.md@v1
sources: [pyproject.toml, main.py, cli.py, api_server.py, tui_app.py, search/search_orchestrator.py, providers/base.py, downloads/manager.py, config.py]
---

# Architecture

AI Model Explorer discovers models from five provider sources, scores them
against local hardware, and downloads them in-process. The same provider
and scoring code backs three surfaces: the Textual TUI, the Click CLI, and
a localhost REST API.

## Entry points

- `main.py` — TUI launch (`tui_app.AIModelViewer`); also the `AIMODEL_SMOKE=1`
  headless smoke mode used by the smoke lane. Console: `ai-model-explorer`.
- `cli.py` — Click group `cli` (`system`, `search`, `fit`, `recommend`,
  `cache-stats`, `doctor`); diagnostics go to stderr, JSON contracts to
  stdout. Console: `ai-model-explorer-cli`.
- `api_server.py` — localhost REST API (`run_server()`); `/api/v1/models`,
  hardware plan, provider discovery. Rejects requests whose `Host` header
  does not name the local server.

## Search and scoring flow

1. The TUI calls `search/search_orchestrator.SearchOrchestrator`, which fans
   out to providers concurrently (bounded workers), groups results
   deterministically, and preserves partial failures as structured errors.
   The CLI and REST API call the provider search functions directly
   (known gap, #194).
2. Each provider returns a `providers/base.SearchResult` (results, legacy
   error strings, additive `structured_errors`, `has_more_pages`).
   `providers/capabilities.py` declares per-provider capabilities
   (pagination authority, download support) so callers do not guess.
3. Providers enrich rows via `core/scoring.enrich_result_with_scores`
   (fit, mode, size estimates from `core/model_intelligence.py` and
   `core/utils.py`). Search results are cached in SQLite
   (`core/cache_db.py`, `search/search_cache.py`) with stale fallback.

## Downloads

- `downloads/manager.DownloadManager` owns a bounded thread pool
  (`config.settings.download_max_workers`), per-job state, and cancellation
  events; `downloads/store.py` persists jobs in SQLite
  (`download_db_path` in `config.py`).
- `downloads/backends.py` executes transfers: Hugging Face via
  `huggingface_hub` streaming with etag-scoped resumable partials and
  SHA-256 verification before the partial is moved into place; Ollama via
  the local `/api/pull` stream. `downloads/download_manager.py` builds and
  validates the command/target for a job (HF target-file validation,
  full-SHA revision pinning, Ollama model-name validation).
- `downloads/preflight.py` reserves disk space and verifies resolved
  destinations; `downloads/download_lifecycle.py` holds cancellation and
  `ollama run` quoting helpers. There is no out-of-process download
  service anymore.

## Hardware and endpoints

- `core/hardware.py` probes CPU/GPU/RAM: psutil for memory/CPU, NVML
  (`nvidia-ml-py`) for NVIDIA GPUs with vendor fallbacks, registry/sysctl
  probes with timeouts. Probe failures degrade, never crash search.
- Local provider endpoints come from `config.py` settings or env vars
  (`ollama_api_base`, `LMSTUDIO_HOST`, `DOCKER_MODEL_RUNNER_HOST`) and are
  validated as plain http(s) base URLs by `core/endpoint_url.py`.
- `core/diagnostics.py` implements the `doctor` probe: no credentials, no
  redirects, no .netrc, bounded reads, allowlisted output fields.

## State locations

Runtime data (caches, download DB, downloaded models) lives under the
per-user application-data directory from `config.py` (`platformdirs`),
with legacy repo-local legacy data directory files migrated on first use. Nothing
writes into the source tree at runtime.

## Trust boundaries

- The REST API binds loopback and checks the `Host` header (#201).
- External command inputs are validated/quoted before reaching
  subprocesses (`ollama pull/rm/run`, HF downloads) (#209, #228).
- Scraped Ollama registry HTML is untrusted input: model names are
  validated before candidacy, detail URLs are quoted, redirects are not
  followed, and bodies are capped (`providers/ollama_provider.py`).
