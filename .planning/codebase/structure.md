---
generated: true
generated_from: dd7e3bf914b210149e50c023fc48ade5b2ee2876
generated_at: 2026-12-15
generator: .agents/prompts/refresh-context.md@v1
sources: [pyproject.toml, scripts/dev.py, main.py, cli.py, api_server.py, tui_app.py, config.py]
---

# Structure

Flat distribution (no src layout yet, #193): `pyproject.toml` declares
five top-level modules and finds packages at the repo root
(`app`, `core`, `downloads`, `providers`, `search`, `terminal_ui`,
`results`). New code goes in the matching package below; new top-level
entry modules must be added to `py-modules` in `pyproject.toml`.

## Top-level modules

| Module | Role |
|---|---|
| `src/llm_model_explorer/main.py` | TUI launch and headless smoke mode |
| `src/llm_model_explorer/tui_app.py` | Textual application shell (`AIModelViewer`) |
| `src/llm_model_explorer/cli.py` | Click CLI (`cli` group) |
| `src/llm_model_explorer/api_server.py` | Localhost REST API server (`run_server()`) |
| `src/llm_model_explorer/config.py` | Pydantic settings (`settings`: endpoints, paths, limits, theme) |

## Packages

### `src/llm_model_explorer/app/` — TUI controllers and widgets

Thin Textual shell in `src/llm_model_explorer/tui_app.py`; behavior lives in controllers sharing
one `src/llm_model_explorer/app/search_results_state.SearchResultsState`: `search_controller.py`
(search lifecycle/workers), `download_controller.py` +
`download_tracker.py` (download state/polling), `status_bar.py` (system
info/header), `results_table.py` (table rendering), `view_layout.py`
(layout/CSS/themes), `modals.py` + `responsive_modals.py` (detail/compare
modals), `model_details.py`, `widgets.py`, `download_progress.py`.

### `src/llm_model_explorer/core/` — domain services (no UI)

- `src/llm_model_explorer/core/scoring.py` — result enrichment and fit scoring.
- `src/llm_model_explorer/core/model_intelligence.py` — model-size estimation, MoE detection,
  Plan Mode quantization estimates.
- `src/llm_model_explorer/core/hardware.py` — CPU/GPU/RAM probing (psutil, NVML, fallbacks).
- `src/llm_model_explorer/core/cache_db.py` — SQLite metadata/model cache.
- `src/llm_model_explorer/core/model_facts.py`, `src/llm_model_explorer/core/models.py`, `src/llm_model_explorer/core/utils.py`,
  `src/llm_model_explorer/core/artifacts.py` — typed facts, shared formatting/estimation helpers.
- `src/llm_model_explorer/core/http_client.py` — shared pooled `requests` session factory.
- `src/llm_model_explorer/core/http_server.py` — threaded HTTP server base.
- `src/llm_model_explorer/core/diagnostics.py` — `doctor` endpoint/path/runtime probes.
- `src/llm_model_explorer/core/endpoint_url.py` — provider base-URL validation.
- `src/llm_model_explorer/core/errors.py` — `ProviderError` structured diagnostics.
- `src/llm_model_explorer/core/logging_.py` — logging setup (not yet wired into entry points, #194).

### `src/llm_model_explorer/providers/` — model sources

`base.py` (`SearchResult`, `BaseProvider` contract), `capabilities.py`
(per-provider capability declarations), `discovery.py` (runtime provider
discovery), and one module per source: `hf_provider.py`,
`ollama_provider.py`, `lmstudio_provider.py`, `docker_provider.py`,
`mlx_provider.py`.

### `src/llm_model_explorer/downloads/` — in-process download service

`manager.py` (queue/thread-pool/cancellation), `store.py` (SQLite job
store), `backends.py` (HF and Ollama transfers), `download_manager.py`
(command building/validation), `preflight.py` (disk reservation and
destination verification), `hf_paths.py` (HF on-disk layout),
`download_lifecycle.py` (cancellation/quoting helpers),
`download_status.py`, `download_history.py`.

### `src/llm_model_explorer/search/` — orchestration and caching

`search_orchestrator.py` (provider fan-out/fan-in used by the TUI),
`search_orchestration.py`, `search_cache.py` (in-memory search cache).

### Others

- `src/llm_model_explorer/terminal_ui/themes.py` — Textual theme definitions.
- `src/llm_model_explorer/results/` — result layout/presentation/text rendering helpers.
- `scripts/` — developer tooling: `dev.py` (lanes, lock, context),
  `verify_installed_package.py`, `package_candidate.py`,
  `release_check.py`, benchmarks and opt-in calibration/recovery tools.
- `tests/` — pytest suite (one `test_*.py` per area, fixtures under
  `tests/fixtures/`).
- `requirements/` — dependency intent (`requirements.in`,
  `requirements-dev.in`) and committed per-OS locks.
