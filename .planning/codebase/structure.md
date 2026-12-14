---
generated: true
generated_from: 06999f96fa592af2ec183a4beb39713ef493b70d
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
| `main.py` | TUI launch and headless smoke mode |
| `tui_app.py` | Textual application shell (`AIModelViewer`) |
| `cli.py` | Click CLI (`cli` group) |
| `api_server.py` | Localhost REST API server (`run_server()`) |
| `config.py` | Pydantic settings (`settings`: endpoints, paths, limits, theme) |

## Packages

### `app/` — TUI controllers and widgets

Thin Textual shell in `tui_app.py`; behavior lives in controllers sharing
one `app/search_results_state.SearchResultsState`: `search_controller.py`
(search lifecycle/workers), `download_controller.py` +
`download_tracker.py` (download state/polling), `status_bar.py` (system
info/header), `results_table.py` (table rendering), `view_layout.py`
(layout/CSS/themes), `modals.py` + `responsive_modals.py` (detail/compare
modals), `model_details.py`, `widgets.py`, `download_progress.py`.

### `core/` — domain services (no UI)

- `core/scoring.py` — result enrichment and fit scoring.
- `core/model_intelligence.py` — model-size estimation, MoE detection,
  Plan Mode quantization estimates.
- `core/hardware.py` — CPU/GPU/RAM probing (psutil, NVML, fallbacks).
- `core/cache_db.py` — SQLite metadata/model cache.
- `core/model_facts.py`, `core/models.py`, `core/utils.py`,
  `core/artifacts.py` — typed facts, shared formatting/estimation helpers.
- `core/http_client.py` — shared pooled `requests` session factory.
- `core/http_server.py` — threaded HTTP server base.
- `core/diagnostics.py` — `doctor` endpoint/path/runtime probes.
- `core/endpoint_url.py` — provider base-URL validation.
- `core/errors.py` — `ProviderError` structured diagnostics.
- `core/logging_.py` — logging setup (not yet wired into entry points, #194).

### `providers/` — model sources

`base.py` (`SearchResult`, `BaseProvider` contract), `capabilities.py`
(per-provider capability declarations), `discovery.py` (runtime provider
discovery), and one module per source: `hf_provider.py`,
`ollama_provider.py`, `lmstudio_provider.py`, `docker_provider.py`,
`mlx_provider.py`.

### `downloads/` — in-process download service

`manager.py` (queue/thread-pool/cancellation), `store.py` (SQLite job
store), `backends.py` (HF and Ollama transfers), `download_manager.py`
(command building/validation), `preflight.py` (disk reservation and
destination verification), `hf_paths.py` (HF on-disk layout),
`download_lifecycle.py` (cancellation/quoting helpers),
`download_status.py`, `download_history.py`.

### `search/` — orchestration and caching

`search_orchestrator.py` (provider fan-out/fan-in used by the TUI),
`search_orchestration.py`, `search_cache.py` (in-memory search cache).

### Others

- `terminal_ui/themes.py` — Textual theme definitions.
- `results/` — result layout/presentation/text rendering helpers.
- `scripts/` — developer tooling: `dev.py` (lanes, lock, context),
  `verify_installed_package.py`, `package_candidate.py`,
  `release_check.py`, benchmarks and opt-in calibration/recovery tools.
- `tests/` — pytest suite (one `test_*.py` per area, fixtures under
  `tests/fixtures/`).
- `requirements/` — dependency intent (`requirements.in`,
  `requirements-dev.in`) and committed per-OS locks.
