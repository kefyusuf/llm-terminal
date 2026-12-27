# Repository Structure

## Root Principles

- Keep root focused on entrypoints and project metadata.
- Group domain modules into packages once a flat prefix family forms.
- Store runtime databases, logs, and downloaded models in OS-specific per-user application-data directories by default; `src/llm_model_explorer/config.py` exposes path overrides.
- Store dependency intent and lock files under `requirements/`.
- Store implementation notes and release artifacts under `docs/`.

## Current Layout

```text
llm-terminal/
  api_server.py
  app/
  cli.py
  config.py
  core/
  main.py
  pyproject.toml
  README.md
  docs/
  downloads/
  providers/
  requirements/
  results/
  scripts/
  search/
  terminal_ui/
  tests/
  tui_app.py
  .planning/
```

## Package Boundaries

- `src/llm_model_explorer/app/`: runtime viewer extensions, responsive startup, modals, widgets, search state, and TUI-side download coordination.
- `src/llm_model_explorer/downloads/`: in-process download manager, provider backends, SQLite history,
  download state, artifact preflight and provider argument helpers.
- `src/llm_model_explorer/core/`: shared cache persistence, hardware detection, logging, model metadata, scoring, quantization, and parsing helpers.
- `src/llm_model_explorer/results/`: results-table layout, formatting, and filtering.
- `src/llm_model_explorer/search/`: in-memory search cache, provider-aware pagination helpers, and parallel search orchestration with cancellation and diagnostics.
- `scripts/`: developer, release, and maintenance entry scripts (Python and batch wrappers).
- `src/llm_model_explorer/terminal_ui/`: theme/style assets and isolated legacy UI internals.
- `src/llm_model_explorer/providers/`: external provider integrations.

## Runtime Entry Paths

- TUI: `src/llm_model_explorer/main.py` -> `tui_app.AIModelViewer` (Textual `App`). The app owns widgets,
  bindings, and timers and composes controllers that share one `SearchResultsState`:
  `StatusController` (`src/llm_model_explorer/app/status_bar.py`), `LayoutController` (`src/llm_model_explorer/app/view_layout.py`),
  `ResultsTableView` (`src/llm_model_explorer/app/results_table.py`), `SearchController`
  (`src/llm_model_explorer/app/search_controller.py`), `DownloadController` (`src/llm_model_explorer/app/download_controller.py`,
  wrapping `src/llm_model_explorer/app/download_tracker.DownloadTracker`), and `DetailsController`
  (`src/llm_model_explorer/app/model_details.py`).
- CLI: `src/llm_model_explorer/cli.py` calls shared hardware/scoring services and provider search functions directly; it does not route every search through the TUI orchestrator.
- REST: `src/llm_model_explorer/api_server.py` owns its HTTP handlers and currently searches Ollama and Hugging Face.
- Downloads: the TUI owns `downloads.manager.DownloadManager`; bounded worker threads
  call `src/llm_model_explorer/downloads/backends.py`, while `src/llm_model_explorer/downloads/store.py` persists job history.
  App exit cancels and joins workers. Startup marks abandoned queued/running jobs
  interrupted; submitting again resumes retained HF partial files or Ollama pulls.

`src/llm_model_explorer/tui_app.py` is a thin Textual shell; behavior lives in the controllers above (asynchronous startup, provider selectors, live-first stale-cache fallback, table-content consistency). Change the controller that owns the behavior rather than adding methods to the app shell.

Search results use `providers.base.SearchResult` and model dictionaries described by `core.models.ModelResult`. The orchestrator returns `SearchOutcome`; the TUI applies it to `src/llm_model_explorer/app/search_results_state.py` and renders it through `src/llm_model_explorer/results/` helpers. Provider capabilities, rather than result counts, govern pagination and download support.

There are two distinct caches: `src/llm_model_explorer/search/search_cache.py` holds in-process search pages; `src/llm_model_explorer/core/cache_db.py` persists metadata and hardware snapshots in SQLite. The stale search fallback is limited to retained entries in the current process.

Download status updates can use `DataTable.update_cell()` when ordered model content and column layout stay unchanged. The runtime viewer invalidates that fast path when rendered content changes; structural changes still rebuild rows.

## Next Refactor Candidates

- Re-evaluate the remaining root-level shared modules only after a clearer ownership boundary emerges.
