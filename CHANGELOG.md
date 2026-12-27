# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Release-significant changes are recorded under [Unreleased] while in development
and grouped into a versioned section when a release is tagged; see the release
process in `docs/maintenance.md`.

## [Unreleased]

## [2.0.0] - 2026-12-27

### Added

- KV/context-aware search-result fit and context scores: a new `target_context` setting (default 4096, env `AIMODEL_TARGET_CONTEXT`, bounded) drives KV-inclusive fit and declared-context-capacity scoring when a result carries architecture facts. `kv_aware_fit_score` adds KV-cache + overhead memory at the target context (reusing the gated KV formula); `context_capacity_score` scores declared supported context vs target (real capacity, not a size proxy). Enrichment applies these only for facts-bearing results (provenance `kv_inclusive_memory` / `declared_context_capacity`); without facts the legacy size proxies are unchanged. `fetch_ollama_model_facts` reads declared facts for an installed Ollama model (bounded /api/version + /api/tags + /api/show, graceful None) and the CLI `scores` command uses them when present, falling back to the name-based heuristic otherwise.

- Speed-aware quantization selection: `select_speed_aware_quant` picks the fastest acceptable-quality quantization that fits (default quality floor Q4_K_M), avoiding a slower "optimal" high quant when a faster acceptable one fits — complementing `select_best_quant` (highest quality that fits, contract unchanged). `plan MODEL` now shows both a quality-max and a speed-aware pick against detected hardware (additive `quant_picks` JSON field + printed lines); the quant requirements table is unchanged.

- Measurement-first personal calibration loop: `calibration add --report` derives a per-machine speed calibration from a measured Ollama calibration report and persists it (`speed_calibration.json` in the user-data dir). The speed estimate uses the measured throughput only for the exact calibrated model/backend/mode (provenance marks speed `measured`, basis `measured_calibration`); other models/dimensions stay heuristic and the composite remains heuristic. No extrapolation, no benchmark corpus; absent a store, scoring is unchanged.

- `plan MODEL --facts` now reports a **context-aware fit verdict** (`context_aware_fit`): the KV-inclusive required memory (weights + KV cache + reserved overhead) from the gated llama-architecture scenario is classified against detected VRAM/RAM capacity into `GPU` / `GPU+CPU` / `CPU` / `No Fit`, exposed additively in the JSON envelope and as a printed line. Unsupported scenarios return `unknown` with a reason (no false verdict); the estimate stays heuristic (`measured: false`). Search-result scoring is unchanged.

- Added a bounded, opt-in local Ollama calibration tool with exact installed identity, cloud-disabled checks, excluded warmup, separate timing metrics and prediction-error reports; a broad comparable inference corpus remains pending and existing scoring is unchanged.

- Added saved-runtime metadata memory scenarios with explicit context, concurrency, weight split, cache placement and provenance; retained existing scores and rejected unsupported cache layouts without fabricated estimates.

- Added read-only HF download plans, transactionally reserved known disk bytes, repository/revision destinations, auxiliary-tree checks and completion byte/digest validation; preserved active jobs during service upgrades and limited fallback termination to client-owned processes.

- Carried versioned upstream artifact/license/byte/digest metadata through HF search/detail cache, durable jobs and REST/CLI JSON; displayed declarations in the scrollable TUI detail screen without implying permission or parsing metadata markup.

- Added an opt-in fresh-process startup measurement harness with bounded collection, nearest-rank p95 budgets, explicit failure accounting and preserved Windows raw samples.

- Made REST provider listing return cached/pending availability immediately with additive discovery freshness/error metadata, single-flight refresh and retry after failed probes.

- Added canonical provider capabilities for Ollama, Hugging Face, LM Studio, Docker Model Runner, and MLX and moved pagination/download/search decisions away from UI heuristics.

- Added parallel multi-provider search orchestration with bounded workers, deterministic result grouping, cancellation polling, partial-result preservation, and provider-authoritative pagination.

- Added structured provider diagnostics (`ProviderError`) alongside legacy human-readable errors and preserved them through search orchestration.

- Added schema-1 search/hardware-plan JSON and offline saved-search comparison while preserving recommendation JSON arrays, score values, artifact/provenance unknowns and stderr diagnostics; exercised the new offline commands in installed package consumers.

- Exposed additive heuristic score provenance in REST/CLI JSON and estimate explanations in CLI scores and TUI comparison, preserving numeric scoring and legacy rows without metadata.

- Added explicit `doctor` diagnostics with a shared network deadline, offline mode, shareable JSON, storage/CA checks and actionable runtime/TLS failures without exporting private configuration.

- REST `/api/v1/models` now preserves provider `errors` and additive `structured_errors`, allowing partial models and diagnostics to coexist without changing the existing HTTP-200 partial-success contract.

- Added hardware-aware search caching with stale-entry fallback for TUI disconnected/offline recovery.

- Added service-owned terminal HF selected-file removal with shared/cache preservation, protocol 2.1 gating and confirmed cancellation; fixed module-launched API/worker state separation and propagated graceful shutdown to active children.

- Added bounded parallel download workers controlled by `AIMODEL_DOWNLOAD_MAX_WORKERS` (default `2`).


### Changed

- **Renamed the distribution to `llm-model-explorer`** (import package `llm_model_explorer`; console scripts `llm-model-explorer`, `llm-model-explorer-cli`, `llm-model-explorer-api`). The previous name `ai-model-explorer` collides on PyPI with an unrelated project that also installs the `ai_model_explorer` import package and the `ai-model-explorer` script, so a stranger's `pip install ai-model-explorer` installed the wrong tool. The new name is unique and coexists cleanly. The product display name stays "AI Model Explorer"; the `AIMODEL_` environment-variable prefix (and `HF_TOKEN` alias) and the CLI command surface are unchanged. Install with `pip install llm-model-explorer`.

- CPU-mode speed estimates now use a measured system memory-bandwidth probe (pure-stdlib `ctypes.memmove`, cached per hardware monitor) instead of GPU bandwidth, with a documented CPU efficiency and a conservative fallback default. CPU inference is bound by DDR bandwidth, not GPU bandwidth; this corrects the previously wrong basis. GPU/GPU+CPU modes are unchanged; provenance adds `memory_probe`/`memory_default` bandwidth sources. The estimate remains a heuristic (`measured: false`).

- MoE decode speed estimates now use an active-weight size (active experts plus an assumed always-read shared fraction) instead of the total model size, so Mixture-of-Experts throughput is no longer underestimated relative to dense models of the same active size. Fit/VRAM scoring still uses total size; dense models are unchanged. The estimate remains a heuristic (`measured: false`); provenance adds `moe_active_weighting`, `active_weight_size_gb`, and `moe_shared_weight_fraction`.

- Show fully scored Ollama rows while remaining metadata is still loading; preserve selected model identity and suppress obsolete previews. Limit the optional installed-model lookup to one attempt while retaining remote retry defaults.

- Overlapped Ollama catalog metadata requests with at most four search-owned HTTP clients; preserved catalog ordering, retry/timeouts, cached facts, estimated-size fallback and scoring while reducing sequential detail-request latency.

- Separated bounded Ollama calibration model preload from generation, recorded preload timing separately, and identified safe failure stages for request and whole-worker timeouts without increasing budgets or changing scoring.

- Avoided unchanged download-cell writes; measured 100/1000-row headless table refresh costs and verified selection/scroll preservation in narrow and wide layouts.

- Deferred TUI CPU/GPU discovery to a shared worker initialization, kept cached/cold headers responsive, and handled expected hardware failures without terminating searches or model-detail interactions.

- Moved runtime TUI optional-provider discovery off the UI thread and preserved active selection without triggering searches when selector options refresh.

- Replaced the TUI viewer's seven mixins and two override subclasses (`app/viewer.py`, `app/startup_viewer.py`) with controllers sharing one `SearchResultsState` (status, layout, results table, search, downloads, details); `tui_app.py` is a thin Textual shell and `app/download_manager.py` became `app/download_tracker.DownloadTracker` (#180).

- Moved provider fan-out/fan-in into a Textual-independent `SearchOrchestrator` with focused cancellation and error-path tests.

- Switched requests-based provider traffic to a shared pooled session with retryable GET handling.

- Switched metadata cache access to a shared SQLite connection guarded by locks, with reopen/retry behavior after connection errors.

- Consolidated model-size estimation on the MoE-aware implementation and replaced repeated GPU-bandwidth linear scans with pre-built lookup maps.

- Replaced the out-of-process localhost download service, its HTTP client, auth/version handshake and parent watchdog with an application-owned `downloads.manager.DownloadManager` (bounded thread pool, per-job cancellation). HF transfers stream directly with etag-scoped resumable partials; Ollama uses the `/api/pull` stream. Downloads stop on app exit and are recorded as interrupted, then resume when submitted again (#179). The entries below describe the retired service.

- Computed HF local-download lock/metadata/partial paths in `downloads/hf_paths.py` instead of importing the private `huggingface_hub._local_folder`; a parity test guards resume compatibility with earlier SDK-written partials (#181).

- Refactored download service responsibilities across API, store, runner, service client, and lifecycle/state helpers.

- Moved runtime databases/model output toward OS-specific per-user application-data locations with configuration overrides.

- Expanded cancellation, process, persistence, debug, service-version, and compatibility coverage.

- Added default-off pinned public HF recovery acceptance on Linux/Windows CI and archived real partial cancellation/retry/digest reports; rehearsed isolated terminal-job and selected-file restoration with two qualified installed candidate workers.

- Built each CI package candidate once, recorded source/metadata/SHA-256 identity and verified the same wheel/sdist inputs across all 18 installation lanes; preserved the candidate for later authorized release qualification.

- Strengthened Package CI with fresh wheel/sdist installations outside the checkout, installed-distribution origin checks, both console entry points, REST/download-service/client subprocess smoke and dependency-resolution evidence across the supported OS/Python matrix.

- Standardized development workflow around `scripts/dev.py bootstrap`, `verify`, and `smoke` with committed platform-specific dependency locks.

- Expanded supported runtime metadata to Python 3.10-3.14 and CI verification to Ubuntu/Windows on Python 3.12 and 3.14.

- Added/expanded separate CI verify, smoke, and Package gates used as exact-head merge evidence.

- Expanded the deterministic verify suite to more than 600 tests (603 observed on the 2026-09-07 PR #63 Ubuntu/Python 3.12 verify job).

- Replaced the stale 2026-06-09 planning/codebase mapper baseline with a current post-hardening architecture, structure, stack, testing, integrations, concerns, and active roadmap baseline.

- Added a documentation-maintenance policy requiring relevant README/CHANGELOG/roadmap/codebase docs to be reviewed after each successful merge.


### Fixed

- Windows AMD/Intel GPU detection: `rocm-smi`/`lspci` are Linux-only, so Windows AMD Radeon and Intel Arc adapters (and NVIDIA without pynvml) were missed and fell back to CPU. A pure-stdlib fallback now reads the display-class registry (`DriverDesc` + `HardwareInformation.qwMemorySize`) to detect the adapter, classify the vendor, and populate total VRAM (free approximated as total — the registry has no free counter). Runs only when no tool-based path detected a GPU; existing NVIDIA/Linux/Apple paths unchanged.

- Leave download jobs queued until a worker slot is available, so saturated-queue cancellation completes immediately; reuse completed slots and preserve unclaimed jobs during shutdown.

- Normalize legacy download IDs atomically by removing duplicate loser records before updating the retained ID; preserve the existing newest-record selection and roll back all changes if normalization fails.

- Measured calibration HTTP elapsed time with a high-resolution counter so fast local responses do not fail on coarse Windows monotonic clock ticks; retained independent deadlines and token/identity validation.

- Bound service-owned HF children to the parent pipe lifetime, tested normal interpreter shutdown and forced parent death, and verified a Windows partial-download crash/restart/retry with exact byte/digest completion.

- Drained HF child stderr concurrently with a bounded tail to prevent pipe-buffer stalls; added an opt-in pinned-file recovery acceptance tool and Windows evidence for early/partial cancellation, reopen, retry and digest verification.

- Pinned Hugging Face single-file jobs to resolved commit metadata when available, preserved identity through cache/queue restart, and exposed explicit unknown revisions for legacy requests.

- Hardened Hugging Face and Ollama transient failures with retry/backoff and retry-after handling.

- Added LM Studio and Docker HTTP/transport/parse containment with stable structured error codes.

- Hardened Docker installed-model response parsing by reusing the validated search response parser.

- Hardened MLX cache scanning against filesystem I/O failures and enforced a true global search result limit across cache roots.

- Preserved orchestrator-generated provider failures as machine-readable diagnostics instead of dropping them to strings only.

- Fixed provider pagination authority so non-paginated/multi-provider searches cannot synthesize false continuation from result counts.

- Fixed NVIDIA hardware detection so partially successful NVML probes cannot leave a false-positive CUDA/NVIDIA state or suppress fallback vendor detection.

- Fixed Ollama registry pull-count parsing so nested HTML text boundaries cannot merge model-name digits into pull counts.

- Fixed Ollama registry search classification so unsupported HTTP-200 page shapes emit legacy and structured parse diagnostics instead of masquerading as genuine zero-result success.

- REST model/provider/limit/context/sort validation now returns bounded 400 responses for invalid inputs rather than relying on generic 500 handling.

- CLI `search`, `fit`, and `recommend` now surface provider failures on stderr instead of presenting them as ordinary zero-result success.

- Preserved `recommend --json` stdout as the existing JSON array contract while diagnostics are emitted separately on stderr.

- Propagated configured Hugging Face authentication consistently through CLI and REST search paths.

- Serialized queued cancellation against worker claim and kept claimed jobs active until worker acknowledgement, preventing cancellation/deletion from orphaning an unregistered download; both worker types check cancellation before launch.

- Periodic TUI download polling now preserves last-known state while surfacing deduplicated service-failure/recovery status; unexpected programming failures are no longer swallowed by that polling boundary.


### Security

- Raised PyYAML to 6.0.5 in the Linux runtime and dev locks (CVE-2026-142207, denial of service in SafeConstructor, "through 6.0.4"), regenerated natively with pip-compile on Linux/Python 3.12; the Windows locks were raised to 6.0.5 in the preceding Windows security refresh.

- Regenerated the Windows runtime and dev locks natively (pip-compile on Windows/Python 3.12) to remediate all 38 open Dependabot alerts: certifi 2026.11.20, fsspec 2026.9.0, httpx2/httpcore2 2.18.1, idna 3.22, pydantic-settings 2.16.4, soupsieve 4.1.5, urllib3 2.8.0 — aligned with the patched versions already carried by the Linux locks — and raised PyYAML to 6.0.5 (CVE-2026-142207, "through 6.0.4").

- Acquire exclusive download-database ownership and bind the HTTP socket before recovery or worker startup; preserve live jobs when a second normal/smoke process starts and retain ownership through worker cleanup.

- Bound HF detail requests to the selected commit and a 10-second request timeout, used configured credentials, rejected mismatched metadata and reported cached/unavailable detail state without exposing exception text.

- Rejected unsafe Hugging Face filenames before queue writes and checked the resolved selected-file destination before spawning a download, including existing symlink/junction escapes and legacy commands.

- Hardened the download-service trust boundary: loopback-only bind/client hosts, optional bearer-token protection for non-health endpoints, and explicit rejection of non-loopback transport until TLS exists.

## [1.0.1] - 2026-03-26

### Release Notes

- This release focuses on **stability + responsiveness + compact UI** for `AI Model Explorer`.
- Core performance work moved heavy polling and service requests off the UI thread, reducing freezes during resize, filter changes, and modal interactions.
- Modal safety was hardened (`NoMatches`/transition races), and background UI updates are now guarded while modal screens are active.
- The app now ships a keyboard-first **compact mode** (`AIMODEL_UI_MODE=compact`, toggle with `v`) with top-row controls, chip status bar, and compact filter/sort/fit cycles (`u`, `s`, `f`, `p`, `[`, `]`).
- Results-table layout logic was rebalanced across breakpoints to reduce dead space and improve column readability (`Model`, `Fit`, and compact width distribution).
- Refactor work extracted major logic from `app.py` into focused modules (`search_cache`, `search_orchestration`, `download_history`, `download_lifecycle`, `results_layout`, `results_view`, `results_presenter`, `results_text`) with expanded test coverage.

- Fixed package entry-point mismatch by adding `main()` in `main.py` for `ai-model-explorer` script execution.
- Fixed cache cleanup query in `cache_db.py` by using `rowid` ranking (the table has no `id` column).
- Switched new Hugging Face jobs to internal `hf_api_download` command payloads and kept worker-side API download path.
- Simplified `hf_downloader.py` into a single deterministic flow (removed duplicated legacy blocks).
- Centralized download-state mapping/markup logic in `download_status.py` and wired `app.py` to use it.
- Added Hugging Face page-limit guard in `_go_to_page()` to enforce configured `hf_search_max_pages`.
- Refreshed README to align product naming around **AI Model Explorer** and documented `terminal_ui/` as legacy.
- Refactored `download_service.worker_loop` into focused helper functions for HF API jobs and stream-based jobs.
- Added helper-level tests for internal HF command detection and parsing in download service debug tests.
- Extracted search/pagination orchestration rules into `search_orchestration.py` and reused them from `app.py`.
- Added dedicated unit tests for provider selection, query-key generation, page validation, and status message helpers.
- Extracted download history row-action decisions into `download_history.py` to remove duplicate logic in `app.py`.
- Added unit tests for fallback history entries, external-entry detection, action labels, and cancel payload shaping.
- Extracted results-table filtering and hidden-gem ordering into `results_view.py` and reused it in `app.py`.
- Added tests for result row key generation and result filtering/sorting behavior.
- Extracted responsive result-column layout rules into `results_layout.py` and reused it in `app.py`.
- Added unit tests for layout breakpoint key selection and width distribution.
- Extracted results-cell markup formatting into `results_presenter.py` and delegated `app.py` cell helpers to it.
- Added unit tests for fit/mode/source/score/use-case/download cell formatting behaviors.
- Extracted download lifecycle helpers into `download_lifecycle.py` (error mapping, delete/cancel guards, registry upsert/trim, idle reset).
- Updated `app.py` download cancel/delete and registry-write paths to reuse the new lifecycle helpers.
- Polished status-bar messaging for provider switches, hidden-gem toggles, external-download actions, and no-results guidance.
- Standardized model-data delete status text (removed icon-based phrasing and aligned wording).
- Fixed `scripts/release_check.py` Ollama check to support current `search_ollama_models` return shape.
- Added `release_check_helpers.unpack_search_output` to normalize provider search outputs in release preflight.
- Added unit tests for release-check search output normalization.
- Extracted common results-table text helpers into `results_text.py` and delegated `app.py` wrappers to it.
- Added unit tests for truncation, alignment, header formatting, and blank-row payload helpers.
- Marked `terminal_ui` runtime title and startup banner as legacy to reduce product identity confusion.
- Debounced resize reflow handling in `app.py` to avoid repeated table rebuilds while dragging window size.
- Updated column reflow logic to also react when width changes inside the same breakpoint (not only key set changes).
- Removed heavy side-effects from `update_status()` (hardware polling and snapshot writes), reducing UI stalls.
- Added generation-guarded resize debounce and reduced unconditional download-history redraws in poll loop.
- Debounced search dispatch on rapid filter/query changes to prevent stacked worker threads and delayed UI response.
- Reduced `on_search_progress()` UI churn by throttling duplicate progress updates and skipping expensive table redraws.
- Added fast-timeout polling settings for download service UI refresh (`download_poll_request_timeout`) and applied them in app polling paths.
- Relaxed default UI polling intervals (`ollama_status_poll_interval`, `ui_download_poll_interval`, `download_history_refresh_interval`) to reduce main-thread pressure.
- Moved system hardware/ollama polling to an async worker path to avoid blocking the main UI event loop.
- Replaced synchronous `monitor.get_specs()` usage in search dispatch with cached/fallback specs on the UI thread.
- Moved periodic download polling (`/jobs`, `/debug/active`, `/health`) to an async worker path to avoid UI-thread network stalls.
- Updated timer-driven download refresh to apply fetched snapshots on the main thread only after background polling completes.
- Restored a lightweight single-row "search in progress" placeholder in the results table without per-progress redraw churn.
- Hardened modal rendering for transient/unknown states (e.g., `canceling`) and missing fields to prevent popup crashes.
- Added safe-guarded table/debug widget updates so background polling does not crash when modal screens are active.
- Guarded `update_status()` when `#status-bar` is not available and reordered HF detail status update before opening modal.
- Added modal-aware UI polling pause/resume so timer-driven widget refreshes do not race modal transitions.
- Resuming from modals now triggers a forced one-shot system/download snapshot refresh without affecting background download service work.
- Added a new compact UI mode (`AIMODEL_UI_MODE=compact`) with denser table columns and hidden downloads pane for focus.
- Added runtime `v` key toggle between compact and comfortable views without restarting the app.
- Added compact filter chip bar (`Provider/Use/Gems/Page/View`) and hid dense filter controls in compact mode.
- Added `u` keyboard cycle for use-case filter so compact mode keeps full filter control without extra rows.
- Added compact keyboard controls for `Sort` (`s`) and `Fit` (`f`) with live chip-bar status updates.
- Extended result filtering/sorting pipeline with explicit sort mode and fit filter handling.
- Refined compact layout into a tighter toolbar flow by hiding provider panel, pagination row, and secondary filters while preserving keyboard access.
- Added compact pagination keybinds (`[` and `]`) and model count display in compact chip bar.
- Restored always-visible search/provider row sizing in compact mode to prevent hidden input and ensure search remains accessible.
- Merged provider and use-case controls into the same top row as search, with a narrower search panel for denser compact workflows.
- Shortened compact chip labels (OL/HF, CODE, DL, PART) and added inline key hints for faster keyboard-first operation.
- Added color-segmented compact chip rendering for faster glanceability and extracted it into a dedicated helper method.
- Synced provider cycle action with radio-button selection state to keep top-row controls visually consistent.
- Simplified compact chip text to pure status metrics and hid Footer in compact mode to reclaim one extra content row.
- Added compact-mode status hint text on view toggle to preserve discoverability of keyboard controls.
- Tuned compact column width distribution to cap oversized `Model` growth and prevent large empty middle gaps.
- Increased fit-column effective width in row rendering to avoid `Partial` values truncating to `Per...`.
- Added a wider compact breakpoint that includes `Source/Mode/Download` columns to better use horizontal space on large terminals.
- Expanded compact width-growth order to spread extra width across more columns instead of leaving right-side dead area.
- Rebalanced compact breakpoints and minimum widths so medium screens include more useful columns without over-expanding `Model`.
- Added compact fallback width distribution to consume remaining horizontal space and reduce left-heavy table appearance.
- Updated README with compact-mode configuration and expanded keyboard shortcut documentation.

## [1.0.0] - 2026-03-04

- Updated Hugging Face model search to use `list_models(..., expand=["likes", "siblings"])`.
- Removed per-model repository file listing and now select GGUF candidates from expanded sibling metadata.
- Deferred exact Hugging Face file-size lookup to model-detail open for faster search listing.
- Added short-TTL query-result cache in the app to speed repeated searches.
- Added hardware-aware cache invalidation when free RAM/VRAM changes beyond threshold.
- Added size-confidence indicator (estimated vs exact) in model details.
- Color-coded size-confidence indicator for quicker visual scanning.
- Added use-case filter controls (chat, coding, vision, reasoning, math, embedding, general).
- Added Hidden Gems filter for Hugging Face models with high downloads and relatively low likes.
- Added publisher column and source metadata to show sub-publishers such as `unsloth`.
- Added provider-specific rate-limit and HTTP error messaging for Hugging Face and Ollama registry.
- Surfaced startup hint when Ollama is not running and local runtime features are unavailable.
- Clarified Ollama requirement in project documentation.
- Added fast Ollama status polling so header state updates nearly instantly on start/stop.
- Added direct model download action in detail modal for both Ollama and Hugging Face.
- Added per-row download tracking column with live state updates during downloads.
- Added cancel-download action and `Canceled` state handling for active downloads.
- Fixed modal download actions and added timer-based fallback progress updates in the download column.
- Added animated spinner indicator in the download column during active downloads.
- Made modal action buttons state-aware so `Cancel Download` only appears for active downloads.
- Fixed Windows Unicode decode crash in download streaming by forcing UTF-8 with replacement fallback.
- Added persistent recent-downloads panel so previous download states remain visible across new searches.
- Reduced live download UI refresh pressure on the main results table to preserve smooth scrolling.
- Throttled recent-downloads panel refresh frequency to keep scrolling responsive during active downloads.
- Added an auto-started local download service with persistent job storage so downloads survive TUI restarts.
- Enabled cancel actions for active jobs directly from the recent-downloads panel.
- Stabilized recent-download row ordering during concurrent downloads to prevent visual row swapping.
- Prevented Windows console pop-up for background download worker processes.
- Improved duplicate-download feedback and normalized target IDs to enforce single active job per model.
- Added a service debug endpoint for active background targets and duplicate-detection visibility.
- Surfaced active-worker and duplicate-debug status directly in the downloads section of the TUI.
- Added download service version reporting and compatibility checks.
- Added legacy target-id normalization migration and fallback row matching for pre-normalized jobs.
- Fixed recent-download modal cancel visibility by aligning modal state fields with registry data.
- Kept search results stable during active downloads by showing state-only labels and avoiding per-tick table refresh.
- Added orphaned-running job recovery after service restarts to prevent stuck non-cancelable states.
- Improved cancel handling with terminate+kill fallback and explicit cancel-requested status updates.
- Added automatic legacy-service shutdown/restart path when incompatible downloader service is detected.
- Added service `/shutdown` endpoint for controlled app-driven restarts.
- Improved quantization inference from model names and removed Ollama hardcoded `Q4_0` display.
- Marked estimated Hugging Face sizes with `~` and clarified results table columns as estimated runtime/fit.
- Added a dedicated size-confidence column (`Exact` vs `Estimated`) in the main results table.
- Added delete-entry action for non-active download records in Recent Downloads.
- Added service `/jobs/delete` endpoint with active-job protection.
- Fixed recent-download modal actions to call app handlers directly for reliable cancel/delete behavior.
- Added detailed user-visible delete/cancel error messages from service responses.
- Bumped service compatibility baseline to `1.2` so legacy instances are auto-restarted.
- Added delete retry logic that restarts incompatible services when `/jobs/delete` is missing.
- Switched the main results table from `Size` display to `Scale` (parameter class) for clearer model comparison.
- Aligned modal terminology with table naming (`Scale`, `Disk Size`).
- Added Ollama model-page parsing for exact variant size lookup (prefers `:latest`) before fit/runtime estimation.
- Added fallback parsing for Ollama card-style model listings when no HTML table is present.
- Switched Hugging Face downloads from brittle CLI module invocation to `huggingface_hub.snapshot_download` in the background service.
- Improved failed-download detail messages and reduced forced table refreshes on queue/cancel actions.
- Bumped downloader service compatibility to `1.3` and auto-migrated legacy Hugging Face command payloads in existing jobs.
- Preserved results-table cursor and scroll position across refreshes to prevent jump-to-top after download actions.
- Hardened worker loop against transient queue polling exceptions and exposed worker liveness in debug status.
- Bumped downloader service compatibility baseline to `1.4`.
- Made Hugging Face downloads cancellable by running API downloads in a subprocess and tracking a real process handle.
- Fixed cancel endpoint resilience when an active target had a non-terminable placeholder object.
- Bumped downloader service compatibility baseline to `1.5` to enforce rollout of cancelability fixes.
- Bumped downloader service compatibility baseline to `1.6` and improved HF cancel flow with poll-based process termination.
- Restored Ollama retry-after parsing reliability after helper regression.

## [0.1.0] - 2026-02-26

- Added baseline tests and project documentation.
- Replaced broad exception handling with explicit error paths and user-facing search error state.
- Fixed stale threaded search updates and Hugging Face deduplication by full model ID.
- Improved Hugging Face search performance with caching and capped detailed metadata lookups.
- Refactored the application into modules: `app`, `hardware`, `providers`, and `utils`.
- Added explicit loading, empty-result, and error status messaging in the UI.
- Pinned dependency ranges and split runtime/dev requirements.
- Added live platform integration tests and a release preflight script.

[Unreleased]: https://github.com/kefyusuf/llm-terminal/compare/v2.0.0...HEAD
[2.0.0]: https://github.com/kefyusuf/llm-terminal/compare/v1.0.1...v2.0.0
