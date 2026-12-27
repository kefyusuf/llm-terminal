# AI Model Explorer — Active Roadmap

**Baseline revision:** `4a1e116` (#290)
**Status:** personal tool; direction = personal excellence (decided 2026-12-27); basic PyPI distribution added 2026-12-27 so others can install it easily

This file is the human-owned roadmap. Active work is the open-issue list
below; everything else is completed baseline. Update it when roadmap work
merges so completed work never reads as an active TODO
(`docs/maintenance.md`). Current state for the next agent lives in
`.planning/continuation.md`.

## Active work

**Strategic direction (decided 2026-12-27): personal excellence.** The
2026-12-27 competitive analysis (local research artifact, kept untracked)
found the speed formula is already on par with the traction leader
(AlexsJones/llmfit, ~42k stars); the gap is distribution + benchmark corpus +
community, not math or engineering quality. For a solo maintainer the chosen
path is best-in-class *accuracy* in the regimes the leader gets wrong, plus a
measurement-first personal loop — deliberately **not** a distribution / web /
corpus-flywheel operation (consciously out of scope).

Prioritized accuracy backlog (each lands as its own issue + PR with
exact-head CI evidence):

The accuracy backlog is **complete** — all six core items plus the 3b
follow-up landed (see Completed baseline): 1 MoE-aware speed (#269),
2 CPU bandwidth roofline (#272), 3 context-aware fit verdict facts path
(#275), 4 measurement-first calibration loop (#278), 5 Windows AMD/Intel
GPU detection (#281), 6 speed-aware quantization selection (#284), and
3b KV/context-aware search-result fit/context scores (#287). No accuracy
backlog items remain; new work starts as a fresh issue.

New work starts as a GitHub issue with acceptance criteria, then lands as
small PRs. Stay personal: no web/corpus-flywheel ops are planned. Basic PyPI
distribution was added 2026-12-27 (#290) so others can install the tool
easily — see the distribution milestone below; publication is gated on the
maintainer's one-time PyPI trusted-publisher setup.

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
- Shared search service (`src/llm_model_explorer/search/search_service.py`) for CLI and REST: provider dispatch, use-case/min-fit filters, score sorting, structured-error forwarding (#247). Decomposition of orchestrator/provider search functions (#252).
- Shared pooled `requests.Session` per thread (`src/llm_model_explorer/core/http_client.py`) with retry/backoff; metadata cache on lock-guarded shared SQLite connection with WAL + busy timeout and fetch-under-lock reads (#231, #232).
- In-process download manager: bounded thread pool, per-job cancellation, exclusive DB ownership for recovery, lock-free I/O paths, abortable Ollama streams, etag-scoped resumable HF partials with SHA-256 verification (#231–#233, #250).
- Endpoint URL validation, Ollama command quoting/name validation, localhost API host checking, credential-free diagnostics probes, SecretStr HF token storage, and secret redaction in logs/failure details (#201–#209, #228, #240).
- TUI hardening (#234–#237): worker-flag guards and registry locking, captured search page, startup Ollama race fix, CSS-variable theming applied at startup with clean cycling, modal Escape/80x24/WCAG-AA fixes, idle poll gate, off-UI-thread download actions and clipboard copy.
- CI hardening: SHA-pinned actions, `pip-audit --require-hashes`, bandit via ruff, full-module mypy gate, branch coverage at 80, verify matrix 3.11–3.14 (#192, #207, #224).
- Keep a Changelog format, documented release process, and `v1.0.1` tag (#198, #225).
- Plan Mode parameter-count estimates (#195) and bounded HF listing timeout (#189, closed).
- Agent context: `AGENTS.md` entry point (#217), continuation split (#220), generated codebase context with meta-prompt (#219), `context-check` CI gate (#218).
- Single-namespace src layout `src/llm_model_explorer` with `llm-model-explorer-api` script (#248); pyproject-sourced dependency locks with drift gate (#249).
- Dependency majors: rich 15 (#215), psutil 7 (#241), nvidia-ml-py 13 (#242), huggingface_hub 2.x (#243, #244), textual 8.2.8 (#246).
- Personal-excellence accuracy item 1 (#269): MoE-aware decode speed — active-expert + shared-weight active size for the bandwidth roofline (fit still on total size; dense unchanged; heuristic provenance with `moe_active_weighting`).
- Personal-excellence accuracy item 2 (#272): CPU-mode speed uses a measured memory-bandwidth probe (`ctypes.memmove`, cached) instead of GPU bandwidth, with a documented CPU efficiency and fallback default; GPU/GPU+CPU unchanged; provenance `memory_probe`/`memory_default`.
- Personal-excellence accuracy item 3 (#275): context-aware fit verdict on the facts path — KV-inclusive required memory classified against detected capacity (GPU/GPU+CPU/CPU/No Fit), gated to supported llama architecture, `unknown` for unsupported scenarios; search-result scoring wiring landed as follow-up 3b (#287).
- Personal-excellence accuracy item 4 (#278): measurement-first personal calibration loop — `calibration add --report` persists a per-machine measured speed; the estimate uses it only for the exact model/backend/mode (speed provenance `measured`), composite stays heuristic; no extrapolation.
- Personal-excellence accuracy item 5 (#281): Windows AMD/Intel GPU detection via the display-class registry (pure-stdlib `winreg`), with total VRAM; runs only when no tool-based path detected a GPU; existing NVIDIA/Linux/Apple paths unchanged.
- Personal-excellence accuracy item 6 (#284): speed-aware quantization selection (`select_speed_aware_quant`) picks the fastest acceptable-quality quant that fits, avoiding a slower "optimal" high quant; `select_best_quant` quality-max contract unchanged; CLI plan shows both picks additively.
- Personal-excellence accuracy follow-up 3b (#287): KV/context-aware search-result fit and context scores — `target_context` config (default 4096, bounded) drives `kv_aware_fit_score` (KV-inclusive required memory via the gated KV formula) and `context_capacity_score` (declared context vs target) for facts-bearing results only (provenance `kv_inclusive_memory`/`declared_context_capacity`); without facts the legacy size proxies stand. `fetch_ollama_model_facts` (bounded /api/version + /api/tags + /api/show, graceful None) feeds CLI `scores` for installed Ollama models, heuristic otherwise.
- Distribution milestone (#290, 2026-12-27): renamed to the unique PyPI distribution `llm-model-explorer` (import `llm_model_explorer`; scripts `llm-model-explorer`/`-cli`/`-api`) to resolve a three-layer collision with an unrelated `ai-model-explorer` PyPI project (distribution + import package + script). Display name "AI Model Explorer", `AIMODEL_` env prefix, and CLI surface preserved. Removed accidentally-tracked build artifacts and gitignored the build and dist directories. Added an end-user README quickstart and `.github/workflows/release.yml` (trusted publishing via SHA-pinned `pypa/gh-action-pypi-publish`, `id-token: write`, publication only on a published GitHub Release). Version bumped to `2.0.0`; CHANGELOG finalized to `[2.0.0]`. **Publication pending:** maintainer must register the repo as a PyPI trusted publisher for `llm-model-explorer` (workflow `release.yml`), then tag `v2.0.0` and publish a GitHub Release.
- Architecture (#194): shared search service for CLI/REST with logging wired and redacted; all providers on BaseProvider; plain fit fields with markup confined to the app layer; orchestrator/provider search functions decomposed. The TUI keeps its streaming orchestrator by design (progress callbacks + mid-flight cancellation differ from the sequential service).
- Security/dependency round (#256–#261, 2026-12-26): Windows locks regenerated natively to the Linux-proven patched versions (all 38 Dependabot alerts closed), PyYAML 6.0.5 on both platforms (CVE-2026-142207), mypy 2.5.0, ruff 0.17.8, urllib3 2.8.1, huggingface_hub 2.8.0 — every lock change generated per-OS, never hand-edited.
