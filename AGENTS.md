# AI Model Explorer — agent entry point

AI Model Explorer is a personal Python tool for discovering, comparing, and
downloading AI models from Hugging Face, Ollama, LM Studio, Docker Model
Runner, and MLX. It scores each model against the local machine's hardware
(CPU/GPU/RAM) to estimate fit and download plans, and exposes the same
capabilities through a Textual TUI, a CLI, and a localhost REST API.

## Entry points

- `src/llm_model_explorer/main.py` — TUI launch; runs `tui_app.AIModelViewer` (console script `llm-model-explorer`).
- `src/llm_model_explorer/cli.py` — Click CLI group `cli` (console script `llm-model-explorer-cli`).
- `src/llm_model_explorer/api_server.py` — localhost REST API; `run_server()` starts the server.

## Verify commands

Run through the project virtualenv (create it with `bootstrap` first):

```
python scripts/dev.py bootstrap   # create .venv from the platform dev lock
python scripts/dev.py verify      # pytest + import smoke + ruff
python scripts/dev.py coverage    # pytest with branch coverage gate
python scripts/dev.py smoke       # cli/api/tui/download-manager smoke checks
python scripts/dev.py lock        # regenerate locks (Python 3.12, per-OS)
python scripts/dev.py context-check  # dead-path + staleness check for context files
python scripts/dev.py live        # opt-in live integration lane
```

Unset `FORCE_COLOR` (and similar color env vars) when running tests locally;
otherwise CLI output tests see ANSI escape codes that CI does not produce.

## Agent context files

| Path | Purpose | Owner | Refresh |
|---|---|---|---|
| `.planning/codebase/architecture.md` | Architecture, entry points, data flow | generated | Regenerate via `.agents/prompts/refresh-context.md`; do not hand-edit output |
| `.planning/codebase/structure.md` | Package/module map | generated | Regenerate via `.agents/prompts/refresh-context.md`; do not hand-edit output |
| `.planning/codebase/stack.md` | Stack, dependencies, tooling | generated | Regenerate via `.agents/prompts/refresh-context.md`; do not hand-edit output |
| `.planning/codebase/testing.md` | Test lanes and conventions | generated | Regenerate via `.agents/prompts/refresh-context.md`; do not hand-edit output |
| `.planning/codebase/integrations.md` | Providers and external services | generated | Regenerate via `.agents/prompts/refresh-context.md`; do not hand-edit output |
| `.planning/codebase/concerns.md` | Known issues and risks | generated | Regenerate via `.agents/prompts/refresh-context.md`; do not hand-edit output |
| `.planning/codebase/conventions.md` | Coding and review conventions | generated | Regenerate via `.agents/prompts/refresh-context.md`; do not hand-edit output |
| `.planning/roadmap.md` | Active work and completed baseline | human | Update when roadmap work merges (see `docs/maintenance.md`) |
| `.planning/continuation.md` | Short current state (<80 lines) | agent-updated | Update at the end of a task; keep under 80 lines |
| `.planning/archive/continuation-2026-10.md` | Append-only narrative history | append-only | Append history here; never load by default |
| `docs/superpowers/plans/` | Dated historical implementation plans | human (historical) | Reference only; do not edit |

The `.planning/codebase/` files are generated output: humans edit the
generator prompt in `.agents/prompts/refresh-context.md`, not the output.
Run `python scripts/dev.py context-refresh` to print the prompt plus drift
since each file's `generated_from` revision.

## Rules

- Project artifacts are English for an international audience: code, comments,
  UI/CLI strings, error messages, docs, file names, and commit messages. Only
  direct chat with the maintainer may be Turkish; nothing shipped or published
  in the repository should require Turkish to read.
- Agents update `.planning/continuation.md` at the end of a task and append
  narrative history only to the current month's file under
  `.planning/archive/`.
- After a successful merge, review the docs that the change makes stale
  (README, CHANGELOG, roadmap, context files) per `docs/maintenance.md`.
- Dependency locks are generated per-OS with `scripts/dev.py lock` on
  Python 3.12 (Linux locks hash-pinned; Windows locks plain). Never
  hand-edit lock files or merge Dependabot-generated locks without
  regenerating them natively.
