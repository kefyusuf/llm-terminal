# AI Model Explorer — agent entry point

AI Model Explorer is a personal Python tool for discovering, comparing, and
downloading AI models from Hugging Face, Ollama, LM Studio, Docker Model
Runner, and MLX. It scores each model against the local machine's hardware
(CPU/GPU/RAM) to estimate fit and download plans, and exposes the same
capabilities through a Textual TUI, a CLI, and a localhost REST API.

## Entry points

- `main.py` — TUI launch; runs `tui_app.AIModelViewer` (console script `ai-model-explorer`).
- `cli.py` — Click CLI group `cli` (console script `ai-model-explorer-cli`).
- `api_server.py` — localhost REST API; `run_server()` starts the server.

## Verify commands

Run through the project virtualenv (create it with `bootstrap` first):

```
python scripts/dev.py bootstrap   # create .venv from the platform dev lock
python scripts/dev.py verify      # pytest + import smoke + ruff
python scripts/dev.py coverage    # pytest with branch coverage gate
python scripts/dev.py smoke       # cli/api/tui/download-manager smoke checks
python scripts/dev.py lock        # regenerate locks (Python 3.12, per-OS)
python scripts/dev.py live        # opt-in live integration lane
```

Unset `FORCE_COLOR` (and similar color env vars) when running tests locally;
otherwise CLI output tests see ANSI escape codes that CI does not produce.

## Agent context files

| Path | Purpose | Owner | Refresh |
|---|---|---|---|
| `.planning/codebase/ARCHITECTURE.md` | Architecture, entry points, data flow | generated (#219) | Regenerate via the #219 meta-prompt; do not hand-edit output |
| `.planning/codebase/STRUCTURE.md` | Package/module map | generated (#219) | Regenerate via the #219 meta-prompt; do not hand-edit output |
| `.planning/codebase/STACK.md` | Stack, dependencies, tooling | generated (#219) | Regenerate via the #219 meta-prompt; do not hand-edit output |
| `.planning/codebase/TESTING.md` | Test lanes and conventions | generated (#219) | Regenerate via the #219 meta-prompt; do not hand-edit output |
| `.planning/codebase/INTEGRATIONS.md` | Providers and external services | generated (#219) | Regenerate via the #219 meta-prompt; do not hand-edit output |
| `.planning/codebase/CONCERNS.md` | Known issues and risks | generated (#219) | Regenerate via the #219 meta-prompt; do not hand-edit output |
| `.planning/codebase/CONVENTIONS.md` | Coding and review conventions | generated (#219) | Regenerate via the #219 meta-prompt; do not hand-edit output |
| `.planning/roadmap.md` | Active work and completed baseline | human | Update when roadmap work merges (see `docs/maintenance.md`) |
| `.planning/continuation.md` | Short current state (<80 lines) | agent-updated | Update at the end of a task; keep under 80 lines |
| `.planning/archive/continuation-2026-10.md` | Append-only narrative history | append-only | Append history here; never load by default |
| `docs/superpowers/plans/` | Dated historical implementation plans | human (historical) | Reference only; do not edit |

Until #219 lands, the `.planning/codebase/` files are hand-maintained
snapshots with stale baselines: verify any path they name against the tree
before relying on it. After #219 they are generated output — the generator
prompt is the editable source, not the output files.

## Rules

- Agents update `.planning/continuation.md` at the end of a task and append
  narrative history only to the current month's file under
  `.planning/archive/`.
- After a successful merge, review the docs that the change makes stale
  (README, CHANGELOG, roadmap, context files) per `docs/maintenance.md`.
- Dependency locks are generated per-OS with `scripts/dev.py lock` on
  Python 3.12 (Linux locks hash-pinned; Windows locks plain). Never
  hand-edit lock files or merge Dependabot-generated locks without
  regenerating them natively.
