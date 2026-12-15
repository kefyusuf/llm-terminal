# Continuation — current state

Short state file for the next agent/engineer. History lives in
`.planning/archive/` (one append-only file per month, never loaded by
default); do not reconstruct it here.

## Baseline

- Main revision: `1c45b95` (#253)
- Date: 2026-12-15

## House rules

- Update this file at the end of a task: baseline revision, open work,
  next step, known gates. Keep it under 80 lines.
- Append narrative history only to the current month's archive file
  (monthly files under `.planning/archive/`).
- Agent context entry point and file ownership: `AGENTS.md`.
  Generated context schema: `.agents/prompts/refresh-context.md`;
  drift report: `python scripts/dev.py context-refresh`; gate: `python scripts/dev.py context-check`.

## Open work

None. All December-audit issues (#187–#200, #217–#220) are closed;
#194 closed with the two-layer search split documented as accepted
(sequential `src/ai_model_explorer/search/search_service.py` for
CLI/REST, streaming `SearchOrchestrator` for the TUI).

Recently completed: #238–#253 (everything above), `v1.0.1` tagged.

## Known gates

- Dependency locks are generated natively per OS (`scripts/dev.py lock`,
  Python 3.12) from `pyproject.toml` (single source; committed
  `requirements/requirements.in` is generated and drift-checked):
  Linux locks are hash-pinned, Windows locks are plain pip-compile
  output. Dependabot's generated locks are not mergeable as-is
  (marker-split `filelock` pin is dropped).
- Local verify must run with color env vars cleared
  (`FORCE_COLOR` unset), otherwise CLI output tests see ANSI codes.
- Merge evidence: exact-head CI (verify/smoke/coverage/typecheck/audit/
  context/Package) plus Package installation matrix for packaging changes.

## Next step

None queued. Pick the next issue-sized item and refresh this file
when it lands.
