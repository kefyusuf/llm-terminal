# Continuation — current state

Short state file for the next agent/engineer. History lives in
`.planning/archive/` (one append-only file per month, never loaded by
default); do not reconstruct it here.

## Baseline

- Main revision: `06999f96fa592af2ec183a4beb39713ef493b70d` (#228)
- Date: 2026-12-15

## House rules

- Update this file at the end of a task: baseline revision, open work,
  next step, known gates. Keep it under 80 lines.
- Append narrative history only to the current month's archive file
  (monthly files under `.planning/archive/`).
- Agent context entry point and file ownership: `AGENTS.md`.
  Generated context schema: `.agents/prompts/refresh-context.md`;
  drift report: `python scripts/dev.py context-refresh`.

## Open work

- #219 (this change): meta-prompt, `context-refresh`, regenerated
  lowercase codebase context files. Next after it: #218
  `context-check` CI gate.
- #187 secret hygiene follow-up (`SecretStr` + redaction).
- #188 concurrency residuals (SQLite WAL/timeouts, manager cleanup,
  cache/session locking, multi-instance recovery guard).
- #191 TUI residuals (UI-thread I/O, worker flags, theme startup,
  accessibility).
- #194 architecture residuals (shared search service for CLI/REST,
  `BaseProvider` unification, Rich decoupling, logging wiring).
- #193 packaging (`ai-model-explorer-api` script, then src layout).
- #197 remaining major migrations (psutil, nvidia-ml-py,
  huggingface_hub, textual last; rich done).

Recently completed: #189/#192/#198/#200 closed, #217/#220 merged,
#222/#224/#225/#228 merged, `v1.0.1` tagged, pip majors #211–#215
merged with natively regenerated locks (#216/#223 closed superseded).

## Known gates

- Dependency locks are generated natively per OS (`scripts/dev.py lock`,
  Python 3.12): Linux locks are hash-pinned, Windows locks are plain
  pip-compile output. Dependabot's generated locks are not mergeable
  as-is (marker-split `filelock` pin is dropped).
- Local verify must run with color env vars cleared
  (`FORCE_COLOR` unset), otherwise CLI output tests see ANSI codes.
- Merge evidence: exact-head CI (verify/smoke/coverage/typecheck/audit)
  plus Package installation matrix for packaging changes.

## Next step

After #219 merges, implement #218 (`context-check` + CI job), then
#188(a) SQLite hygiene as the next code PR.
