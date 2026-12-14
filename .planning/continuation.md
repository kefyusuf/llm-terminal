# Continuation — current state

Short state file for the next agent/engineer. History lives in
`.planning/archive/` (one append-only file per month, never loaded by
default); do not reconstruct it here.

## Baseline

- Main revision: `c4370b289fcb37c0b22bb39c800446f19853c1be` (#215)
- Date: 2026-12-14

## House rules

- Update this file at the end of a task: baseline revision, open work,
  next step, known gates. Keep it under 80 lines.
- Append narrative history only to the current month's archive file
  (`.planning/archive/continuation-YYYY-MM.md`).
- Agent context entry point and file ownership: `AGENTS.md` (#217).
  The refresh schema for context files: `.agents/prompts/refresh-context.md`
  (#219, once landed).

## Open work

In flight when this state was written:

- #192 residual (CI verify matrix widening) and #198 (release process)
  implementing in their own PRs.
- #217 `AGENTS.md` entry point, then #219 generated-context refresh,
  then #218 `context-check` CI gate.
- #187 security residuals, #188 concurrency residuals, #191 TUI residuals.
- #194 architecture residuals, #193 packaging (src layout), #197 dependency
  major migrations (rich done in #215; textual last).

Recently completed: #195 + #211-#215 merged (pip major bumps with
natively regenerated platform locks), #216/#223 closed as superseded
(main already exceeded their pins), #222 merged and #189 closed.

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

Land #217 (`AGENTS.md` + `CLAUDE.md`), then #219 (meta-prompt and
regeneration), then #218 (`context-check` in CI).
