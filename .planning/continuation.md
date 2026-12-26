# Continuation — current state

Short state file for the next agent/engineer. History lives in
`.planning/archive/` (one append-only file per month, never loaded by
default); do not reconstruct it here.

## Baseline

- Main revision: `be9beaedfc2ebc214d9891683fd563ffa1738b30` (#275)
- Date: 2026-12-27

## House rules

- Update this file at the end of a task: baseline revision, open work,
  next step, known gates. Keep it under 80 lines.
- Append narrative history only to the current month's archive file
  (monthly files under `.planning/archive/`).
- Agent context entry point and file ownership: `AGENTS.md`.
  Generated context schema: `.agents/prompts/refresh-context.md`;
  drift report: `python scripts/dev.py context-refresh`; gate: `python scripts/dev.py context-check`.

## Open work

Direction decided 2026-12-27: **personal excellence** (see roadmap). The
competitive analysis found the speed formula already matches the traction
leader; the gap is distribution/corpus/community, so the chosen path is
accuracy + a measurement-first personal loop, not a flywheel operation.
Prioritized accuracy backlog (roadmap table): (1) MoE-aware speed — DONE
(#269); (2) CPU bandwidth roofline — DONE (#272); (3) context-aware fit
verdict (facts path) — DONE (#275); next (4) calibration loop, (5) Windows
AMD/Intel detection, (6) quant-aware recommendation sanity, (3b) wire
KV/context into search-result scores. All December-audit issues
(#187–#200, #217–#220) remain closed.

Recently completed: #238–#253 (December audit round), `v1.0.1` tagged;
#256–#261 (2026-12-26 security/dependency round): Windows locks
regenerated natively to the Linux-proven patched versions (all 38
Dependabot alerts closed), PyYAML 6.0.5 on both platforms
(CVE-2026-142207), mypy 2.5.0, ruff 0.17.8, urllib3 2.8.1,
huggingface_hub 2.8.0; #263/#264 fixed the hardware-startup pilot
flake (fixed 0.4s startup budget → deadline-based waits) that had
intermittently failed main CI. Stale merged/superseded remote branches
were pruned (only the PR-less `fix/open-issues` umbrella remains; its
content landed via #201–#209).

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

Backlog item 4: measurement-first calibration loop — let the existing
Ollama calibration harness update per-machine scoring coefficients (it
measures real tok/s today but "no scoring coefficient is changed"). Design
how measured coefficients persist and feed the speed estimate without
overclaiming accuracy.
