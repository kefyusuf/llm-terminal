# Continuation — current state

Short state file for the next agent/engineer. History lives in
`.planning/archive/` (one append-only file per month, never loaded by
default); do not reconstruct it here.

## Baseline

- Main revision: `4a1e116` (#290)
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
Accuracy backlog COMPLETE — all six core items plus follow-up 3b:
(1) MoE-aware speed #269; (2) CPU bandwidth roofline #272; (3) context-aware
fit verdict (facts path) #275; (4) calibration loop #278; (5) Windows
AMD/Intel detection #281; (6) speed-aware quantization selection #284;
(3b) KV/context-aware search-result fit/context scores #287. No accuracy
backlog items remain. All December-audit issues (#187–#200, #217–#220)
remain closed.

Distribution milestone (#290): renamed to the unique PyPI distribution
`llm-model-explorer` (import `llm_model_explorer`, scripts
`llm-model-explorer`/`-cli`/`-api`) to resolve a three-layer collision with
an unrelated `ai-model-explorer` PyPI project. Display name "AI Model
Explorer", `AIMODEL_` env prefix, and CLI surface preserved. Removed
tracked `build/` artifacts; added README quickstart + `release.yml`
(trusted publishing). Version `2.0.0`; CHANGELOG finalized. Publication is
prepared but NOT yet live — gated on the maintainer's PyPI setup (below).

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

Publish `llm-model-explorer` 2.0.0 to PyPI (maintainer-gated, one-time):
1. On pypi.org, register `kefyusuf/llm-terminal` as a trusted publisher for
   the `llm-model-explorer` project, workflow `release.yml` (GitHub Actions
   OIDC). Do NOT use the name `ai-model-explorer` (owned by another project).
2. Tag the release commit `git tag -a v2.0.0 -m "v2.0.0"` and push the tag.
3. Publish a GitHub Release for `v2.0.0` (notes = the `[2.0.0]` changelog
   section). The `Release` workflow builds and publishes to PyPI via trusted
   publishing; verify `pip install llm-model-explorer` works afterward.
After publication, pick the next issue-sized item with the maintainer.
