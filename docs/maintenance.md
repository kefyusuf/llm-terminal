# Documentation Maintenance

**Effective:** 2026-09-07

Documentation is part of the repository's definition of done. A successful code merge should not leave a known active document materially false.

## Post-Merge Documentation Check

After every successful merge, review whether the change affected any of these surfaces:

| Change type | Documents to review |
|---|---|
| User-visible behavior, commands, configuration | `README.md`, `CHANGELOG.md` |
| New/changed roadmap priority or completed milestone | `.planning/roadmap.md` |
| Component boundaries, ownership, data flow | `.planning/codebase/ARCHITECTURE.md`, `STRUCTURE.md` |
| Dependencies, Python/platform support, CI/tooling | `.planning/codebase/STACK.md`, `TESTING.md` |
| Provider/API/service/storage/auth integration | `.planning/codebase/INTEGRATIONS.md` |
| New risk, removed risk, resolved technical debt | `.planning/codebase/CONCERNS.md` |
| Development/merge/documentation process | this file |

Not every merge needs every document changed. The requirement is to **review the relevant documents and update only those that became stale**.

## Preferred Timing

### Same PR

Update documentation in the implementation PR when:

- the required wording is deterministic from the code change,
- README/config examples change,
- a roadmap item is completed,
- an architecture/integration contract changes,
- the update does not obscure code review.

### Immediate follow-up docs PR

Use a separate narrow docs PR when:

- the implementation PR is already merged,
- a larger baseline rewrite is required,
- documentation needs synthesis across several recently merged PRs.

Open and complete that docs follow-up **before starting unrelated feature work** when the stale documentation could mislead future development decisions.

## Roadmap Rules

`.planning/roadmap.md` contains active work plus a short completed-baseline summary.

When a roadmap task merges successfully:

1. remove it from active work or mark the next concrete sub-step,
2. add it to Completed Baseline only when that summary materially helps prevent re-planning,
3. do not leave completed work presented as an active TODO,
4. do not add speculative work without a concrete user/product/quality reason.

## CHANGELOG Rules

Use `CHANGELOG.md` for release-significant behavior, not every internal refactor.

Include changes that affect:

- user-visible behavior,
- public CLI/REST/config contracts,
- provider support/reliability,
- security boundaries,
- platform/package support,
- major performance/resilience behavior.

Pure test/doc/internal refactors normally do not need a standalone changelog bullet unless they materially change release confidence or maintenance expectations.

## Release Process

Versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html) and
are declared in `pyproject.toml` (`project.version`). `CHANGELOG.md` follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/): in-development
changes accumulate under `## [Unreleased]` in `Added` / `Changed` / `Fixed` /
`Security` groups.

To cut a release:

1. Finalize the changelog: rename `## [Unreleased]` to `## [X.Y.Z] - YYYY-MM-DD`,
   start a fresh empty `## [Unreleased]` above it, and update the compare-link
   references at the bottom of `CHANGELOG.md`.
2. Bump `project.version` in `pyproject.toml` to `X.Y.Z` (the version committed
   in the release commit must match the tag).
3. Qualify the exact release commit: `verify`, `smoke`, and Package CI must be
   green on that head (see `docs/release-readiness.md`).
4. Tag the release commit and push the tag: `git tag -a vX.Y.Z -m "vX.Y.Z"`.
   Tags are the mapping from an installed version back to source; never move
   or delete a published release tag — cut a new patch release instead.
5. Create a GitHub Release for `vX.Y.Z` using the finalized changelog section
   as the release notes. Publishing the Release triggers the `Release` workflow
   (`.github/workflows/release.yml`), which builds the wheel/sdist from the tag,
   runs `twine check`, and publishes to PyPI as `llm-model-explorer` via trusted
   publishing (OIDC, no stored token). The Package workflow remains the
   build/install qualification gate; `workflow_dispatch` on the Release workflow
   builds distributions for inspection without publishing.

One-time PyPI setup (trusted publishing): on pypi.org, register the repository
`kefyusuf/llm-terminal` as a trusted publisher for the `llm-model-explorer`
project with workflow `release.yml` (GitHub Actions, OIDC). The distribution
name `ai-model-explorer` is owned by an unrelated PyPI project (which also
installs the `ai_model_explorer` import package) and must not be used. No API
token is stored in the repository.

## README Rules

`README.md` is user-facing. Keep it focused on:

- what the product does,
- supported surfaces/providers,
- installation/run/configuration,
- important behavior such as provider scope and diagnostics,
- links to deeper developer docs.

Do not turn README into an internal architecture diary.

## Codebase Baseline Rules

Files under `.planning/codebase/` are current-state references, not historical mapper output.

- Avoid volatile line counts unless they are necessary.
- Prefer component names/contracts over line-number references.
- Remove resolved concerns rather than leaving them as ambiguous historical TODOs.
- Keep verified remaining risks in `CONCERNS.md`.
- If a statement cannot be verified from current source/config/CI evidence, omit or qualify it.

## Merge Evidence Rule

Documentation changes follow the same revision-bound merge discipline as code:

- confirm the exact PR head SHA,
- require current CI success for that head,
- require every workflow applicable to the changed paths,
- require Package success when the path-filtered Package workflow is triggered; documentation-only PRs do not require a Package run that is not scheduled,
- confirm there is no unresolved blocking review thread,
- squash merge with the expected head SHA.

A new commit invalidates prior exact-head green evidence.

## Definition of Done

A work item is complete when:

1. implementation/behavior is correct,
2. focused tests pin the contract where applicable,
3. exact-head applicable verification is green,
4. relevant documentation has been reviewed and updated if stale,
5. linked issue/roadmap state reflects the merged result.
