---
generated: true
generated_from: dd7e3bf914b210149e50c023fc48ade5b2ee2876
generated_at: 2026-12-15
generator: .agents/prompts/refresh-context.md@v1
sources: [pyproject.toml, scripts/dev.py, .github/workflows/ci.yml, .github/workflows/package.yml, .github/workflows/live.yml]
---

# Testing

All lanes run through `scripts/dev.py` in the project `.venv`
(`python scripts/dev.py bootstrap` creates it from the platform dev
lock). Local runs must unset `FORCE_COLOR` (and similar color env
vars); otherwise CLI output tests see ANSI codes CI does not produce.

## Lanes

| Lane | Command | What it proves |
|---|---|---|
| verify | `python scripts/dev.py verify` | Full pytest suite, import smoke (`import main, app`), ruff check |
| coverage | `python scripts/dev.py coverage` | Pytest with branch coverage; gate `fail_under = 80` in `pyproject.toml` (ratchet up only) |
| smoke | `python scripts/dev.py smoke` | `cli system`, REST API boot, TUI headless boot (`AIMODEL_SMOKE=1`), in-process download manager |
| typecheck | mypy (CI job) | All production modules/packages: `src/llm_model_explorer/api_server.py cli.py config.py main.py tui_app.py app core downloads providers results search terminal_ui` gate in `.github/workflows/ci.yml` |
| audit | `pip-audit --require-hashes` (CI job) | CVE check over the two Linux lock files |
| context | `python scripts/dev.py context-check` (CI job) | Dead backticked paths in `AGENTS.md`, `.planning/` (excluding archive), and `README.md` fail; stale `generated_from` baselines warn |
| live | `python scripts/dev.py live` | Opt-in only: live provider/network tests (`--run-live`) + release preflight; never a merge gate |
| package | `.github/workflows/package.yml` | Builds wheel+sdist candidate once, then installs them fresh (outside the checkout) across the OS/Python matrix and runs installed-distribution checks |

## CI matrices (`.github/workflows/ci.yml`)

- `verify`: Ubuntu + Windows × Python 3.11/3.12/3.13/3.14.
- `smoke`: Ubuntu + Windows × Python 3.12/3.14.
- `coverage`, `typecheck`, `audit`: Ubuntu, Python 3.12.
- `macos`: macOS verify + smoke on Python 3.12 (bootstrap falls back to
  the plain `requirements-dev.txt` lock there).
- `package.yml` installation: Ubuntu/Windows/macOS × Python
  3.10–3.14 × wheel/sdist. Python 3.10 is covered here (wheel installs
  resolve `filelock` via `pyproject.toml` markers); the committed locks
  are generated on 3.12 and pin `filelock>=3.11`, so there is no 3.10
  verify lane.

Merge evidence is exact-head CI on the PR (plus Package for packaging
changes). A green run on a parent commit does not count.

## Layout

- `tests/test_*.py` — 132 test files, one per behavior area; fixtures
  under `tests/fixtures/` (for example sanitized Ollama HTML).
- Provider/network tests use fake sessions/APIs (`FakeSession`,
  `FakeResponse`); keep stubs accepting `**kwargs` like `requests`.
- Regression tests pin specific past bugs by name (for example
  `tests/test_hf_retry_after_cap.py`, `tests/test_hf_list_timeout.py`,
  `tests/test_version_metadata.py` — the last also guards
  pyproject/CHANGELOG version alignment).
- Add a regression test to the PR that fixes a bug; name it after the
  behavior, not the PR number.
