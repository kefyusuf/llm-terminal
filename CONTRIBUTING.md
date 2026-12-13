# Contributing

Thanks for helping improve AI Model Explorer. This page covers how to set up a
checkout, which checks must pass, and what a pull request needs.

## Set up

Use Python 3.10–3.14. Python 3.12 is the canonical lock runtime.

```bash
git clone https://github.com/kefyusuf/llm-terminal
cd llm-terminal
python scripts/dev.py bootstrap   # creates .venv from the committed lock file
```

After bootstrap, run tools through the project virtualenv
(`.venv/bin/python` on Linux/macOS, `.venv/Scripts/python.exe` on Windows).

## Checks before you open a pull request

```bash
python scripts/dev.py verify      # pytest, import smoke, ruff
python scripts/dev.py coverage    # branch coverage; floor set in pyproject.toml
python scripts/dev.py smoke       # offline-safe CLI, API, TUI and download checks
.venv/bin/python -m mypy api_server.py cli.py config.py main.py tui_app.py \
    app core downloads providers results search terminal_ui
```

CI runs the same lanes on Ubuntu, Windows and macOS, plus a `pip-audit` job
over the locked dependencies.

- **Tests:** every bug fix comes with a test that fails without the fix.
  Tests must not need network access unless they live in the live lane.
- **Lint:** `ruff check .` must pass, including the security (`S`) rules. If you
  silence a rule, use a narrow `# noqa: <code>` with a reason.
- **Coverage:** the floor in `pyproject.toml` is a ratchet. Raise it when
  coverage grows; do not lower it or exclude production code to pass.

## Dependencies

- Edit dependency ranges in `requirements/requirements.in` and
  `requirements/requirements-dev.in` (and `pyproject.toml` for runtime ranges).
- Regenerate the hash-pinned locks with `python scripts/dev.py lock` on
  Python 3.12, once on Linux and once on Windows. Cross-platform lock
  generation is not supported.
- Commit the `.in` change and every regenerated lock in the same pull request.

## Pull requests

- Keep each pull request to one change, and link the issue it fixes
  (`Fixes #123`).
- Describe what a user sees before and after the change.
- Update `CHANGELOG.md` for user-visible changes.
- Do not include tokens, credentials, private model names or local paths in
  code, logs, screenshots or descriptions.

## Security issues

Do not open a public issue for a suspected vulnerability. Follow
[SECURITY.md](SECURITY.md) to report it privately.

## Where things live

[docs/structure.md](docs/structure.md) describes the repository layout, and
[docs/README.md](docs/README.md) indexes the rest of the documentation.
