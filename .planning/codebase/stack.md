---
generated: true
generated_from: 1ed39958b5208cdb8a2cb5d7b196e8b76c130901
generated_at: 2026-12-26
generator: .agents/prompts/refresh-context.md@v1
sources: [pyproject.toml, requirements/requirements.in, requirements/requirements-dev.in, scripts/dev.py]
---

# Stack

## Runtime

- Python `>=3.10,<3.15` (`pyproject.toml`); canonical lock-generation
  runtime is Python 3.12 (`scripts/dev.py` `LOCK_PYTHON`).
- Distribution: setuptools src layout (single top-level package
  `llm_model_explorer` under `src/`), wheel + sdist
  (`llm-model-explorer` 1.0.1). Three console scripts:
  `llm-model-explorer` (`llm_model_explorer.main:main`),
  `llm-model-explorer-cli` (`llm_model_explorer.cli:cli`), and
  `llm-model-explorer-api` (`llm_model_explorer.api_server:main`).

Runtime dependencies (single source: `pyproject.toml`
`[project.dependencies]`; `requirements/requirements.in` is generated
from it by `scripts/dev.py lock`):

| Package | Bound | Used for |
|---|---|---|
| `huggingface_hub` | `>=2.8.0,<3.0` | HF search, metadata, downloads |
| `textual` | `>=0.86,<9.0` | TUI framework |
| `rich` | `>=15.0.0,<16.0` | Terminal rendering (via textual and CLI tables) |
| `psutil` | `>=5.9,<8.0` | CPU/RAM hardware probes |
| `nvidia-ml-py` | `>=12.560,<14.0` | NVIDIA GPU probing via NVML |
| `requests` / `urllib3` | `>=2.32,<3.0` / `>=2.8.1,<3.0` | HTTP (shared pooled sessions) |
| `pydantic-settings` | `>=2.0,<3.0` | `config.Settings` |
| `click` | `>=8.0,<9.0` | CLI |
| `beautifulsoup4` | `>=4.12,<5.0` | Ollama registry scraping |
| `loguru` | `>=0.7,<1.0` | Logging sink in parts of the app |
| `pyperclip` | `>=1.8,<2.0` | Copy-to-clipboard in the TUI |
| `platformdirs` | `>=4.0,<5.0` | Per-user data directories |
| `filelock` | `>=4.3,<5.0` (py>=3.11), `>=3.20.3,<5.0` (py<3.11) | HF download locks |

The `filelock` split is deliberate: 4.3+ fixes known CVEs but requires
Python 3.11+, so 3.10 resolves the newest compatible 3.x/4.1 line.

## Dev dependencies

Declared in `requirements/requirements-dev.in`: `pytest>=9.2.0,<10.0`,
`pytest-cov>=7.1.0,<8.0`, `ruff>=0.17.8,<1.0`, `mypy>=2.5.0,<3.0`,
`types-requests>=2.33.0.20261030`, `pip-tools>=7.7,<8.0`.

Tooling configuration lives in `pyproject.toml`: ruff (line-length 100,
target py310, `E/W/F/I/UP/B/C4/SIM/RUF/S` with bandit `S`; `S603`/`S607`
ignored because subprocess calls are fixed argv lists and tools resolve
from PATH on purpose), mypy (`python_version = 3.10`, not strict),
pytest (`testpaths = ["tests"]`), coverage (branch, `fail_under = 80`).

## Dependency locks

Committed per-OS locks under `requirements/`:

- Linux: `requirements-linux.txt`, `requirements-dev-linux.txt` —
  hash-pinned (`pip-compile --generate-hashes --allow-unsafe`).
- Windows: `requirements-windows.txt`, `requirements-dev-windows.txt` —
  plain pip-compile output (no hashes). This asymmetry is pre-existing
  drift; do not regenerate Windows locks wholesale inside unrelated PRs.
- `requirements.txt` / `requirements-dev.txt` — plain fallbacks for
  platforms without a committed lock (selected by `scripts/dev.py`).

Regenerate natively per OS with `python scripts/dev.py lock` on Python
3.12 (cross-platform generation is explicitly unsupported). Never
hand-edit locks; Dependabot-generated locks are not mergeable as-is
(they drop the `filelock` pin for `python_version >= "3.11"`).
`pip-audit --require-hashes` runs over the two Linux locks in CI.
