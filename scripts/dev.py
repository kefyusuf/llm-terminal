from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

SUPPORTED_PYTHON_MIN = (3, 10)
SUPPORTED_PYTHON_MAX = (3, 14)
LOCK_PYTHON = (3, 12)
REQUIREMENTS_DIRNAME = "requirements"


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def requirements_dir(root: Path) -> Path:
    candidate = root / REQUIREMENTS_DIRNAME
    if candidate.exists():
        return candidate
    return root


def requirement_path(root: Path, name: str) -> Path:
    return requirements_dir(root) / name


def ensure_supported_python(version_info: tuple[int, ...] | None = None) -> None:
    version = version_info or tuple(sys.version_info)
    major_minor = version[:2]
    if major_minor < SUPPORTED_PYTHON_MIN or major_minor > SUPPORTED_PYTHON_MAX:
        raise SystemExit("scripts/dev.py requires Python 3.10-3.14")


def select_lock_targets(system_name: str | None = None) -> list[tuple[str, str]]:
    resolved_system = system_name or platform.system()
    if resolved_system == "Windows":
        return [
            ("requirements.in", "requirements-windows.txt"),
            ("requirements-dev.in", "requirements-dev-windows.txt"),
        ]
    if resolved_system == "Linux":
        return [
            ("requirements.in", "requirements-linux.txt"),
            ("requirements-dev.in", "requirements-dev-linux.txt"),
        ]
    raise SystemExit(f"Unsupported platform for lock management: {resolved_system}")


def select_dev_lock(system_name: str | None = None) -> str:
    resolved_system = system_name or platform.system()
    if resolved_system == "Darwin":
        return "requirements-dev.txt"
    return select_lock_targets(resolved_system)[1][1]


def venv_python_path(root: Path, system_name: str | None = None) -> Path:
    resolved_system = system_name or platform.system()
    if resolved_system == "Windows":
        return root / ".venv" / "Scripts" / "python.exe"
    return root / ".venv" / "bin" / "python"


def read_venv_python_version(venv_dir: Path) -> tuple[int, int] | None:
    config_path = venv_dir / "pyvenv.cfg"
    if not config_path.exists():
        return None

    for line in config_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("version ="):
            continue

        raw_version = line.split("=", 1)[1].strip()
        parts = raw_version.split(".")
        if len(parts) < 2:
            return None

        try:
            return int(parts[0]), int(parts[1])
        except ValueError:
            return None

    return None


def ensure_virtualenv(root: Path, system_name: str | None = None) -> Path:
    venv_dir = root / ".venv"
    expected_python = venv_python_path(root, system_name)
    expected_version = tuple(sys.version_info[:2])
    existing_version = read_venv_python_version(venv_dir)
    needs_recreate = venv_dir.exists() and (
        not expected_python.exists() or (existing_version is not None and existing_version != expected_version)
    )

    if needs_recreate:
        shutil.rmtree(venv_dir)
    if not venv_dir.exists():
        subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True, cwd=root)
    return venv_dir


def ensure_pip(venv_python: Path, root: Path) -> None:
    result = subprocess.run(
        [str(venv_python), "-m", "pip", "--version"],
        check=False,
        cwd=root,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return

    subprocess.run([str(venv_python), "-m", "ensurepip", "--upgrade"], check=True, cwd=root)


def install_lockfile(venv_python: Path, lockfile: Path, root: Path) -> None:
    if not lockfile.exists():
        raise SystemExit(f"Missing committed lock file: {lockfile.name}")

    subprocess.run(
        [str(venv_python), "-m", "pip", "install", "-r", str(lockfile)],
        check=True,
        cwd=root,
    )


def install_project(venv_python: Path, root: Path) -> None:
    if not (root / "pyproject.toml").exists():
        return

    subprocess.run(
        [str(venv_python), "-m", "pip", "install", "--no-deps", "-e", "."],
        check=True,
        cwd=root,
    )


def bootstrap() -> int:
    ensure_supported_python()
    root = project_root()
    system_name = platform.system()
    ensure_virtualenv(root, system_name)
    venv_python = venv_python_path(root, system_name)
    ensure_pip(venv_python, root)
    lockfile = requirement_path(root, select_dev_lock(system_name))
    install_lockfile(venv_python, lockfile, root)
    install_project(venv_python, root)
    print(f"[bootstrap] installed from {lockfile.relative_to(root).as_posix()}")
    return 0


def compile_lock(source_file: Path, output_file: Path, cwd: Path) -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "piptools",
            "compile",
            "--strip-extras",
            "--generate-hashes",
            "--allow-unsafe",
            f"--output-file={output_file.relative_to(cwd).as_posix()}",
            source_file.relative_to(cwd).as_posix(),
        ],
        check=True,
        cwd=cwd,
    )


def normalize_lock_text(text: str) -> str:
    lines = text.splitlines()
    start_index = 0

    for index, line in enumerate(lines):
        if not line or line.startswith("#"):
            continue
        start_index = index
        break
    else:
        return ""

    return "\n".join(lines[start_index:]).strip()


def _write_generated_runtime_requirements(root: Path, target: Path) -> None:
    """Write the runtime requirements file from pyproject dependencies (#193).

    `pyproject.toml` [project.dependencies] is the single source of truth
    for runtime bounds. The committed requirements.in is the generated
    output of this function (kept for tooling that resolves it directly,
    e.g. the macOS bootstrap wrapper); lock --check fails when it drifts.
    """
    dependencies = _runtime_requirement_lines(root)
    header = "# Generated from pyproject.toml [project.dependencies] by scripts/dev.py lock. Do not edit.\n"
    target.write_text(header + "\n".join(dependencies) + "\n", encoding="utf-8")


def _stage_lock_sources(root: Path, staging_root: Path, system_name: str | None = None) -> Path:
    """Prepare a staging requirements/ tree: generated runtime .in, copied dev .in, existing outputs."""
    staging_requirements = staging_root / REQUIREMENTS_DIRNAME
    staging_requirements.mkdir(parents=True, exist_ok=True)
    _write_generated_runtime_requirements(root, staging_requirements / "requirements.in")
    shutil.copy2(
        requirement_path(root, "requirements-dev.in"),
        staging_requirements / "requirements-dev.in",
    )
    for _source_name, output_name in select_lock_targets(system_name):
        committed_output = requirement_path(root, output_name)
        if committed_output.exists():
            shutil.copy2(committed_output, staging_requirements / output_name)
    return staging_requirements


def _runtime_requirement_lines(root: Path) -> list[str]:
    """Return dependency lines generated from pyproject [project.dependencies]."""
    try:
        import tomllib
    except ModuleNotFoundError:
        raise SystemExit(
            "[lock] generating requirements from pyproject.toml requires "
            "Python 3.11+ (canonical lock runtime is Python 3.12)"
        ) from None
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    return list(data["project"]["dependencies"])


def _check_runtime_requirements_fresh(root: Path) -> None:
    """Fail when the committed generated requirements.in drifts from pyproject."""
    committed = requirement_path(root, "requirements.in")
    if not committed.exists():
        raise SystemExit("Missing generated requirements file: requirements.in")
    committed_lines = [
        line.strip()
        for line in committed.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if committed_lines != _runtime_requirement_lines(root):
        raise SystemExit(
            "Generated requirements file is stale: requirements.in "
            "(regenerate with `python scripts/dev.py lock`)"
        )


def check_lock_targets(root: Path, system_name: str | None = None) -> None:
    _check_runtime_requirements_fresh(root)
    for source_name, output_name in select_lock_targets(system_name):
        output_file = requirement_path(root, output_name)

        if not output_file.exists():
            raise SystemExit(f"Missing committed lock file: {output_name}")

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            temp_requirements = _stage_lock_sources(root, temp_root, system_name)
            generated_file = temp_requirements / output_name
            compile_lock(temp_requirements / source_name, generated_file, temp_root)
            generated_text = normalize_lock_text(generated_file.read_text(encoding="utf-8"))

        committed_text = normalize_lock_text(output_file.read_text(encoding="utf-8"))
        if committed_text != generated_text:
            raise SystemExit(f"Lock file is stale: {output_name}")


def lock(*, check: bool = False) -> int:
    ensure_supported_python()
    root = project_root()
    system_name = platform.system()
    current_version = tuple(sys.version_info[:2])

    if current_version != LOCK_PYTHON:
        current_label = f"{current_version[0]}.{current_version[1]}"
        lock_label = f"{LOCK_PYTHON[0]}.{LOCK_PYTHON[1]}"
        if check:
            print(
                f"[lock] skipping freshness check on Python {current_label}; canonical lock runtime is Python {lock_label}"
            )
            return 0
        raise SystemExit(f"[lock] regenerate committed lock files with Python {lock_label}")

    if os.environ.get("AIMODEL_LOCK_ALL") == "1":
        raise SystemExit(
            "[lock] cross-platform lock generation is unsupported; "
            "run lock separately on each target OS"
        )

    if check:
        check_lock_targets(root, system_name)
        print(f"[lock] {system_name} lock files are fresh")
        return 0

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        staged_requirements = _stage_lock_sources(root, temp_root, system_name)
        # Refresh the committed generated .in alongside the locks it feeds.
        shutil.copy2(
            staged_requirements / "requirements.in",
            requirement_path(root, "requirements.in"),
        )
        for source_name, output_name in select_lock_targets(system_name):
            compile_lock(
                staged_requirements / source_name,
                staged_requirements / output_name,
                temp_root,
            )
            shutil.copy2(
                staged_requirements / output_name,
                requirement_path(root, output_name),
            )
            print(f"[lock] regenerated {REQUIREMENTS_DIRNAME}/{output_name}")

    return 0


def run_checked_step(
    step_name: str,
    command: list[str],
    root: Path,
    *,
    lane: str = "verify",
) -> None:
    try:
        subprocess.run(command, check=True, cwd=root)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"[{lane}] {step_name} failed") from exc


def verify() -> int:
    ensure_supported_python()
    root = project_root()
    venv_python = venv_python_path(root)

    if not venv_python.exists():
        raise SystemExit("[verify] missing virtualenv; run python scripts/dev.py bootstrap first")

    run_checked_step("pytest", [str(venv_python), "-m", "pytest", "-q"], root)
    run_checked_step(
        "import smoke",
        [str(venv_python), "-c", "import llm_model_explorer.main, llm_model_explorer.app; print('import-ok')"],
        root,
    )
    run_checked_step("ruff", [str(venv_python), "-m", "ruff", "check", "."], root)
    return 0


def coverage(*, fail_under: float | None = None) -> int:
    """Run the deterministic pytest-cov lane through the project virtualenv."""
    ensure_supported_python()
    root = project_root()
    venv_python = venv_python_path(root)

    if not venv_python.exists():
        raise SystemExit("[coverage] missing virtualenv; run python scripts/dev.py bootstrap first")

    command = [
        str(venv_python),
        "-m",
        "pytest",
        "-q",
        "--cov=.",
        # Passed on the command line (not only in pyproject) so subprocesses
        # spawned by tests also record branch data and can be combined.
        "--cov-branch",
        "--cov-report=term-missing",
    ]
    if fail_under is not None:
        command.append(f"--cov-fail-under={fail_under:g}")

    run_checked_step("pytest-cov", command, root, lane="coverage")
    return 0


def run_smoke_step(
    step_name: str,
    command: list[str],
    root: Path,
    *,
    timeout: int,
    env: dict[str, str] | None = None,
) -> None:
    try:
        subprocess.run(command, check=True, cwd=root, timeout=timeout, env=env)
    except subprocess.TimeoutExpired as exc:
        raise SystemExit(f"[smoke] {step_name} timed out") from exc
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"[smoke] {step_name} failed") from exc


def smoke() -> int:
    ensure_supported_python()
    root = project_root()
    venv_python = venv_python_path(root)

    if not venv_python.exists():
        raise SystemExit("[smoke] missing virtualenv; run python scripts/dev.py bootstrap first")

    smoke_env = os.environ.copy()
    smoke_env["AIMODEL_SMOKE"] = "1"
    tui_timeout = 45

    run_smoke_step("cli", [str(venv_python), "-m", "llm_model_explorer.cli", "system"], root, timeout=10)
    run_smoke_step(
        "api",
        [str(venv_python), "-m", "llm_model_explorer.api_server"],
        root,
        timeout=15,
        env=smoke_env,
    )
    run_smoke_step(
        "tui",
        [str(venv_python), "-m", "llm_model_explorer.main"],
        root,
        timeout=tui_timeout,
        env=smoke_env,
    )
    run_smoke_step(
        "download-manager",
        [str(venv_python), "-m", "llm_model_explorer.downloads.manager"],
        root,
        timeout=15,
        env=smoke_env,
    )
    return 0


def run_live_step(
    step_name: str,
    command: list[str],
    root: Path,
    *,
    timeout: int,
) -> None:
    try:
        subprocess.run(command, check=True, cwd=root, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise SystemExit(f"[live] {step_name} timed out") from exc
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"[live] {step_name} failed") from exc


def live() -> int:
    ensure_supported_python()
    root = project_root()
    venv_python = venv_python_path(root)

    if not venv_python.exists():
        raise SystemExit("[live] missing virtualenv; run python scripts/dev.py bootstrap first")

    run_live_step(
        "pytest",
        [str(venv_python), "-m", "pytest", "-q", "--run-live"],
        root,
        timeout=720,
    )
    run_live_step(
        "release-preflight",
        [str(venv_python), "-m", "scripts.release_check"],
        root,
        timeout=120,
    )
    return 0


def not_implemented(command_name: str) -> int:
    raise SystemExit(f"scripts/dev.py {command_name} is not implemented yet")


CONTEXT_PROMPT_PATH = ".agents/prompts/refresh-context.md"
CONTEXT_DIRNAME = ".planning/codebase"


def _read_generated_from(path: Path) -> str | None:
    """Return the ``generated_from`` front-matter value of a context file, if any."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    if not lines or lines[0].strip() != "---":
        return None
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if line.startswith("generated_from:"):
            return line.split(":", 1)[1].strip()
    return None


def _git_text(root: Path, *args: str) -> str | None:
    result = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        return None
    return result.stdout


def context_refresh() -> int:
    """Print the refresh meta-prompt plus per-file changes since generated_from."""
    root = project_root()
    prompt_path = root / CONTEXT_PROMPT_PATH
    if not prompt_path.exists():
        raise SystemExit(f"[context-refresh] missing prompt file: {CONTEXT_PROMPT_PATH}")
    print(prompt_path.read_text(encoding="utf-8"))
    print("\n===== CHANGES SINCE generated_from =====\n")
    context_dir = root / CONTEXT_DIRNAME
    for path in sorted(context_dir.glob("*.md")):
        rel = path.relative_to(root).as_posix()
        generated_from = _read_generated_from(path)
        if not generated_from:
            print(f"{rel}: no generated_from front matter")
            continue
        count = _git_text(root, "rev-list", "--count", f"{generated_from}..HEAD")
        if count is None:
            print(f"{rel}: generated_from {generated_from[:12]} is not available in this clone")
            continue
        changed = [
            line
            for line in (_git_text(root, "diff", "--name-only", f"{generated_from}..HEAD") or "").splitlines()
            if line
        ]
        dirs = Counter(p.split("/", 1)[0] for p in changed)
        print(
            f"{rel}: generated_from {generated_from[:12]} "
            f"({count.strip()} commits behind, {len(changed)} files changed)"
        )
        if dirs:
            print("  changed dirs: " + ", ".join(f"{d}({n})" for d, n in dirs.most_common()))
        log_lines = (_git_text(root, "log", "--oneline", f"{generated_from}..HEAD") or "").splitlines()
        for line in log_lines[:20]:
            print(f"  {line}")
        if len(log_lines) > 20:
            print(f"  ... ({len(log_lines) - 20} more commits)")
    return 0


CONTEXT_STALE_COMMIT_THRESHOLD = 50
_CONTEXT_PATH_EXTENSIONS = (".py", ".md", ".toml", ".yml", ".yaml", ".txt", ".cfg", ".ini", ".in")
_CONTEXT_WALK_EXCLUDES = {
    ".git",
    ".venv",
    ".worktrees",
    "__pycache__",
    "node_modules",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
}


def _context_scan_files(root: Path) -> list[Path]:
    files = [root / "AGENTS.md", root / "README.md"]
    planning = root / ".planning"
    if planning.is_dir():
        files.extend(
            path
            for path in sorted(planning.rglob("*.md"))
            if "archive" not in path.relative_to(planning).parts
        )
    return [path for path in files if path.is_file()]


def _context_tree_names(root: Path) -> tuple[set[str], set[str]]:
    basenames: set[str] = set()
    dirnames: set[str] = set()
    for _dirpath, children, filenames in os.walk(root):
        children[:] = [name for name in children if name not in _CONTEXT_WALK_EXCLUDES]
        dirnames.update(children)
        basenames.update(filenames)
    return basenames, dirnames


def _context_code_spans(text: str) -> list[str]:
    without_fences = re.sub(r"```.*?```", "", text, flags=re.S)
    return re.findall(r"`([^`]+)`", without_fences)


def _context_token_is_dead(token: str, root: Path, basenames: set[str], dirnames: set[str]) -> bool:
    candidate = re.sub(r":\d+$", "", token.strip().strip(",;()"))
    if (
        not candidate
        or " " in candidate
        or "://" in candidate
        or "*" in candidate
        or candidate.startswith("/")
        or any(char in candidate for char in "{}[]<>=")
        or "YYYY" in candidate
        or re.fullmatch(r"v?\d+(\.\d+)*", candidate)
    ):
        return False
    if "/" in candidate:
        if candidate.endswith("/"):
            leaf = candidate.strip("/").rsplit("/", 1)[-1]
            return not (root / candidate).is_dir() and leaf not in dirnames
        last = candidate.rsplit("/", 1)[-1]
        if "." not in last:
            return False
        if last.endswith(_CONTEXT_PATH_EXTENSIONS):
            return not (root / candidate).exists()
        head = candidate.rpartition(".")[0]
        return not (root / f"{head}.py").exists()
    if candidate.endswith(_CONTEXT_PATH_EXTENSIONS):
        return candidate not in basenames
    return False


def _context_front_matter_sources(path: Path) -> list[str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    if not lines or lines[0].strip() != "---":
        return []
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if line.startswith("sources:"):
            raw = line.split(":", 1)[1].strip().strip("[]")
            return [item.strip().strip("'\"") for item in raw.split(",") if item.strip()]
    return []


def context_check() -> int:
    """Fail on dead backticked paths in agent context files; warn on stale baselines.

    Scans `AGENTS.md`, `README.md`, and `.planning/**/*.md` (excluding the
    append-only archive). Dotted module references (`core/scoring.fit`)
    resolve to their `.py` module; bare filenames resolve anywhere in the
    tree. Staleness warnings (exit 0) fire when a generated file is more
    than CONTEXT_STALE_COMMIT_THRESHOLD commits behind its
    `generated_from` in a directory its sources cover.
    """
    root = project_root()
    basenames, dirnames = _context_tree_names(root)
    dead: list[tuple[str, str]] = []
    files = _context_scan_files(root)
    for path in files:
        rel = path.relative_to(root).as_posix()
        for token in _context_code_spans(path.read_text(encoding="utf-8", errors="ignore")):
            if _context_token_is_dead(token, root, basenames, dirnames):
                dead.append((rel, token.strip()))
    warnings: list[str] = []
    context_dir = root / CONTEXT_DIRNAME
    if context_dir.is_dir():
        for path in sorted(context_dir.glob("*.md")):
            rel = path.relative_to(root).as_posix()
            generated_from = _read_generated_from(path)
            if not generated_from:
                continue
            count = _git_text(root, "rev-list", "--count", f"{generated_from}..HEAD")
            if count is None:
                warnings.append(f"{rel}: generated_from {generated_from[:12]} not available in this clone")
                continue
            behind = int(count.strip())
            if behind <= CONTEXT_STALE_COMMIT_THRESHOLD:
                continue
            sources = _context_front_matter_sources(path)
            source_tops = {source.split("/", 1)[0] for source in sources}
            changed = (
                _git_text(root, "diff", "--name-only", f"{generated_from}..HEAD") or ""
            ).splitlines()
            overlap = sorted(source_tops & {item.split("/", 1)[0] for item in changed if item})
            if overlap:
                warnings.append(
                    f"{rel}: {behind} commits behind generated_from "
                    f"in {', '.join(overlap)} (refresh due)"
                )
    for rel, token in dead:
        print(f"DEAD {rel}: {token}")
    for warning in warnings:
        print(f"WARN {warning}")
    if dead:
        print(f"[context-check] {len(dead)} dead path(s) in {len(files)} scanned file(s)")
        return 1
    print(f"[context-check] ok ({len(files)} files scanned, {len(warnings)} warning(s))")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Project development helper commands")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("bootstrap", help="Create or reuse .venv and install the platform dev lock")
    subparsers.add_parser("verify", help="Run the project verify lane")
    coverage_parser = subparsers.add_parser(
        "coverage", help="Run pytest with coverage reporting and the configured coverage gate"
    )
    coverage_parser.add_argument(
        "--fail-under",
        type=float,
        default=None,
        metavar="PERCENT",
        help="Override the configured coverage threshold (use 0 only for baseline measurement)",
    )
    subparsers.add_parser("smoke", help="Run the project smoke lane")
    subparsers.add_parser(
        "context-refresh",
        help="Print the agent-context refresh prompt plus changes since each file's generated_from",
    )
    subparsers.add_parser(
        "context-check",
        help="Fail on dead paths referenced by agent context files; warn on stale generated_from baselines",
    )
    subparsers.add_parser("live", help="Run the live integration lane (pytest --run-live + release preflight)")
    lock_parser = subparsers.add_parser("lock", help="Manage committed lock files")
    lock_parser.add_argument("--check", action="store_true", help="Fail if the current-platform locks are missing or stale")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "bootstrap":
        return bootstrap()
    if args.command == "verify":
        return verify()
    if args.command == "coverage":
        return coverage(fail_under=args.fail_under)
    if args.command == "smoke":
        return smoke()
    if args.command == "context-refresh":
        return context_refresh()
    if args.command == "context-check":
        return context_check()
    if args.command == "live":
        return live()
    if args.command == "lock":
        return lock(check=args.check)

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
