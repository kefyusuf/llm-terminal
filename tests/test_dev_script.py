from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest


def _load_dev_module():
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "dev.py"
    assert module_path.exists(), "scripts/dev.py must exist"

    spec = importlib.util.spec_from_file_location("dev_script", module_path)
    assert spec is not None and spec.loader is not None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bootstrap_rejects_unsupported_python():
    dev = _load_dev_module()

    with pytest.raises(SystemExit, match=r"requires Python 3\.10-3\.14"):
        dev.ensure_supported_python((3, 15, 0))


def test_requirement_path_prefers_requirements_directory(tmp_path):
    dev = _load_dev_module()
    requirements_dir = tmp_path / "requirements"
    requirements_dir.mkdir()

    assert dev.requirement_path(tmp_path, "requirements.in") == requirements_dir / "requirements.in"


def test_bootstrap_selects_windows_dev_lock():
    dev = _load_dev_module()

    assert dev.select_dev_lock("Windows") == "requirements-dev-windows.txt"


def test_bootstrap_selects_linux_dev_lock():
    dev = _load_dev_module()

    assert dev.select_dev_lock("Linux") == "requirements-dev-linux.txt"


def test_bootstrap_creates_missing_venv_and_installs_platform_lock(tmp_path, monkeypatch):
    dev = _load_dev_module()
    (tmp_path / "requirements-dev-windows.txt").write_text("pytest==8.4.2\n", encoding="utf-8")

    calls = []

    def _fake_run(cmd, check, cwd, **kwargs):
        calls.append((cmd, cwd, kwargs))

        class _Result:
            returncode = 0
            stdout = "pip 26.1.1"
            stderr = ""

        return _Result()

    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)
    monkeypatch.setattr(dev.platform, "system", lambda: "Windows")
    monkeypatch.setattr(dev.sys, "executable", "C:/Python312/python.exe")
    monkeypatch.setattr(dev.subprocess, "run", _fake_run)

    assert dev.bootstrap() == 0
    assert calls[0][0] == ["C:/Python312/python.exe", "-m", "venv", str(tmp_path / ".venv")]
    assert calls[-1][0] == [
        str(tmp_path / ".venv" / "Scripts" / "python.exe"),
        "-m",
        "pip",
        "install",
        "-r",
        str(tmp_path / "requirements-dev-windows.txt"),
    ]


def test_bootstrap_reuses_existing_venv(tmp_path, monkeypatch):
    dev = _load_dev_module()
    (tmp_path / "requirements-dev-linux.txt").write_text("pytest==8.4.2\n", encoding="utf-8")
    existing_python = tmp_path / ".venv" / "bin" / "python"
    existing_python.parent.mkdir(parents=True)
    existing_python.write_text("", encoding="utf-8")

    calls = []

    def _fake_run(cmd, check, cwd, **kwargs):
        calls.append((cmd, cwd, kwargs))

        class _Result:
            returncode = 0
            stdout = "pip 26.1.1"
            stderr = ""

        return _Result()

    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)
    monkeypatch.setattr(dev.platform, "system", lambda: "Linux")
    monkeypatch.setattr(dev.subprocess, "run", _fake_run)

    assert dev.bootstrap() == 0
    assert all(command[:3] != [dev.sys.executable, "-m", "venv"] for command, _cwd, _kwargs in calls)
    assert calls[-1][0] == [
        str(tmp_path / ".venv" / "bin" / "python"),
        "-m",
        "pip",
        "install",
        "-r",
        str(tmp_path / "requirements-dev-linux.txt"),
    ]


def test_bootstrap_recreates_incompatible_existing_venv(tmp_path, monkeypatch):
    dev = _load_dev_module()
    (tmp_path / "requirements-dev-linux.txt").write_text("pytest==8.4.2\n", encoding="utf-8")
    (tmp_path / ".venv" / "Scripts").mkdir(parents=True)

    calls = []
    removed = []

    def _fake_run(cmd, check, cwd, **kwargs):
        calls.append((cmd, cwd, kwargs))

        class _Result:
            returncode = 0
            stdout = "pip 26.1.1"
            stderr = ""

        return _Result()

    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)
    monkeypatch.setattr(dev.platform, "system", lambda: "Linux")
    monkeypatch.setattr(dev.subprocess, "run", _fake_run)
    real_rmtree = dev.shutil.rmtree

    def _recording_rmtree(path):
        removed.append(Path(path))
        real_rmtree(path)

    monkeypatch.setattr(dev.shutil, "rmtree", _recording_rmtree)

    assert dev.bootstrap() == 0
    assert removed == [tmp_path / ".venv"]
    assert any(command[:3] == [dev.sys.executable, "-m", "venv"] for command, _cwd, _kwargs in calls)


def test_bootstrap_recreates_venv_when_python_minor_changes(tmp_path, monkeypatch):
    dev = _load_dev_module()
    (tmp_path / "requirements-dev-windows.txt").write_text("pytest==8.4.2\n", encoding="utf-8")
    venv_dir = tmp_path / ".venv"
    venv_dir.mkdir(parents=True)
    (venv_dir / "Scripts").mkdir()
    (venv_dir / "Scripts" / "python.exe").write_text("", encoding="utf-8")
    (venv_dir / "pyvenv.cfg").write_text("version = 3.12.9\n", encoding="utf-8")

    calls = []
    removed = []

    def _fake_run(cmd, check, cwd, **kwargs):
        calls.append((cmd, cwd, kwargs))

        class _Result:
            returncode = 0
            stdout = "pip 26.1.1"
            stderr = ""

        return _Result()

    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)
    monkeypatch.setattr(dev.platform, "system", lambda: "Windows")
    monkeypatch.setattr(dev.sys, "version_info", (3, 14, 4, "final", 0))
    monkeypatch.setattr(dev.subprocess, "run", _fake_run)
    real_rmtree = dev.shutil.rmtree

    def _recording_rmtree(path):
        removed.append(Path(path))
        real_rmtree(path)

    monkeypatch.setattr(dev.shutil, "rmtree", _recording_rmtree)

    assert dev.bootstrap() == 0
    assert removed == [tmp_path / ".venv"]
    assert any(command[:3] == [dev.sys.executable, "-m", "venv"] for command, _cwd, _kwargs in calls)


def test_lock_check_fails_when_generated_lock_missing(tmp_path, monkeypatch):
    dev = _load_dev_module()
    (tmp_path / "pyproject.toml").write_text('[project]\ndependencies = ["click>=8"]\n', encoding="utf-8")
    (tmp_path / "requirements.in").write_text(
        "# Generated from pyproject.toml [project.dependencies] by scripts/dev.py lock. Do not edit.\nclick>=8\n",
        encoding="utf-8",
    )
    (tmp_path / "requirements-dev.in").write_text("-r requirements.in\npytest>=8\n", encoding="utf-8")
    (tmp_path / "requirements-windows.txt").write_text("click==8.3.3\n", encoding="utf-8")

    def _fake_compile_lock(source_file, output_file, root):
        output_file.write_text((tmp_path / "requirements-windows.txt").read_text(encoding="utf-8"), encoding="utf-8")

    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)
    monkeypatch.setattr(dev.platform, "system", lambda: "Windows")
    monkeypatch.setattr(dev.sys, "version_info", (3, 12, 9, "final", 0))
    monkeypatch.setattr(dev, "compile_lock", _fake_compile_lock)

    with pytest.raises(SystemExit, match=r"Missing committed lock file: requirements-dev-windows\.txt"):
        dev.lock(check=True)


def test_lock_check_uses_platform_specific_targets():
    dev = _load_dev_module()

    assert dev.select_lock_targets("Windows") == [
        ("requirements.in", "requirements-windows.txt"),
        ("requirements-dev.in", "requirements-dev-windows.txt"),
    ]
    assert dev.select_lock_targets("Linux") == [
        ("requirements.in", "requirements-linux.txt"),
        ("requirements-dev.in", "requirements-dev-linux.txt"),
    ]


def test_normalize_lock_text_ignores_python_version_header():
    dev = _load_dev_module()
    py312_lock = "#\n# This file is autogenerated by pip-compile with Python 3.12\n#\npackage==1.0\n"
    py314_lock = "#\n# This file is autogenerated by pip-compile with Python 3.14\n#\npackage==1.0\n"

    assert dev.normalize_lock_text(py312_lock) == "package==1.0"
    assert dev.normalize_lock_text(py314_lock) == "package==1.0"


def test_lock_check_skips_non_canonical_python(tmp_path, monkeypatch, capsys):
    dev = _load_dev_module()
    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)
    monkeypatch.setattr(dev.platform, "system", lambda: "Windows")
    monkeypatch.setattr(dev.sys, "version_info", (3, 14, 4, "final", 0))

    assert dev.lock(check=True) == 0
    assert "canonical lock runtime is Python 3.12" in capsys.readouterr().out


def test_lock_regeneration_rejects_non_canonical_python(tmp_path, monkeypatch):
    dev = _load_dev_module()
    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)
    monkeypatch.setattr(dev.platform, "system", lambda: "Windows")
    monkeypatch.setattr(dev.sys, "version_info", (3, 14, 4, "final", 0))

    with pytest.raises(SystemExit, match=r"regenerate committed lock files with Python 3\.12"):
        dev.lock(check=False)


def test_lock_check_copies_existing_outputs_before_compile(tmp_path, monkeypatch):
    dev = _load_dev_module()
    (tmp_path / "pyproject.toml").write_text('[project]\ndependencies = ["click>=8"]\n', encoding="utf-8")
    (tmp_path / "requirements.in").write_text(
        "# Generated from pyproject.toml [project.dependencies] by scripts/dev.py lock. Do not edit.\nclick>=8\n",
        encoding="utf-8",
    )
    (tmp_path / "requirements-dev.in").write_text("-r requirements.in\npytest>=8\n", encoding="utf-8")
    (tmp_path / "requirements-windows.txt").write_text("click==8.3.3\n", encoding="utf-8")
    (tmp_path / "requirements-dev-windows.txt").write_text("pytest==8.4.2\n", encoding="utf-8")

    observed = {}

    def _fake_compile_lock(source_file, output_file, root):
        observed[output_file.name] = output_file.exists()

    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)
    monkeypatch.setattr(dev.platform, "system", lambda: "Windows")
    monkeypatch.setattr(dev.sys, "version_info", (3, 12, 9, "final", 0))
    monkeypatch.setattr(dev, "compile_lock", _fake_compile_lock)

    dev.lock(check=True)

    assert observed == {
        "requirements-windows.txt": True,
        "requirements-dev-windows.txt": True,
    }


def test_verify_runs_expected_commands_in_order(tmp_path, monkeypatch):
    dev = _load_dev_module()
    venv_python = tmp_path / ".venv" / "Scripts" / "python.exe"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("", encoding="utf-8")

    calls = []

    def _fake_run(cmd, check, cwd, **kwargs):
        calls.append((cmd, cwd, kwargs))

        class _Result:
            returncode = 0

        return _Result()

    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)
    monkeypatch.setattr(dev.platform, "system", lambda: "Windows")
    monkeypatch.setattr(dev.subprocess, "run", _fake_run)

    assert dev.verify() == 0
    assert [command for command, _cwd, _kwargs in calls] == [
        [str(tmp_path / ".venv" / "Scripts" / "python.exe"), "-m", "pytest", "-q"],
        [
            str(tmp_path / ".venv" / "Scripts" / "python.exe"),
            "-c",
            "import llm_model_explorer.main, llm_model_explorer.app; print('import-ok')",
        ],
        [str(tmp_path / ".venv" / "Scripts" / "python.exe"), "-m", "ruff", "check", "."],
    ]


def test_verify_reports_failed_step(tmp_path, monkeypatch):
    dev = _load_dev_module()
    venv_python = tmp_path / ".venv" / "Scripts" / "python.exe"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("", encoding="utf-8")

    def _fake_run(cmd, check, cwd, **kwargs):
        raise subprocess.CalledProcessError(returncode=1, cmd=cmd)

    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)
    monkeypatch.setattr(dev.platform, "system", lambda: "Windows")
    monkeypatch.setattr(dev.subprocess, "run", _fake_run)

    with pytest.raises(SystemExit, match=r"\[verify\] pytest failed"):
        dev.verify()


def test_smoke_runs_cli_system_check(tmp_path, monkeypatch):
    dev = _load_dev_module()
    venv_python = tmp_path / ".venv" / "Scripts" / "python.exe"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("", encoding="utf-8")

    calls = []

    def _fake_run(cmd, check, cwd, **kwargs):
        calls.append((cmd, cwd, kwargs))

        class _Result:
            returncode = 0

        return _Result()

    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)
    monkeypatch.setattr(dev.platform, "system", lambda: "Windows")
    monkeypatch.setattr(dev.subprocess, "run", _fake_run)

    assert dev.smoke() == 0
    assert calls[0][0] == [str(venv_python), "-m", "llm_model_explorer.cli", "system"]
    assert calls[0][2]["timeout"] == 10


def test_smoke_runs_api_health_check(tmp_path, monkeypatch):
    dev = _load_dev_module()
    venv_python = tmp_path / ".venv" / "Scripts" / "python.exe"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("", encoding="utf-8")

    calls = []

    def _fake_run(cmd, check, cwd, **kwargs):
        calls.append((cmd, cwd, kwargs))

        class _Result:
            returncode = 0

        return _Result()

    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)
    monkeypatch.setattr(dev.platform, "system", lambda: "Windows")
    monkeypatch.setattr(dev.subprocess, "run", _fake_run)

    assert dev.smoke() == 0
    assert calls[1][0] == [str(venv_python), "-m", "llm_model_explorer.api_server"]
    assert calls[1][2]["timeout"] == 15
    assert calls[1][2]["env"]["AIMODEL_SMOKE"] == "1"


def test_smoke_runs_tui_smoke_check(tmp_path, monkeypatch):
    dev = _load_dev_module()
    venv_python = tmp_path / ".venv" / "Scripts" / "python.exe"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("", encoding="utf-8")

    calls = []

    def _fake_run(cmd, check, cwd, **kwargs):
        calls.append((cmd, cwd, kwargs))

        class _Result:
            returncode = 0

        return _Result()

    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)
    monkeypatch.setattr(dev.platform, "system", lambda: "Windows")
    monkeypatch.setattr(dev.subprocess, "run", _fake_run)

    assert dev.smoke() == 0
    assert calls[2][0] == [str(venv_python), "-m", "llm_model_explorer.main"]
    assert calls[2][2]["timeout"] == 45
    assert calls[2][2]["env"]["AIMODEL_SMOKE"] == "1"


def test_smoke_runs_inprocess_download_manager_check(tmp_path, monkeypatch):
    dev = _load_dev_module()
    venv_python = tmp_path / ".venv" / "Scripts" / "python.exe"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("", encoding="utf-8")
    calls = []

    def fake_run(command, check, cwd, **kwargs):
        calls.append((command, cwd, kwargs))

    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)
    monkeypatch.setattr(dev.platform, "system", lambda: "Windows")
    monkeypatch.setattr(dev.subprocess, "run", fake_run)

    assert dev.smoke() == 0
    assert calls[3][0] == [str(venv_python), "-m", "llm_model_explorer.downloads.manager"]
    assert calls[3][1] == tmp_path
    assert calls[3][2]["timeout"] == 15
    assert calls[3][2]["env"]["AIMODEL_SMOKE"] == "1"


def test_live_runs_pytest_then_release_preflight(tmp_path, monkeypatch):
    dev = _load_dev_module()
    venv_python = tmp_path / ".venv" / "Scripts" / "python.exe"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("", encoding="utf-8")

    calls = []

    def _fake_run(cmd, check, cwd, **kwargs):
        calls.append((cmd, cwd, kwargs))

        class _Result:
            returncode = 0

        return _Result()

    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)
    monkeypatch.setattr(dev.platform, "system", lambda: "Windows")
    monkeypatch.setattr(dev.subprocess, "run", _fake_run)

    assert dev.live() == 0
    assert [command for command, _cwd, _kwargs in calls] == [
        [str(venv_python), "-m", "pytest", "-q", "--run-live"],
        [str(venv_python), "-m", "scripts.release_check"],
    ]
    assert calls[0][2]["timeout"] == 720
    assert calls[1][2]["timeout"] == 120


def test_live_fails_when_venv_missing(tmp_path, monkeypatch):
    dev = _load_dev_module()
    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)

    with pytest.raises(SystemExit, match=r"\[live\] missing virtualenv"):
        dev.live()


def test_live_reports_timeout_for_pytest(tmp_path, monkeypatch):
    dev = _load_dev_module()
    venv_python = tmp_path / ".venv" / "Scripts" / "python.exe"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("", encoding="utf-8")

    def _fake_run(cmd, check, cwd, **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 0))

    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)
    monkeypatch.setattr(dev.platform, "system", lambda: "Windows")
    monkeypatch.setattr(dev.subprocess, "run", _fake_run)

    with pytest.raises(SystemExit, match=r"\[live\] pytest timed out"):
        dev.live()


def test_live_reports_failed_release_preflight(tmp_path, monkeypatch):
    dev = _load_dev_module()
    venv_python = tmp_path / ".venv" / "Scripts" / "python.exe"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("", encoding="utf-8")

    def _fake_run(cmd, check, cwd, **kwargs):
        raise subprocess.CalledProcessError(returncode=2, cmd=cmd)

    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)
    monkeypatch.setattr(dev.platform, "system", lambda: "Windows")
    monkeypatch.setattr(dev.subprocess, "run", _fake_run)

    with pytest.raises(SystemExit, match=r"\[live\] pytest failed"):
        dev.live()


def test_live_subcommand_is_registered():
    dev = _load_dev_module()
    parser = dev.build_parser()
    args = parser.parse_args(["live"])
    assert args.command == "live"


def test_generated_runtime_requirements_come_from_pyproject(tmp_path):
    dev = _load_dev_module()
    (tmp_path / "pyproject.toml").write_text(
        '[project]\ndependencies = ["click>=8", "filelock>=4.3,<5.0; python_version >= \'3.11\'"]\n',
        encoding="utf-8",
    )
    target = tmp_path / "requirements" / "requirements.in"
    target.parent.mkdir()
    dev._write_generated_runtime_requirements(tmp_path, target)
    lines = [
        line
        for line in target.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    assert lines == ["click>=8", "filelock>=4.3,<5.0; python_version >= '3.11'"]
