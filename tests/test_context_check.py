"""``scripts/dev.py context-check`` dead-path gate and staleness warnings (#218)."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest


def _load_dev_module():
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "dev.py"
    spec = importlib.util.spec_from_file_location("dev_script_check", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_tree(root: Path, agents_body: str) -> None:
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "dev.py").write_text("# dummy\n", encoding="utf-8")
    (root / "core").mkdir()
    (root / "core" / "scoring.py").write_text("# dummy\n", encoding="utf-8")
    (root / "AGENTS.md").write_text(agents_body, encoding="utf-8")
    (root / "README.md").write_text("See `models` directory.\n", encoding="utf-8")
    archive = root / ".planning" / "archive"
    archive.mkdir(parents=True)
    (archive / "old.md").write_text("Historical `totally/dead.py` reference.\n", encoding="utf-8")


CLEAN_AGENTS = "Run `scripts/dev.py` and `core/scoring.fit`; see `1.0.1` and `try/finally`.\n"
DEAD_AGENTS = CLEAN_AGENTS + "Also see `missing/deep.py` and `nope.py`.\n"


def test_context_check_passes_clean_tree(tmp_path, monkeypatch, capsys):
    dev = _load_dev_module()
    _write_tree(tmp_path, CLEAN_AGENTS)
    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)

    assert dev.main(["context-check"]) == 0
    out = capsys.readouterr().out
    assert "[context-check] ok" in out
    assert "totally/dead.py" not in out  # archive is excluded


def test_context_check_fails_on_dead_paths(tmp_path, monkeypatch, capsys):
    dev = _load_dev_module()
    _write_tree(tmp_path, DEAD_AGENTS)
    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)

    assert dev.main(["context-check"]) == 1
    out = capsys.readouterr().out
    assert "DEAD AGENTS.md: missing/deep.py" in out
    assert "DEAD AGENTS.md: nope.py" in out


def test_context_token_classifier(tmp_path):
    dev = _load_dev_module()
    (tmp_path / "core").mkdir()
    (tmp_path / "core" / "scoring.py").write_text("", encoding="utf-8")
    basenames, dirnames = {"scoring.py", "dev.py"}, {"core", "scripts"}

    assert dev._context_token_is_dead("core/scoring.fit", tmp_path, basenames, dirnames) is False
    assert dev._context_token_is_dead("core/missing.py", tmp_path, basenames, dirnames) is True
    assert dev._context_token_is_dead("dev.py", tmp_path, basenames, dirnames) is False
    assert dev._context_token_is_dead("ghost.py", tmp_path, basenames, dirnames) is True
    assert dev._context_token_is_dead("scripts/", tmp_path, basenames, dirnames) is False
    assert dev._context_token_is_dead("nowhere/", tmp_path, basenames, dirnames) is True
    for skipped in ("1.0.1", "vX.Y.Z", "try/finally", "/api/v1/models", ">=3.10,<3.15", "a b.py"):
        assert dev._context_token_is_dead(skipped, tmp_path, basenames, dirnames) is False, skipped


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_context_check_warns_when_generated_file_is_stale(tmp_path, monkeypatch, capsys):
    dev = _load_dev_module()

    def git(*args):
        subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *args],
                       cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    context_dir = tmp_path / ".planning" / "codebase"
    context_dir.mkdir(parents=True)
    (tmp_path / "core").mkdir()
    (tmp_path / "AGENTS.md").write_text("No references.\n", encoding="utf-8")
    (tmp_path / "core" / "x.py").write_text("v1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "base")
    base_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, check=True, capture_output=True, text=True
    ).stdout.strip()
    (context_dir / "architecture.md").write_text(
        f"---\ngenerated: true\ngenerated_from: {base_sha}\nsources: [core/x.py]\n---\nbody\n",
        encoding="utf-8",
    )
    git("add", "-A")
    git("commit", "-qm", "add context file")
    (tmp_path / "core" / "x.py").write_text("v2\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "change core")

    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)
    monkeypatch.setattr(dev, "CONTEXT_STALE_COMMIT_THRESHOLD", 0)

    assert dev.main(["context-check"]) == 0
    out = capsys.readouterr().out
    assert "WARN .planning/codebase/architecture.md:" in out
    assert "commits behind generated_from in core" in out
