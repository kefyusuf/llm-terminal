"""``scripts/dev.py context-refresh`` prints the prompt and per-file drift."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _load_dev_module():
    module_path = Path(__file__).resolve().parents[1] / "scripts" / "dev.py"
    spec = importlib.util.spec_from_file_location("dev_script_context", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_tree(root: Path) -> Path:
    prompt = root / ".agents" / "prompts" / "refresh-context.md"
    prompt.parent.mkdir(parents=True)
    prompt.write_text("PROMPT-VERSION-1\n", encoding="utf-8")
    context_dir = root / ".planning" / "codebase"
    context_dir.mkdir(parents=True)
    (context_dir / "architecture.md").write_text(
        "---\ngenerated: true\ngenerated_from: deadbeefdeadbeefdeadbeefdeadbeefdeadbeef\n---\nbody\n",
        encoding="utf-8",
    )
    (context_dir / "plain.md").write_text("no front matter\n", encoding="utf-8")
    return prompt


def test_read_generated_from_parsing(tmp_path):
    dev = _load_dev_module()
    target = tmp_path / "x.md"
    target.write_text(
        "---\ngenerated: true\ngenerated_from: abc123\n---\nbody\n", encoding="utf-8"
    )
    assert dev._read_generated_from(target) == "abc123"
    target.write_text("no front matter\n", encoding="utf-8")
    assert dev._read_generated_from(target) is None


def test_context_refresh_prints_prompt_and_drift(tmp_path, monkeypatch, capsys):
    dev = _load_dev_module()
    _write_tree(tmp_path)
    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)

    assert dev.main(["context-refresh"]) == 0

    out = capsys.readouterr().out
    assert "PROMPT-VERSION-1" in out
    assert "architecture.md: generated_from deadbeefdead" in out
    assert "plain.md: no generated_from front matter" in out


def test_context_refresh_missing_prompt_fails(tmp_path, monkeypatch):
    dev = _load_dev_module()
    monkeypatch.setattr(dev, "project_root", lambda: tmp_path)

    with pytest.raises(SystemExit, match="missing prompt file"):
        dev.context_refresh()
