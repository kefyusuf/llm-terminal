"""CLI options, exit codes and stdout hygiene (issue #190)."""

from __future__ import annotations

import json

from click.testing import CliRunner

import llm_model_explorer.providers.hf_provider as hf_provider
import llm_model_explorer.providers.ollama_provider as ollama_provider
from llm_model_explorer import cli as cli_module


class _StubMonitor:
    def get_specs(self) -> dict:
        return {"has_gpu": False, "ram_total": 16.0, "ram_free": 16.0}


def _patch(monkeypatch, *, ollama, hf):
    monkeypatch.setattr(cli_module, "HardwareMonitor", _StubMonitor)
    monkeypatch.setattr(ollama_provider, "get_installed_ollama_models", lambda: [])
    monkeypatch.setattr(ollama_provider, "search_ollama_models", lambda *a, **k: (*ollama, False))
    monkeypatch.setattr(hf_provider, "search_hf_models", lambda *a, **k: hf)


_ROW = {"name": "m", "source": "Hugging Face", "use_case_key": "general", "fit": "Perfect"}


def test_help_accepts_short_flag():
    result = CliRunner().invoke(cli_module.cli, ["-h"])
    assert result.exit_code == 0
    assert "Usage:" in result.output


def test_version_option_reports_package_version():
    result = CliRunner().invoke(cli_module.cli, ["--version"])
    assert result.exit_code == 0
    assert cli_module.get_version() in result.output


def test_limit_must_be_positive(monkeypatch):
    _patch(monkeypatch, ollama=([], []), hf=([], []))
    for command in (["search", "x", "--limit", "0"], ["fit", "-n", "0"], ["recommend", "-n", "-1"]):
        result = CliRunner().invoke(cli_module.cli, command)
        assert result.exit_code == 2, command


def test_search_exits_nonzero_when_every_provider_fails(monkeypatch):
    _patch(monkeypatch, ollama=([], ["ollama down"]), hf=([], ["hf down"]))
    result = CliRunner().invoke(cli_module.cli, ["search", "x", "--json"])
    assert result.exit_code == 1
    assert json.loads(result.stdout)["errors"] == ["ollama down", "hf down"]


def test_search_partial_failure_keeps_exit_zero(monkeypatch):
    _patch(monkeypatch, ollama=([], ["ollama down"]), hf=([dict(_ROW)], []))
    result = CliRunner().invoke(cli_module.cli, ["search", "x", "--json"])
    assert result.exit_code == 0, result.output


def test_empty_results_without_errors_keep_exit_zero(monkeypatch):
    _patch(monkeypatch, ollama=([], []), hf=([], []))
    result = CliRunner().invoke(cli_module.cli, ["recommend", "--json"])
    assert result.exit_code == 0
    assert json.loads(result.stdout) == []


def test_recommend_json_stdout_is_only_json(monkeypatch):
    _patch(monkeypatch, ollama=([], []), hf=([dict(_ROW)], []))
    result = CliRunner().invoke(cli_module.cli, ["recommend", "--json"])
    assert result.exit_code == 0
    assert result.stdout.strip().startswith("[")
    assert json.loads(result.stdout)[0]["name"] == "m"


def test_spinner_console_writes_to_stderr():
    assert cli_module.status_console.stderr is True
