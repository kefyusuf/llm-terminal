"""setup_logging wiring: parents=True log dir and secret redaction (#194)."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from llm_model_explorer import config
from llm_model_explorer.core.logging_ import _redact, setup_logging
from llm_model_explorer.downloads.download_lifecycle import remove_ollama_model


def test_redact_removes_configured_token_and_credential_patterns(monkeypatch):
    monkeypatch.setattr(config.settings, "hf_token", "hf_secret123")
    message = (
        "token hf_secret123 bearer abc.def api_key=xyz "
        "GET http://user:pass@localhost:1234/v1 token: hunter2"
    )
    redacted = _redact(message)
    for secret in ("hf_secret123", "abc.def", "xyz", "user:pass", "hunter2"):
        assert secret not in redacted
    assert "<redacted>" in redacted


def test_setup_logging_creates_nested_log_directory(tmp_path, monkeypatch):
    from loguru import logger

    monkeypatch.setattr(
        config.settings, "cache_db_path", tmp_path / "deep" / "nested" / "cache.db"
    )
    try:
        setup_logging()
        assert (tmp_path / "deep" / "nested" / "logs").is_dir()
    finally:
        logger.remove()
        logger.add(sys.stderr, level="DEBUG")


def test_api_log_message_emits_through_logger(monkeypatch):
    from llm_model_explorer import api_server

    captured: list[tuple] = []
    monkeypatch.setattr(
        api_server, "logger", SimpleNamespace(debug=lambda *a: captured.append(a))
    )

    handler = object.__new__(api_server.ModelAPIHandler)
    handler.command = "GET"
    handler.path = "/api/v1/models"
    handler.log_message("code=%s", 200)

    assert captured == [("http {} {} -> {}", "GET", "/api/v1/models", "code=200")]


def test_remove_ollama_model_success_and_fallback():
    with patch("subprocess.run", return_value=MagicMock(returncode=0, stderr="")) as run:
        assert remove_ollama_model("llama3") == "Deleted model data: llama3"
        assert run.call_args.args[0] == ["ollama", "rm", "llama3"]

    results = [MagicMock(returncode=1, stderr="no"), MagicMock(returncode=0, stderr="")]
    with patch("subprocess.run", side_effect=results) as run:
        assert remove_ollama_model("qwen:7b") == "Deleted model data: qwen:7b:latest"
        assert run.call_args_list[1].args[0] == ["ollama", "rm", "qwen:latest"]


def test_remove_ollama_model_failure_and_timeout():
    import subprocess

    failed = [MagicMock(returncode=1, stderr="first"), MagicMock(returncode=1, stderr="missing")]
    with patch("subprocess.run", side_effect=failed):
        assert remove_ollama_model("llama3") == "Could not delete model data: missing"

    with patch("subprocess.run", side_effect=subprocess.TimeoutExpired(["ollama"], 10)):
        assert remove_ollama_model("llama3") == "Timeout deleting model data: llama3"
