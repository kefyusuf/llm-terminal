"""Endpoint base-URL validation and Ollama pull-name validation (#187)."""

from __future__ import annotations

import pytest

from llm_model_explorer.core.endpoint_url import validate_http_base_url


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("http://localhost:11434", "http://localhost:11434"),
        ("http://localhost:11434/", "http://localhost:11434"),
        ("  https://example.com:8443/prefix/  ", "https://example.com:8443/prefix"),
        ("http://127.0.0.1:11434", "http://127.0.0.1:11434"),
    ],
)
def test_validate_http_base_url_accepts_and_normalizes(value, expected):
    assert validate_http_base_url(value, name="test endpoint") == expected


@pytest.mark.parametrize(
    "value",
    [
        "ftp://localhost:11434",
        "localhost:11434",
        "http://",
        "http://user:secret@localhost:1234",
        "http://user@localhost:1234",
        "http://localhost:1234?token=secret",
        "http://localhost:1234/#frag",
        "http://localhost:notaport",
        "",
        None,
        123,
    ],
)
def test_validate_http_base_url_rejects(value):
    with pytest.raises(ValueError) as excinfo:
        validate_http_base_url(value, name="test endpoint")
    # Error text must never echo supplied credentials.
    assert "secret" not in str(excinfo.value)


def test_settings_validate_ollama_api_base():
    from pydantic import ValidationError

    from llm_model_explorer.config import Settings

    settings = Settings(_env_file=None, ollama_api_base="http://localhost:11434/")
    assert settings.ollama_api_base == "http://localhost:11434"

    with pytest.raises(ValidationError):
        Settings(_env_file=None, ollama_api_base="ftp://localhost:11434")


def test_lmstudio_provider_validates_host(monkeypatch):
    from llm_model_explorer.providers.lmstudio_provider import LMStudioProvider

    assert LMStudioProvider(host="http://localhost:1234/").host == "http://localhost:1234"
    with pytest.raises(ValueError):
        LMStudioProvider(host="http://user:secret@localhost:1234")
    monkeypatch.setenv("LMSTUDIO_HOST", "http://user:secret@localhost:1234")
    with pytest.raises(ValueError):
        LMStudioProvider()


def test_docker_provider_validates_host(monkeypatch):
    from llm_model_explorer.providers.docker_provider import DockerProvider

    monkeypatch.setenv("DOCKER_MODEL_RUNNER_HOST", "http://localhost:12434/")
    assert DockerProvider().host == "http://localhost:12434"
    monkeypatch.setenv("DOCKER_MODEL_RUNNER_HOST", "http://user:secret@localhost:12434")
    with pytest.raises(ValueError):
        DockerProvider()


def test_ollama_pull_command_validates_model_name():
    from llm_model_explorer.downloads.download_manager import build_download_command

    assert build_download_command({"source": "Ollama", "name": "qwen2.5-coder:7b"}) == [
        "ollama",
        "pull",
        "qwen2.5-coder:7b",
    ]
    for bad in ("--help", "-x", "a b", "a;rm -rf", "../etc/passwd", 123):
        with pytest.raises(ValueError):
            build_download_command({"source": "Ollama", "name": bad})


def test_ollama_detect_returns_false_for_invalid_configured_base(monkeypatch):
    from llm_model_explorer import config
    from llm_model_explorer.providers import ollama_provider

    monkeypatch.setattr(config.settings, "ollama_api_base", "ftp://localhost:11434")
    assert ollama_provider.OllamaProvider().detect() is False


def test_ollama_detail_url_is_quoted(monkeypatch):
    from typing import ClassVar

    from llm_model_explorer.providers import ollama_provider

    captured = {}

    class ResponseStub:
        status_code = 404
        headers: ClassVar[dict] = {}

    class SessionStub:
        def get(self, url, **kwargs):
            captured["url"] = url
            captured["kwargs"] = kwargs
            return ResponseStub()

    monkeypatch.setattr(ollama_provider.cache_db, "get_model_cache", lambda *a, **k: None)
    monkeypatch.setattr(ollama_provider, "get_session", lambda: SessionStub())

    result = ollama_provider.get_ollama_model_metadata("evil model?x=1#frag")
    assert result is None
    url = captured["url"]
    assert url.startswith("https://ollama.com/library/")
    assert "evil model" not in url and "?x=1" not in url and "#frag" not in url
    assert captured["kwargs"]["allow_redirects"] is False
    assert captured["kwargs"]["stream"] is True


def test_bounded_response_text_caps_iter_content(monkeypatch):
    from llm_model_explorer.providers import ollama_provider

    monkeypatch.setattr(ollama_provider, "_OLLAMA_HTML_MAX_BYTES", 5)

    class StreamingResponse:
        text = ""

        def iter_content(self, chunk_size=8192):
            yield b"abcdefghij"
            yield b"klmnop"

    assert ollama_provider._bounded_response_text(StreamingResponse()) == "abcde"


def test_bounded_response_text_falls_back_to_text_attribute(monkeypatch):
    from llm_model_explorer.providers import ollama_provider

    monkeypatch.setattr(ollama_provider, "_OLLAMA_HTML_MAX_BYTES", 3)

    class PlainResponse:
        text = "abcdef"

    assert ollama_provider._bounded_response_text(PlainResponse()) == "abc"
