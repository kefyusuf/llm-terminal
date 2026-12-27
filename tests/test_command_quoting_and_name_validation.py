"""Shell quoting, Ollama name validation and query encoding (issue #187)."""

from __future__ import annotations

import shlex
from unittest.mock import MagicMock, patch

import pytest

from llm_model_explorer.downloads.download_lifecycle import (
    is_valid_ollama_model_name,
    ollama_run_command,
)


@pytest.mark.parametrize(
    "name",
    ["llama3", "qwen2.5-coder", "qwen2.5-coder:7b", "user/model:latest", "Phi-3_mini"],
)
def test_valid_ollama_names(name):
    assert is_valid_ollama_model_name(name)


@pytest.mark.parametrize(
    "name",
    ["", "-rf", "--help", "a b", "a;rm -rf ~", "a/b/c", "../x", "a:", ":tag", "a\nb", "$(id)", None, 3],
)
def test_invalid_ollama_names(name):
    assert not is_valid_ollama_model_name(name)


def test_ollama_run_command_quotes_unusual_names():
    assert ollama_run_command("llama3") == "ollama run llama3"
    hostile = "x; rm -rf ~"
    assert shlex.split(ollama_run_command(hostile)) == ["ollama", "run", hostile]


def _model(**plan):
    return {
        "source": "Hugging Face",
        "id": "owner/repo",
        "target_file": "model.gguf",
        "download_plan": plan,
    }


def test_powershell_doubles_typographic_single_quotes():
    from llm_model_explorer.downloads.preflight import hf_download_command

    command = hf_download_command(_model(model_directory="C:/models/it\u2019s"), powershell=True)
    assert "'C:/models/it\u2019\u2019s'" in command


@pytest.mark.parametrize("powershell", [True, False])
def test_download_command_rejects_control_characters(powershell):
    from llm_model_explorer.downloads.preflight import hf_download_command

    with pytest.raises(ValueError, match="control characters"):
        hf_download_command(_model(model_directory="/models/a\nrm -rf ~"), powershell=powershell)


@patch("llm_model_explorer.providers.ollama_provider.get_session")
@patch("llm_model_explorer.providers.ollama_provider.get_ollama_model_metadata", return_value=None)
def test_search_query_is_url_encoded_and_bad_links_skipped(_meta, mock_session):
    response = MagicMock(status_code=200, headers={})
    response.text = (
        '<a href="/library/llama3">llama3</a>'
        '<a href="/library/evil name">x</a>'
        '<a href="/library/-flag">y</a>'
    )
    mock_session.return_value.get.return_value = response
    from llm_model_explorer.providers.ollama_provider import search_ollama_models

    results, _errors, _ = search_ollama_models(
        "a&b c#d", {"has_gpu": False, "ram_total": 16, "ram_free": 16}, [], page_size=10
    )

    url = mock_session.return_value.get.call_args.args[0]
    assert url == "https://ollama.com/search?q=a%26b+c%23d"
    assert [r["name"] for r in results] == ["llama3"]
