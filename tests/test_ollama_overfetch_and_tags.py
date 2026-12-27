"""Regression tests for Ollama detail over-fetching and /api/tags parsing."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

_FIXTURE_DIR = Path(__file__).parent / "fixtures" / "ollama"


class _FakeResponse:
    def __init__(self, status_code=200, text="", payload=None):
        self.status_code = status_code
        self.text = text
        self.headers = {}
        self._payload = payload

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def _specs():
    return {
        "vram_total": 24,
        "vram_free": 20,
        "ram_total": 32,
        "ram_free": 28,
        "gpu_name": "RTX 4090",
        "has_gpu": True,
    }


@patch("llm_model_explorer.providers.ollama_provider.get_session")
@patch("llm_model_explorer.providers.ollama_provider.get_ollama_model_metadata", return_value=None)
def test_search_fetches_details_only_for_returned_page(mock_meta, mock_session):
    html = (_FIXTURE_DIR / "search_results.html").read_text(encoding="utf-8")
    mock_session.return_value.get.return_value = _FakeResponse(text=html)
    from llm_model_explorer.providers.ollama_provider import search_ollama_models

    results, errors, has_more = search_ollama_models("*", _specs(), [], page=0, page_size=2)

    assert errors == []
    assert has_more is False
    assert len(results) == 2
    assert mock_meta.call_count == 2


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"models": [{"name": "Llama3:8b"}, {"name": "qwen2"}]}, ["llama3", "qwen2"]),
        ({"models": [{"name": "ok"}, {"model": "no-name"}, "junk", {"name": 5}]}, ["ok"]),
        ({"models": None}, []),
        ({"models": "llama3"}, []),
        (["llama3"], []),
        (None, []),
    ],
)
def test_installed_model_names_tolerates_unexpected_shapes(payload, expected):
    from llm_model_explorer.providers.ollama_provider import _installed_model_names

    assert _installed_model_names(payload) == expected


@patch("llm_model_explorer.providers.ollama_provider.create_session")
def test_get_installed_models_returns_empty_list_for_malformed_json(mock_create):
    session = MagicMock()
    session.get.return_value = _FakeResponse(payload={"models": [{"unexpected": True}]})
    mock_create.return_value.__enter__.return_value = session
    from llm_model_explorer.providers.ollama_provider import get_installed_ollama_models

    assert get_installed_ollama_models() == []
