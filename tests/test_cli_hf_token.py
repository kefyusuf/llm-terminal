"""Regression coverage for Hugging Face token propagation in shared searches."""

from types import SimpleNamespace

import llm_model_explorer.providers.hf_provider as hf_provider
from llm_model_explorer import config
from llm_model_explorer.search.search_service import search_models


def test_service_hf_search_passes_configured_token(monkeypatch):
    """Shared-service HF searches must use the resolved configured token."""
    captured = {}

    def fake_search(query, specs, model_info_cache, **kwargs):
        """Capture the arguments passed by the shared search service."""
        captured.update(
            {
                "query": query,
                "specs": specs,
                "model_info_cache": model_info_cache,
                **kwargs,
            }
        )
        return [], []

    monkeypatch.setattr(config, "settings", SimpleNamespace(hf_token="hf_cli_test"))
    monkeypatch.setattr(hf_provider, "search_hf_models", fake_search)

    outcome = search_models(
        "llama", {"ram_total": 16}, providers=("huggingface",), limit=7
    )

    assert outcome.result.results == []
    assert outcome.provider_outcomes == (([], []),)
    assert captured["query"] == "llama"
    assert captured["limit"] == 7
    assert captured["hf_token"] == "hf_cli_test"
