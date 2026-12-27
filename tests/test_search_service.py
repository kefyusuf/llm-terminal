"""Shared search service: merge order, filters, sorting, diagnostics (#194)."""

from __future__ import annotations

import llm_model_explorer.providers.hf_provider as hf_provider
import llm_model_explorer.providers.ollama_provider as ollama_provider
from llm_model_explorer.core.errors import ProviderError
from llm_model_explorer.search.search_service import search_models, sort_results

SPECS = {"has_gpu": False, "ram_total": 16.0, "ram_free": 16.0, "vram_total": 0.0, "vram_free": 0.0}


def _row(name, **overrides):
    row = {
        "name": name,
        "source": "Ollama",
        "use_case_key": "general",
        "fit": "Perfect",
        "score_composite": 1,
        "score_speed": 1,
        "score_quality": 1,
    }
    row.update(overrides)
    return row


def test_sort_results_by_each_key():
    rows = [
        _row("b", score_composite=1, score_speed=9, score_quality=5),
        _row("a", score_composite=9, score_speed=1, score_quality=5),
    ]
    assert [r["name"] for r in sort_results(list(rows), "composite")] == ["a", "b"]
    assert [r["name"] for r in sort_results(list(rows), "speed")] == ["b", "a"]
    assert [r["name"] for r in sort_results(list(rows), "name")] == ["a", "b"]
    # Unknown sort keys keep the existing order (historical fall-through).
    assert [r["name"] for r in sort_results(list(rows), "bogus")] == ["b", "a"]


def test_search_models_merges_filters_and_sorts(monkeypatch):
    monkeypatch.setattr(ollama_provider, "get_installed_ollama_models", lambda: [])
    monkeypatch.setattr(
        ollama_provider,
        "search_ollama_models",
        lambda *a, **k: (
            [
                _row("keep", score_composite=5),
                _row("wrong-case", use_case_key="coding", score_composite=9),
                _row("nofit", fit="No Fit", score_composite=8),
            ],
            ["ollama warn"],
            False,
        ),
    )
    monkeypatch.setattr(
        hf_provider,
        "search_hf_models",
        lambda *a, **k: ([_row("hf", source="Hugging Face", score_composite=7)], []),
    )

    outcome = search_models(
        "q",
        SPECS,
        providers=("huggingface", "ollama"),
        limit=10,
        use_case="general",
        exclude_no_fit=True,
    )

    # Canonical provider order (ollama first) regardless of input order;
    # filters applied before sorting.
    assert [r["name"] for r in outcome.result.results] == ["hf", "keep"]
    assert outcome.result.errors == ["ollama warn"]
    assert [errs for _rows, errs in outcome.provider_outcomes] == [["ollama warn"], []]


def test_search_models_min_fit_and_structured_sink_forwarding(monkeypatch):
    forwarded: list[ProviderError] = []

    def ollama_search(*args, **kwargs):
        sink = kwargs.get("_structured_error_sink")
        assert sink is not None
        sink(ProviderError(provider="ollama", code="http_error", message="boom"))
        return ([_row("a", fit="Partial"), _row("b", fit="Perfect")], [], False)

    monkeypatch.setattr(ollama_provider, "get_installed_ollama_models", lambda: [])
    monkeypatch.setattr(ollama_provider, "search_ollama_models", ollama_search)

    outcome = search_models(
        "q",
        SPECS,
        providers=("ollama",),
        min_fit="perfect",
        structured_error_sink=forwarded.append,
    )

    assert [r["name"] for r in outcome.result.results] == ["b"]
    assert [e.message for e in forwarded] == ["boom"]
    assert [e.message for e in outcome.result.structured_errors] == ["boom"]
