"""Shared provider search service for the CLI and REST surfaces (#194).

The TUI uses `search.search_orchestrator.SearchOrchestrator` (concurrent
fan-out with progress streaming and cancellation). CLI commands and the
REST API previously each re-implemented provider dispatch, filtering, and
score sorting; they now delegate to `search_models` here so search
semantics (provider order, filters, sort keys, structured diagnostics)
live in exactly one place.

Provider free functions are called through their module attributes so
tests can keep patching `providers.hf_provider.search_hf_models` /
`providers.ollama_provider.search_ollama_models`.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_model_explorer import config
from llm_model_explorer.core.errors import ProviderError
from llm_model_explorer.providers.base import SearchResult

VALID_SORTS = ("composite", "speed", "quality", "name")
DEFAULT_PROVIDERS = ("ollama", "huggingface")


@dataclass
class ModelSearchOutcome:
    """Merged search result plus per-provider outcomes for exit-code logic."""

    result: SearchResult
    provider_outcomes: tuple[tuple[list[dict], list[str]], ...]


def sort_results(results: list[dict], sort_by: str = "composite") -> list[dict]:
    """Sort results in place by score field (or name); unknown keys keep order."""
    if sort_by == "composite":
        results.sort(key=lambda r: r.get("score_composite", 0), reverse=True)
    elif sort_by == "speed":
        results.sort(key=lambda r: r.get("score_speed", 0), reverse=True)
    elif sort_by == "quality":
        results.sort(key=lambda r: r.get("score_quality", 0), reverse=True)
    elif sort_by == "name":
        results.sort(key=lambda r: r.get("name", "").lower())
    return results


def search_models(
    query: str,
    specs: dict,
    *,
    providers: tuple[str, ...] = DEFAULT_PROVIDERS,
    limit: int = 20,
    sort_by: str = "composite",
    hf_token: str | None = None,
    use_case: str | None = None,
    min_fit: str | None = None,
    exclude_no_fit: bool = False,
    structured_error_sink=None,
    model_info_cache: dict | None = None,
    installed_ollama: list[str] | None = None,
) -> ModelSearchOutcome:
    """Search the selected providers, apply filters, and sort by score.

    Provider order is canonical (Ollama, then Hugging Face) regardless of
    the order in `providers`, matching the historical CLI/REST behavior.
    `use_case` matches `use_case_key` exactly; `min_fit` is a substring
    match on the fit label; both are inactive when None.
    """
    from llm_model_explorer.providers import hf_provider, ollama_provider

    results: list[dict] = []
    errors: list[str] = []
    structured_errors: list[ProviderError] = []
    outcomes: list[tuple[list[dict], list[str]]] = []

    def _sink(error: ProviderError) -> None:
        structured_errors.append(error)
        if structured_error_sink is not None:
            structured_error_sink(error)

    if "ollama" in providers:
        local = (
            installed_ollama
            if installed_ollama is not None
            else ollama_provider.get_installed_ollama_models()
        )
        ollama_results, ollama_errors, _ = ollama_provider.search_ollama_models(
            query,
            specs,
            local,
            page_size=limit,
            _structured_error_sink=_sink,
        )
        results.extend(ollama_results)
        errors.extend(ollama_errors)
        outcomes.append((ollama_results, ollama_errors))

    if "huggingface" in providers:
        hf_results, hf_errors = hf_provider.search_hf_models(
            query,
            specs,
            model_info_cache if model_info_cache is not None else {},
            limit=limit,
            hf_token=hf_token if hf_token is not None else config.resolved_hf_token(),
            _structured_error_sink=_sink,
        )
        results.extend(hf_results)
        errors.extend(hf_errors)
        outcomes.append((hf_results, hf_errors))

    if use_case is not None:
        results = [r for r in results if r.get("use_case_key") == use_case]
    if min_fit is not None:
        results = [r for r in results if min_fit in r.get("fit", "").lower()]
    if exclude_no_fit:
        results = [r for r in results if "no fit" not in r.get("fit", "").lower()]

    sort_results(results, sort_by)
    return ModelSearchOutcome(
        result=SearchResult(
            results=results,
            errors=errors,
            has_more_pages=False,
            structured_errors=structured_errors,
        ),
        provider_outcomes=tuple(outcomes),
    )
