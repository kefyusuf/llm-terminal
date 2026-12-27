"""Helpers for provider-aware search and pagination orchestration."""

from __future__ import annotations

from collections.abc import Sequence

from llm_model_explorer.providers.capabilities import (
    get_all_provider_capabilities,
    get_provider_capabilities,
)

_PROVIDER_CAPABILITIES = get_all_provider_capabilities()
_TUI_PROVIDER_ORDER = ("ollama", "huggingface", "lmstudio", "docker", "mlx")
ALL_PROVIDER_SLUGS = [slug for slug in _TUI_PROVIDER_ORDER if slug in _PROVIDER_CAPABILITIES]
_FILTER_TO_SLUGS: dict[str, list[str]] = {
    _PROVIDER_CAPABILITIES[slug].display_name: [slug] for slug in ALL_PROVIDER_SLUGS
}
_FILTER_TO_SLUGS["All"] = ALL_PROVIDER_SLUGS


def providers_from_filter(current_filter: str) -> list[str]:
    """Return provider slugs from UI filter label."""
    return _FILTER_TO_SLUGS.get(current_filter, ["ollama"])


def selection_supports_pagination(providers: Sequence[str]) -> bool:
    """Return whether a single-provider selection supports page navigation."""
    if len(providers) != 1:
        return False
    try:
        return get_provider_capabilities(providers[0]).paginated
    except KeyError:
        return False


def is_hf_provider_selection(providers: Sequence[str]) -> bool:
    """Return ``True`` when selection targets the currently paginated HF provider."""
    return selection_supports_pagination(providers) and list(providers) == ["huggingface"]


def is_multi_provider(providers: Sequence[str]) -> bool:
    """Return ``True`` when selection includes multiple providers."""
    return len(providers) > 1


def provider_display_name(providers: Sequence[str]) -> str:
    """Return user-facing provider name for status messages."""
    if len(providers) == 1:
        slug = providers[0]
        try:
            return get_provider_capabilities(slug).display_name
        except KeyError:
            return slug.title()
    return "All Providers"


def build_query_key(providers: Sequence[str], query: str, current_page: int) -> str:
    """Build cache key for search request."""
    normalized_query = query.lower()
    provider_key = "+".join(sorted(providers))
    if is_hf_provider_selection(providers):
        return f"hf:{normalized_query}:page{current_page}"
    if len(providers) == 1:
        return f"{providers[0]}:{normalized_query}"
    return f"{provider_key}:{normalized_query}:page{current_page}"


def cache_hit_suffix(providers: Sequence[str], current_page: int) -> str:
    """Return status suffix for cached search hits."""
    if is_hf_provider_selection(providers):
        return f" (cached page {current_page + 1})"
    return " (cached)"


def validate_page_request(page_num: int, max_pages: int) -> tuple[bool, str | None]:
    """Validate requested page index against bounds."""
    if page_num < 0:
        return False, None
    if page_num >= max_pages:
        return False, f"Reached page limit ({max_pages})."
    return True, None


def has_more_pages_for_results(
    providers: Sequence[str], provider_has_more_pages: bool
) -> bool:
    """Gate a provider-reported continuation flag through pagination capabilities."""
    return selection_supports_pagination(providers) and provider_has_more_pages


def provider_result_count(
    providers: Sequence[str], hf_result_count: int, ollama_result_count: int
) -> int:
    """Return result count for currently selected provider."""
    if "huggingface" in providers:
        return hf_result_count
    return ollama_result_count


def provider_search_status(
    providers: Sequence[str],
    result_count: int,
    has_more_pages: bool,
    current_page: int,
) -> str:
    """Build post-search status message for provider context."""
    if len(providers) > 1:
        return f"All: {result_count} results"
    if "ollama" in providers:
        return f"Ollama: {result_count} results (pagination not supported by Ollama.com)"
    if "lmstudio" in providers:
        return f"LM Studio: {result_count} results"
    if "docker" in providers:
        return f"Docker: {result_count} results"
    if "mlx" in providers:
        return f"MLX: {result_count} results"
    return f"HF: {result_count} results, has_more={has_more_pages}, page={current_page}"


def page_info_suffix(current_page: int) -> str:
    """Return optional page suffix for completion status."""
    if current_page > 0:
        return f" (Page {current_page + 1})"
    return ""
