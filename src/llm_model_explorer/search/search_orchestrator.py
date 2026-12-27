"""Search orchestration: fan out to providers, fan in, surface cancel.

This module owns the "I asked N providers, joined their results, and
stopped early when cancelled" concern. The previous shape was a
143-line :meth:`AIModelViewer.run_search_worker` that combined:

- a Textual ``@work(thread=True)`` decorator
- a nested ``ThreadPoolExecutor`` for parallel provider fan-out
- 5 ``call_from_thread`` UI handoffs for progress
- cross-thread cancellation via ``self.active_search_id``
- direct reads of ``config.settings.ollama_search_limit`` and the
  resolved HF token (``config.resolved_hf_token()``)
- a 3-way result split (Ollama / HF / extra) merged at the end
- cache writeback and pagination state writes

This module moves all of that behind a :class:`SearchOrchestrator`
with a small callback-based interface. The Textual worker becomes
a 5-line shim that calls :meth:`SearchOrchestrator.search` and
applies the returned :class:`SearchOutcome` on the UI thread via
``call_from_thread``.

The orchestrator is pure-Python (no Textual imports); tests can
construct one with stub providers, a recording ``on_progress``
lambda, and a controllable ``cancel_check`` lambda, then assert on
``SearchOutcome`` fields. None of this was testable in the old
shape.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field

from llm_model_explorer.core.errors import ProviderError
from llm_model_explorer.providers import SearchResult, get_all_provider_classes
from llm_model_explorer.search.search_orchestration import has_more_pages_for_results


@dataclass
class SearchOutcome:
    """The full result of a single search invocation.

    Attributes:
        results: Concatenated result list (Ollama first, then HF,
            then the extras — same order as the pre-refactor code).
        errors: Concatenated error list, capped at the first two
            by the orchestrator for the status-bar message.
        has_more_pages: True if pagination should enable the
            "Next" button. Computed by
            :func:`search.search_orchestration.has_more_pages_for_results`.
        result_count: Number of merged results to report in the status
            message.
        providers: Echo of the providers list, for downstream
            status-message builders.
        cancelled: True if the search was cancelled before all
            providers returned. The orchestrator still returns a
            partial :class:`SearchOutcome`; the caller decides
            whether to apply it.
        structured_errors: Machine-readable provider diagnostics preserved
            from completed provider results. This field is additive; legacy
            UI callers may continue using :attr:`errors` only.
    """

    results: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    has_more_pages: bool = False
    result_count: int = 0
    providers: list[str] = field(default_factory=list)
    cancelled: bool = False
    structured_errors: list[ProviderError] = field(default_factory=list)


class SearchOrchestrator:
    """Coordinates a single multi-provider search.

    Constructor takes the things that vary across invocations as
    callbacks (``on_progress``, ``cancel_check``) and the things
    that are stable across invocations as plain values
    (``monitor``, ``hf_provider``, ``ollama_provider``). The
    orchestrator is stateless across calls; a single instance can
    service many searches in series.

    Args:
        monitor: Anything with a ``get_specs() -> dict`` method.
            Typically a :class:`core.hardware.HardwareMonitor`.
        hf_provider: A :class:`providers.hf_provider.HuggingFaceProvider`
            (or anything matching its duck-typed interface).
        ollama_provider: A :class:`providers.ollama_provider.OllamaProvider`.
        on_progress: ``Callable[[int, str], None]`` invoked from
            worker threads to push progress messages back to the
            UI. The first arg is the search_id; the second is a
            human-readable message. In a Textual context, callers
            should wrap this with ``call_from_thread`` if they
            want to update widgets.
        cancel_check: ``Callable[[], bool]`` polled before and
            between provider submissions. Returning True aborts
            the search and returns a partial :class:`SearchOutcome`
            with ``cancelled=True``.
    """

    def __init__(
        self,
        *,
        monitor,
        hf_provider,
        ollama_provider,
        on_progress: Callable[[int, str], None],
        cancel_check: Callable[[], bool],
        on_results: Callable[[int, list[dict]], None] | None = None,
    ) -> None:
        self.monitor = monitor
        self.hf_provider = hf_provider
        self.ollama_provider = ollama_provider
        self.on_progress = on_progress
        self.cancel_check = cancel_check
        self.on_results = on_results

    # -- provider tasks -------------------------------------------------

    def _search_ollama_task(
        self, search_id, query, specs, providers, page, page_size, ollama_page_size
    ) -> SearchResult:
        if self.cancel_check():
            return SearchResult.empty()
        self.on_progress(search_id, "Fetching Ollama data...")
        options = {}
        if self.on_results is not None and providers == ["ollama"]:
            def publish(results):
                if not self.cancel_check():
                    self.on_results(search_id, results)

            options["on_results"] = publish
        return self.ollama_provider.search_with_installed(
            query, specs, limit=ollama_page_size or page_size, page=page, **options
        )

    def _search_hf_task(self, search_id, query, specs, page, page_size, hf_token) -> SearchResult:
        if self.cancel_check():
            return SearchResult.empty()
        self.on_progress(search_id, "Fetching Hugging Face data...")
        return self.hf_provider.search(query, specs, limit=page_size, page=page, hf_token=hf_token)

    def _search_extra_task(self, slug, search_id, query, specs, page_size) -> SearchResult:
        if self.cancel_check():
            return SearchResult.empty()
        for provider_cls in get_all_provider_classes():
            if provider_cls.slug == slug:
                self.on_progress(search_id, f"Fetching {provider_cls.display_name} data...")
                instance = provider_cls()
                if instance.detect():
                    return instance.search(query, specs, limit=page_size)
                message = f"{slug} not reachable"
                return SearchResult(
                    errors=[message],
                    structured_errors=[self._structured_failure(slug, "unavailable", message)],
                )
        return SearchResult.empty()

    @staticmethod
    def _structured_failure(provider: str, code: str, message: str) -> ProviderError:
        """Build a conservative diagnostic for an orchestrator-owned failure."""
        return ProviderError(provider=provider, code=code, message=message, retryable=False)

    @staticmethod
    def _failure_message(label: str) -> str:
        return {
            "ollama": "Ollama search failed",
            "huggingface": "HuggingFace search failed",
        }.get(label, f"{label} search failed")

    @staticmethod
    def _merge_bucket(buckets: dict[str, SearchResult], label: str, result: SearchResult) -> None:
        """Merge one completed provider result into the accumulators.

        Ollama/HF buckets are replaced (single task each); extra providers
        extend one shared bucket in completion order.
        """
        if label in ("ollama", "huggingface"):
            buckets[label] = result
            return
        accumulated = buckets.setdefault("__extra__", SearchResult())
        accumulated.results.extend(result.results)
        accumulated.errors.extend(result.errors)
        accumulated.structured_errors.extend(result.structured_errors)

    def _collect_completed(self, done, futures, buckets, page_flags) -> None:
        """Merge every completed future into *buckets* (failures become diagnostics)."""
        for future in done:
            label = futures[future]
            try:
                result: SearchResult = future.result()
            except Exception:
                message = self._failure_message(label)
                failure = SearchResult(
                    errors=[message],
                    structured_errors=[
                        self._structured_failure(label, "provider_error", message)
                    ],
                )
                self._merge_bucket(buckets, label, failure)
                continue
            page_flags[label] = result.has_more_pages
            self._merge_bucket(buckets, label, result)

    @staticmethod
    def _build_outcome(buckets, providers, page_flags, *, cancelled) -> SearchOutcome:
        ollama = buckets.get("ollama", SearchResult.empty())
        hf = buckets.get("huggingface", SearchResult.empty())
        extra = buckets.get("__extra__", SearchResult.empty())
        results = ollama.results + hf.results + extra.results
        errors = ollama.errors + hf.errors + extra.errors
        structured_errors = (
            ollama.structured_errors + hf.structured_errors + extra.structured_errors
        )
        if cancelled:
            return SearchOutcome(
                results=results,
                errors=errors,
                result_count=len(results),
                providers=list(providers),
                cancelled=True,
                structured_errors=structured_errors,
            )
        provider_has_more_pages = (
            page_flags.get(providers[0], False) if len(providers) == 1 else False
        )
        return SearchOutcome(
            results=results,
            errors=errors,
            has_more_pages=has_more_pages_for_results(providers, provider_has_more_pages),
            result_count=len(results),
            providers=list(providers),
            structured_errors=structured_errors,
        )

    def search(
        self,
        *,
        search_id: int,
        query: str,
        providers: list[str],
        page: int,
        page_size: int,
        hf_token: str | None = None,
        ollama_page_size: int | None = None,
    ) -> SearchOutcome:
        """Run a single search across *providers* and return the outcome.

        ``ollama_page_size`` defaults to ``page_size`` when omitted.
        The orchestrator submits one task per provider to a small
        thread pool (4 workers, sufficient for the 5-provider fan-out).
        Provider futures are polled at a short interval so external
        cancellation is observed even while every provider is still
        running; once observed, the orchestrator returns without waiting
        for still-running provider workers to finish.
        """
        if self.cancel_check():
            return SearchOutcome(providers=list(providers), cancelled=True)

        specs = self.monitor.get_specs()
        buckets: dict[str, SearchResult] = {}
        provider_page_flags: dict[str, bool] = {}

        futures: dict = {}
        pool = ThreadPoolExecutor(max_workers=4)
        wait_for_workers = True
        try:
            if "ollama" in providers:
                futures[pool.submit(
                    self._search_ollama_task,
                    search_id,
                    query,
                    specs,
                    providers,
                    page,
                    page_size,
                    ollama_page_size,
                )] = "ollama"
            if "huggingface" in providers:
                futures[pool.submit(
                    self._search_hf_task, search_id, query, specs, page, page_size, hf_token
                )] = "huggingface"
            for provider_cls in get_all_provider_classes():
                slug = provider_cls.slug
                if slug in providers and slug not in ("ollama", "huggingface"):
                    futures[pool.submit(
                        self._search_extra_task, slug, search_id, query, specs, page_size
                    )] = slug

            pending = set(futures)
            while pending:
                if self.cancel_check():
                    wait_for_workers = False
                    return self._build_outcome(
                        buckets, providers, provider_page_flags, cancelled=True
                    )

                done, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                if not done:
                    continue
                self._collect_completed(done, futures, buckets, provider_page_flags)
        finally:
            pool.shutdown(wait=wait_for_workers, cancel_futures=not wait_for_workers)

        if self.cancel_check():
            return self._build_outcome(buckets, providers, provider_page_flags, cancelled=True)
        return self._build_outcome(buckets, providers, provider_page_flags, cancelled=False)
