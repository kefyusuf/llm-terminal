import re
import threading
import time

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError
from requests.exceptions import RequestException

from llm_model_explorer.core import cache_db
from llm_model_explorer.core.artifacts import hf_artifact_metadata
from llm_model_explorer.core.errors import ProviderError
from llm_model_explorer.core.scoring import enrich_result_with_scores
from llm_model_explorer.core.utils import (
    calculate_fit,
    determine_use_case,
    determine_use_case_key,
    estimate_model_size_gb,
    extract_params,
    fit_assessment,
    format_likes,
    infer_quant_from_name,
    parse_retry_after_seconds,
)
from llm_model_explorer.providers import BaseProvider
from llm_model_explorer.providers.base import SearchResult
from llm_model_explorer.providers.capabilities import get_provider_capabilities

_HF_MAX_ATTEMPTS = 3
_HF_BACKOFF_BASE_SECONDS = 0.5
_HF_BACKOFF_MAX_SECONDS = 4.0
# Longer server-requested waits are reported to the user instead of blocking search.
_HF_RETRY_AFTER_MAX_SECONDS = 30.0
# HfApi.list_models (huggingface_hub 0.36.x) exposes no timeout parameter and
# paginate() issues session.get without one, so a hung connection would block
# search forever. Materialization is bounded by _list_models_bounded instead.
_HF_LIST_TIMEOUT_SECONDS = 30.0


class HuggingFaceProvider(BaseProvider):
    """Class adapter wrapping the module-level :func:`search_hf_models`.

    The free function is preserved for backward compatibility; the
    class form lets the orchestrator treat HF the same as every other
    :class:`BaseProvider` subclass. ``refresh_installed()`` is a no-op
    since HF has no local-install concept; ``enrich()`` is the
    :func:`enrich_hf_model_details` function.
    """

    slug = "huggingface"
    display_name = "Hugging Face"

    def __init__(self, model_info_cache: dict | None = None):
        self.model_info_cache = model_info_cache if model_info_cache is not None else {}

    def detect(self) -> bool:
        return True

    def search(
        self,
        query: str,
        specs: dict,
        limit: int = 15,
        *,
        page: int = 0,
        hf_token: str | None = None,
        **kwargs,
    ) -> SearchResult:
        """
        Search Hugging Face models matching the query and hardware specifications.

        Parameters:
            page (int): Zero-based result page to retrieve.

        Returns:
            SearchResult: Matching models, any search errors, pagination information,
            and additive structured diagnostics.
        """
        offset = page * limit
        structured_errors: list[ProviderError] = []
        results, errors, has_more_pages = search_hf_models(
            query,
            specs,
            self.model_info_cache,
            limit=limit,
            offset=offset,
            hf_token=hf_token,
            lookahead=1,
            return_page_info=True,
            _structured_error_sink=structured_errors.append,
        )
        return SearchResult(
            results=results[:limit],
            errors=list(errors),
            has_more_pages=has_more_pages,
            structured_errors=structured_errors,
        )

    def list_installed(self) -> list[str]:
        return []

    def enrich(self, model: dict, specs: dict) -> dict:
        return enrich_hf_model_details(model, specs, self.model_info_cache)


_GGUF_QUANT_RE = re.compile(
    r"(?<![A-Za-z0-9])(I?Q\d+(?:_[A-Za-z0-9]{1,3})*|BF16|FP16|F16|F32)(?=[._\-]|$)",
    re.IGNORECASE,
)


def quant_from_gguf_filename(filename):
    """Return the quantization label in a GGUF file name, or ``"GGUF"``.

    Handles names with dots in the model name (``Llama-3.1-8B-Q4_K_M.gguf``),
    dash separators, IQ quants and split files (``-00001-of-00002.gguf``).
    """
    stem = filename.rsplit("/", 1)[-1]
    if stem.lower().endswith(".gguf"):
        stem = stem[: -len(".gguf")]
    matches = _GGUF_QUANT_RE.findall(stem)
    if not matches:
        return "GGUF"
    quant = matches[-1].upper()
    # Scoring knows half precision as FP16.
    return "FP16" if quant == "F16" else quant


def _repo_id_from_model(model):
    """Return the HuggingFace repository id string from a model object."""
    return getattr(model, "modelId", None) or getattr(model, "id", None)


def _select_preferred_gguf(siblings):
    """Choose the preferred GGUF file from a list of repo sibling objects.

    Preference order: Q4_K_M → Q4_0 → Q5_K_M → any ``.gguf``.
    Returns ``None`` if no GGUF file is found.
    """
    filenames = [item.rfilename for item in siblings if getattr(item, "rfilename", None)]
    priorities = ["Q4_K_M.gguf", "Q4_0.gguf", "Q5_K_M.gguf"]

    for suffix in priorities:
        target = next((name for name in filenames if suffix in name), None)
        if target:
            return target

    return next((name for name in filenames if name.endswith(".gguf")), None)


def classify_hidden_gem(downloads, likes):
    """Classify a model as a hidden gem based on its download and like counts.

    A hidden gem has significant downloads but low public visibility (few
    likes relative to download volume).

    Returns:
        ``(is_gem: bool, gem_score: float)`` — score is higher for more
        gem-like models.
    """
    if downloads < 5000:
        return False, 0.0
    if likes > 200:
        return False, 0.0
    like_ratio = likes / max(downloads, 1)
    if like_ratio > 0.005:
        return False, 0.0
    score = downloads / (likes + 1)
    return True, score


def _get_status_code(exc):
    """Extract the HTTP status code from a HuggingFace exception, or ``None``."""
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) is not None:
        return response.status_code
    return getattr(exc, "status_code", None)


def _get_retry_after_seconds(exc):
    """Extract the ``Retry-After`` delay in seconds from a HuggingFace exception."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    return parse_retry_after_seconds(headers.get("Retry-After"))


def _format_hf_http_error(exc):
    """Return a user-friendly error message for a HuggingFace HTTP error."""
    status = _get_status_code(exc)
    retry_after = _get_retry_after_seconds(exc)
    if status == 429:
        if retry_after is not None:
            return f"Hugging Face rate-limited (429). Retry in {retry_after}s."
        return "Hugging Face rate-limited (429). Retry shortly."
    if status is not None:
        return f"Hugging Face request failed (HTTP {status})."
    return f"Hugging Face request failed: {exc}"


def _is_retryable_hf_http_error(exc):
    """Return whether a Hugging Face HTTP error is transient and safe to retry."""
    status = _get_status_code(exc)
    return status == 429 or (status is not None and 500 <= status <= 599)


def _hf_retry_delay_seconds(exc, attempt):
    """Return Retry-After or bounded exponential delay before the next attempt."""
    if isinstance(exc, HfHubHTTPError):
        retry_after = _get_retry_after_seconds(exc)
        if retry_after is not None:
            return max(float(retry_after), 0.0)
    return min(
        _HF_BACKOFF_BASE_SECONDS * (2 ** max(attempt - 1, 0)),
        _HF_BACKOFF_MAX_SECONDS,
    )


def _list_models_bounded(api, timeout, **kwargs):
    """Materialize ``api.list_models(**kwargs)`` within ``timeout`` seconds.

    Runs in a daemon thread because the underlying hf_hub pagination offers
    no per-request timeout; on expiry the caller gets a (retryable)
    RequestException instead of blocking forever.
    """
    outcome = {}

    def _run():
        try:
            outcome["value"] = list(api.list_models(**kwargs))
        except BaseException as exc:  # re-raised in the caller thread below
            outcome["error"] = exc

    thread = threading.Thread(target=_run, daemon=True, name="hf-list-models")
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise RequestException(f"Hugging Face model listing timed out after {timeout:g}s")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def _list_hf_models_with_retry(api, timeout=_HF_LIST_TIMEOUT_SECONDS, **kwargs):
    """List Hugging Face models with bounded retries for transient failures only."""
    for attempt in range(1, _HF_MAX_ATTEMPTS + 1):
        try:
            return _list_models_bounded(api, timeout, **kwargs)
        except HfHubHTTPError as exc:
            if attempt >= _HF_MAX_ATTEMPTS or not _is_retryable_hf_http_error(exc):
                raise
            delay = _hf_retry_delay_seconds(exc, attempt)
            if delay > _HF_RETRY_AFTER_MAX_SECONDS:
                raise
            time.sleep(delay)
        except RequestException as exc:
            if attempt >= _HF_MAX_ATTEMPTS:
                raise
            time.sleep(_hf_retry_delay_seconds(exc, attempt))

    raise RuntimeError("Hugging Face retry loop exhausted unexpectedly")


def _fetch_hf_window(query, hf_token, offset, window_size, record_error):
    """Fetch one raw-results window from Hugging Face, recording failures.

    Returns the sliced window, or None when the request failed (the error
    has already been recorded via *record_error*).
    """
    try:
        api = HfApi(token=hf_token) if hf_token else HfApi()
        raw_models = _list_hf_models_with_retry(
            api,
            search=query,
            sort="downloads",
            limit=offset + window_size,
            filter="gguf",
            expand=["likes", "siblings", "downloads", "sha", "cardData"],
        )
        return raw_models[offset : offset + window_size]
    except HfHubHTTPError as exc:
        status = _get_status_code(exc)
        retry_after = _get_retry_after_seconds(exc)
        record_error(
            _format_hf_http_error(exc),
            code="rate_limited" if status == 429 else "http_error",
            retryable=_is_retryable_hf_http_error(exc),
            status_code=status,
            retry_after_seconds=float(retry_after) if retry_after is not None else None,
        )
        return None
    except RequestException as exc:
        record_error(f"Hugging Face search failed: {exc}", code="transport_error", retryable=True)
        return None
    except ValueError as exc:
        record_error(f"Hugging Face search failed: {exc}", code="search_error", retryable=False)
        return None
    except OSError as exc:
        record_error(f"Hugging Face search failed: {exc}", code="transport_error", retryable=True)
        return None


def _hf_model_to_result(model, specs, hf_lists_installed, found_keys):
    """Convert one raw HF model object to a result dict (None when duplicate)."""
    repo_id = _repo_id_from_model(model)
    if not repo_id:
        raise ValueError("missing model repository id")

    publisher = repo_id.split("/")[0]
    provider = publisher[:15]
    name = repo_id.split("/")[-1]
    unique_key = f"Hugging Face:{repo_id.lower()}"
    if unique_key in found_keys:
        return None
    found_keys.add(unique_key)

    params = extract_params(name)
    use_case = determine_use_case(name)
    use_case_key = determine_use_case_key(name)
    likes = getattr(model, "likes", 0)
    downloads = int(getattr(model, "downloads", 0) or 0)
    is_hidden_gem, gem_score = classify_hidden_gem(downloads, likes)
    score_str = f"[red]❤️ {format_likes(likes)}[/red]" if likes > 0 else "[grey50]-[/grey50]"
    if is_hidden_gem:
        score_str = f"{score_str} [yellow]💎[/yellow]"

    quant = infer_quant_from_name(name, default="GGUF")
    size = estimate_model_size_gb(name)
    siblings = getattr(model, "siblings", None) or []
    target = _select_preferred_gguf(siblings)

    if target:
        quant = quant_from_gguf_filename(target)

    fit_str, mode_str, _ = calculate_fit(size, specs)
    assessment = fit_assessment(size, specs)
    return {
        "inst": "[grey37]-[/grey37]" if hf_lists_installed else "[grey37]N/A[/grey37]",
        "source": "Hugging Face",
        "provider": provider,
        "publisher": publisher,
        "id": repo_id,
        "name": name,
        "params": params,
        "use_case": use_case,
        "use_case_key": use_case_key,
        "score": score_str,
        "likes": likes,
        "downloads": downloads,
        "is_hidden_gem": is_hidden_gem,
        "gem_score": gem_score,
        "quant": quant,
        "target_file": target,
        "artifact_metadata": hf_artifact_metadata(repo_id, target, model),
        "resolved_revision": getattr(model, "sha", None),
        "size_source": "estimated",
        "mode": mode_str,
        "fit": fit_str,
        "fit_level": assessment.level,
        "mode_label": assessment.mode,
        "size": f"~{size:.1f} GB",
        "_size_gb": size,
    }


def search_hf_models(
    query,
    specs,
    model_info_cache,
    limit=15,
    offset=0,
    hf_token=None,
    lookahead=0,
    return_page_info=False,
    _structured_error_sink=None,
):
    """
    Search Hugging Face for GGUF models matching a query.

    Args:
        query: Free-text search string.
        specs: Hardware specification dictionary used to determine model fit.
        model_info_cache: Shared cache for Hugging Face repository metadata.
        limit: Maximum number of models to process.
        offset: Number of raw search results to skip.
        hf_token: Optional Hugging Face API token.
        lookahead: Number of additional raw results to fetch for page-boundary detection.
        return_page_info: Whether to include the page-availability flag in the return value.
        _structured_error_sink: Optional internal callback receiving ``ProviderError`` values.

    Returns:
        A tuple containing the parsed model results and parsing or request errors.
        When `return_page_info` is true, includes a third boolean indicating whether
        additional raw results are available. Structured diagnostics are additive and
        do not change this public tuple shape.
    """
    results = []
    errors = []
    found_keys = set()
    window_size = limit + max(int(lookahead), 0)

    def _record_error(
        message,
        *,
        code,
        retryable=False,
        status_code=None,
        retry_after_seconds=None,
    ):
        """Append the legacy string and optionally emit a structured diagnostic."""
        errors.append(message)
        if _structured_error_sink is not None:
            _structured_error_sink(
                ProviderError(
                    provider=HuggingFaceProvider.slug,
                    code=code,
                    message=message,
                    retryable=retryable,
                    status_code=status_code,
                    retry_after_seconds=retry_after_seconds,
                )
            )

    def _return(has_more_pages=False):
        """
        Package search results with optional pagination information.

        Parameters:
            has_more_pages (bool): Whether additional result pages are available.

        Returns:
            tuple: Search results and errors, optionally followed by a pagination flag.
        """
        if return_page_info:
            return results, errors, has_more_pages
        return results, errors

    raw_window = _fetch_hf_window(query, hf_token, offset, window_size, _record_error)
    if raw_window is None:
        return _return()

    has_more_pages = len(raw_window) > limit
    page_models = raw_window[:limit]

    hf_lists_installed = get_provider_capabilities(HuggingFaceProvider.slug).lists_installed

    for model in page_models:
        try:
            result_dict = _hf_model_to_result(model, specs, hf_lists_installed, found_keys)
            if result_dict is None:
                continue
            enrich_result_with_scores(result_dict, specs)
            results.append(result_dict)
        except (
            AttributeError,
            TypeError,
            ValueError,
            HfHubHTTPError,
            RequestException,
            OSError,
        ) as exc:
            message = f"Hugging Face model parse failed: {exc}"
            _record_error(message, code="parse_error", retryable=False)

    return _return(has_more_pages)


def _apply_exact_size(model, size_gb, specs):
    """Record an exact file size and the fit and mode that follow from it."""
    fit_str, mode_str, _ = calculate_fit(size_gb, specs)
    assessment = fit_assessment(size_gb, specs)
    model["size"] = f"{size_gb:.1f} GB"
    model["_size_gb"] = size_gb
    model["fit"] = fit_str
    model["fit_level"] = assessment.level
    model["mode"] = mode_str
    model["mode_label"] = assessment.mode
    model["size_source"] = "exact"


def _rescore(model, specs):
    """Recompute the 4-dimension scores after size, fit or quant changed."""
    if specs:
        enrich_result_with_scores(model, specs)


def enrich_hf_model_details(model, specs, model_info_cache):
    """
    Enrich a Hugging Face model result with exact GGUF file details.

    Parameters:
        model (dict): Model result to update in place.
        specs: Hardware specifications used to calculate fit and operating mode.
        model_info_cache: Optional cache for Hugging Face repository metadata.

    Returns:
        dict: The updated model result, or the original result when repository or file metadata is unavailable.
    """
    repo_id = model.get("id")
    model.pop("metadata_fetch_error", None)
    model["metadata_fetch_status"] = "unavailable"
    if not repo_id:
        return model

    target = model.get("target_file")
    selected_revision = model.get("resolved_revision")
    if selected_revision is not None and (
        not isinstance(selected_revision, str)
        or not re.fullmatch(r"[0-9a-fA-F]{40}", selected_revision)
    ):
        model["metadata_fetch_status"] = "failed"
        model["metadata_fetch_error"] = "Invalid selected Hugging Face commit."
        return model

    cached = cache_db.get_model_cache("huggingface", repo_id)
    if (cached is not None and (not target or target == cached.get("target_file"))
        and (not selected_revision or selected_revision == cached.get("resolved_revision"))):
        model["resolved_revision"] = cached.get("resolved_revision")
        model["artifact_metadata"] = cached.get("artifact_metadata")
        size = cached.get("size_gb")
        if size is not None:
            _apply_exact_size(model, size, specs)
        if cached.get("target_file"):
            target = cached.get("target_file")
            if target:
                quant = quant_from_gguf_filename(target)
                model["quant"] = quant
                model["target_file"] = target
        _rescore(model, specs)
        model["metadata_fetch_status"] = "cached"
        return model

    try:
        from llm_model_explorer import config

        api = HfApi(token=config.resolved_hf_token())
        info = api.model_info(repo_id, files_metadata=True, timeout=10, revision=selected_revision)
        if selected_revision and str(getattr(info, "sha", "")).lower() != selected_revision.lower():
            model["metadata_fetch_status"] = "failed"
            model["metadata_fetch_error"] = "Hugging Face metadata commit did not match the selection."
            return model

        siblings = info.siblings or []
        target = target or _select_preferred_gguf(siblings)
        if not target:
            return model

        metadata = next((item for item in siblings if item.rfilename == target), None)
        if metadata is None:
            return model
        if model_info_cache is not None:
            model_info_cache[repo_id] = info
        model["artifact_metadata"] = hf_artifact_metadata(repo_id, target, info)
        model["resolved_revision"] = model["artifact_metadata"]["resolved_revision"]
        size = None
        if metadata and metadata.size:
            size = metadata.size / (1024**3)
            _apply_exact_size(model, size, specs)

        quant = quant_from_gguf_filename(target)
        model["quant"] = quant
        model["target_file"] = target
        _rescore(model, specs)

        cache_db.set_model_cache(
            "huggingface",
            repo_id,
            {
                "size_gb": size,
                "target_file": target,
                "resolved_revision": model.get("resolved_revision"),
                "artifact_metadata": model.get("artifact_metadata"),
            },
        )
        model["metadata_fetch_status"] = "available"
    except (HfHubHTTPError, RequestException, OSError, ValueError, TypeError):
        model["metadata_fetch_status"] = "failed"
        model["metadata_fetch_error"] = "Hugging Face metadata request failed."
        return model

    return model
