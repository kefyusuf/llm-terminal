"""LM Studio provider — search and download models via LM Studio's local API.

LM Studio runs a local server on ``localhost:1234`` (configurable via
``LMSTUDIO_HOST`` env var) that exposes an OpenAI-compatible API.
"""

from __future__ import annotations

import os
from typing import Any

from requests.exceptions import RequestException, Timeout

from llm_model_explorer.core.endpoint_url import validate_http_base_url
from llm_model_explorer.core.errors import ProviderError
from llm_model_explorer.core.http_client import get_session
from llm_model_explorer.core.scoring import enrich_result_with_scores
from llm_model_explorer.core.utils import (
    calculate_fit,
    determine_use_case,
    determine_use_case_key,
    estimate_model_size_gb,
    extract_params,
    fit_assessment,
    infer_quant_from_name,
    parse_retry_after_seconds,
)
from llm_model_explorer.providers import BaseProvider
from llm_model_explorer.providers.base import SearchResult


class LMStudioProvider(BaseProvider):
    """Provider for LM Studio local model server."""

    slug = "lmstudio"
    display_name = "LM Studio"

    def __init__(self, host: str | None = None):
        self.host = validate_http_base_url(
            host or os.getenv("LMSTUDIO_HOST", "http://localhost:1234"),
            name="LM Studio host",
        )

    def _parse_models(self, data: dict[str, Any]) -> list[dict[str, Any]]:
        """Parse the LM Studio /v1/models response into model result dicts.

        Args:
            data: The JSON response from ``/v1/models`` containing a ``"data"``
                  list of model objects.

        Returns:
            A list of model dictionaries with name, publisher, and source populated.

        Raises:
            ValueError: If the response shape does not match the expected models payload.
        """
        if not isinstance(data, dict):
            raise ValueError("expected JSON object")

        raw_models = data.get("data", [])
        if not isinstance(raw_models, list):
            raise ValueError("expected 'data' list")

        results: list[dict[str, Any]] = []
        for model in raw_models:
            if not isinstance(model, dict):
                raise ValueError("expected model object")

            model_id = model.get("id", "")
            if not isinstance(model_id, str):
                raise ValueError("expected model id string")

            results.append(
                {
                    "name": model_id,
                    "publisher": "LM Studio",
                    "source": "LM Studio",
                    "params": "",
                    "quant": "",
                    "size": "",
                    "fit": "",
                    "mode": "",
                }
            )
        return results

    @staticmethod
    def _add_estimates(result: dict[str, Any], specs: dict) -> dict[str, Any]:
        """Fill size, fit, mode and other estimates from the model name.

        LM Studio's ``/v1/models`` only returns ids, so without this every model
        was scored as "No Fit" with 0 tok/s.
        """
        name = result["name"].split("/")[-1] or result["name"]
        size_gb = estimate_model_size_gb(name)
        fit_str, mode_str, _ = calculate_fit(size_gb, specs)
        assessment = fit_assessment(size_gb, specs)
        result.update(
            {
                "params": extract_params(name),
                "quant": infer_quant_from_name(name, default="GGUF"),
                "use_case": determine_use_case(name),
                "use_case_key": determine_use_case_key(name),
                "size": f"~{size_gb:.1f} GB",
                "size_source": "estimated",
                "_size_gb": size_gb,
                "fit": fit_str,
                "fit_level": assessment.level,
                "mode_label": assessment.mode,
                "mode": mode_str,
            }
        )
        return result

    def detect(self) -> bool:
        """Check if LM Studio's local API is reachable.

        Returns:
            ``True`` if the API responds with a 200 status code.
        """
        try:
            resp = get_session().get(f"{self.host}/v1/models", timeout=2)
            return resp.status_code == 200
        except RequestException:
            return False

    def search(self, query: str, specs: dict, limit: int = 20, **kwargs: Any) -> SearchResult:
        """Search for models in LM Studio.

        LM Studio serves whatever models the user has loaded locally, so
        search is a client-side filter over the full model list.

        Returns:
            A ``SearchResult`` carrying filtered + enriched results.
        """
        try:
            resp = get_session().get(f"{self.host}/v1/models", timeout=5)
            if resp.status_code != 200:
                message = f"LM Studio API returned status {resp.status_code}"
                status_code = resp.status_code
                retryable = status_code == 429 or 500 <= status_code <= 599
                code = "rate_limited" if status_code == 429 else "http_error"
                retry_after = None
                if status_code == 429:
                    headers = getattr(resp, "headers", None) or {}
                    retry_after = parse_retry_after_seconds(headers.get("Retry-After"))
                return SearchResult(
                    errors=[message],
                    structured_errors=[
                        ProviderError(
                            provider=self.slug,
                            code=code,
                            message=message,
                            retryable=retryable,
                            status_code=status_code,
                            retry_after_seconds=retry_after,
                        )
                    ],
                )

            data = resp.json()
            results = self._parse_models(data)
        except (ValueError, TypeError, AttributeError) as exc:
            message = f"LM Studio response parse failed: {exc}"
            return SearchResult(
                errors=[message],
                structured_errors=[
                    ProviderError(
                        provider=self.slug,
                        code="parse_error",
                        message=message,
                        retryable=False,
                    )
                ],
            )
        except RequestException as exc:
            message = f"LM Studio search failed: {exc}"
            code = "timeout" if isinstance(exc, Timeout) else "transport_error"
            return SearchResult(
                errors=[message],
                structured_errors=[
                    ProviderError(
                        provider=self.slug,
                        code=code,
                        message=message,
                        retryable=True,
                    )
                ],
            )

        # Client-side filter
        q = query.lower()
        results = [r for r in results if q in r["name"].lower()]

        # Enrich with scores
        enriched = []
        for r in results[:limit]:
            try:
                enriched.append(enrich_result_with_scores(self._add_estimates(r, specs), specs))
            except Exception:
                enriched.append(r)
        return SearchResult(results=enriched, has_more_pages=len(results) > limit)

    def list_installed(self) -> list[str]:
        """Return list of model names loaded in LM Studio."""
        try:
            resp = get_session().get(f"{self.host}/v1/models", timeout=2)
            if resp.status_code != 200:
                return []
            models = self._parse_models(resp.json())
        except (RequestException, ValueError, TypeError, AttributeError):
            return []

        return [model["name"] for model in models if model.get("name")]

    def search_with_installed(
        self, query: str, specs: dict, limit: int = 20, **kwargs: Any
    ) -> SearchResult:
        """Search across LM Studio with installed-model awareness.

        Delegates to :meth:`search` since LM Studio manages its own model set.
        """
        return self.search(query, specs, limit=limit, **kwargs)

    def get_metadata(self, model_name: str) -> dict | None:
        """Fetch metadata for a specific model.

        LM Studio's API does not provide per-model metadata endpoints,
        so this falls back to listing all models and searching by name.

        Args:
            model_name: The model name to look up.

        Returns:
            A model dict or ``None`` if not found.
        """
        try:
            resp = get_session().get(f"{self.host}/v1/models", timeout=2)
            if resp.status_code != 200:
                return None
            data = resp.json()
        except RequestException:
            return None

        for model in data.get("data", []):
            if model.get("id", "").lower() == model_name.lower():
                return {
                    "name": model["id"],
                    "publisher": "LM Studio",
                    "source": "LM Studio",
                }
        return None
