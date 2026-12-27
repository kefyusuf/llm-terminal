"""Docker Model Runner provider — search and manage models via Docker Desktop.

Docker Desktop (4.30+) includes a Model Runner that serves models on
``localhost:12434`` (configurable via ``DOCKER_MODEL_RUNNER_HOST``).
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


class DockerProvider(BaseProvider):
    """Provider for Docker Desktop Model Runner."""

    slug = "docker"
    display_name = "Docker"
    default_host = "http://localhost:12434"

    def __init__(self):
        self.host = validate_http_base_url(
            os.environ.get("DOCKER_MODEL_RUNNER_HOST", self.default_host),
            name="Docker Model Runner host",
        )

    @staticmethod
    def _parse_model_ids(data: Any) -> list[str]:
        """Validate a Docker Model Runner response and return model identifiers."""
        if isinstance(data, list):
            models = data
        elif isinstance(data, dict):
            if "models" in data:
                models = data["models"]
            elif "data" in data:
                models = data["data"]
            else:
                models = []
        else:
            raise ValueError("expected response to be a list or object")

        if not isinstance(models, list):
            raise ValueError("expected model collection to be a list")

        model_ids: list[str] = []
        for model in models:
            candidate: object
            if isinstance(model, str):
                candidate = model
            elif isinstance(model, dict):
                candidate = model.get("id", model.get("name", ""))
            else:
                raise ValueError("expected model entry to be a string or object")

            if not isinstance(candidate, str):
                raise ValueError("expected model id or name to be a string")
            model_ids.append(candidate)

        return model_ids

    def detect(self) -> bool:
        """Check if Docker Model Runner is available."""
        try:
            resp = get_session().get(f"{self.host}/models", timeout=2)
            return resp.status_code == 200
        except RequestException:
            return False

    def search(
        self,
        query: str,
        specs: dict[str, Any],
        limit: int = 15,
        **kwargs: Any,
    ) -> SearchResult:
        """Search Docker Model Runner's available/installed models."""
        results: list[dict[str, Any]] = []
        errors: list[str] = []

        try:
            resp = get_session().get(f"{self.host}/models", timeout=5)
            if resp.status_code != 200:
                message = f"Docker Model Runner API error (HTTP {resp.status_code})"
                errors.append(message)
                status_code = resp.status_code
                retryable = status_code == 429 or 500 <= status_code <= 599
                code = "rate_limited" if status_code == 429 else "http_error"
                retry_after = None
                if status_code == 429:
                    headers = getattr(resp, "headers", None) or {}
                    retry_after = parse_retry_after_seconds(headers.get("Retry-After"))
                return SearchResult(
                    results=results,
                    errors=errors,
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

            try:
                model_ids = self._parse_model_ids(resp.json())
            except (ValueError, TypeError, AttributeError) as exc:
                message = f"Docker Model Runner response parse failed: {exc}"
                errors.append(message)
                return SearchResult(
                    results=results,
                    errors=errors,
                    structured_errors=[
                        ProviderError(
                            provider=self.slug,
                            code="parse_error",
                            message=message,
                            retryable=False,
                        )
                    ],
                )

            for model_id in model_ids:
                if not model_id:
                    continue
                if query and query != "*" and query.lower() not in model_id.lower():
                    continue

                name = model_id.split("/")[-1] if "/" in model_id else model_id
                publisher = model_id.split("/")[0] if "/" in model_id else "docker"
                params = extract_params(name)
                use_case = determine_use_case(name)
                use_case_key = determine_use_case_key(name)
                quant = infer_quant_from_name(name, default="GGUF")
                size_gb = estimate_model_size_gb(name)

                fit_str, mode_str, _ = calculate_fit(size_gb, specs)

                assessment = fit_assessment(size_gb, specs)

                result = {
                    "inst": "[green]✔[/green]",
                    "source": "Docker",
                    "provider": "Docker",
                    "publisher": publisher,
                    "id": model_id,
                    "name": name,
                    "params": params,
                    "use_case": use_case,
                    "use_case_key": use_case_key,
                    "score": "[grey50]-[/grey50]",
                    "likes": 0,
                    "downloads": 0,
                    "is_hidden_gem": False,
                    "gem_score": 0.0,
                    "quant": quant,
                    "size_source": "estimated",
                    "mode": mode_str,
                    "fit": fit_str,
                    "fit_level": assessment.level,
                    "mode_label": assessment.mode,
                    "size": f"~{size_gb:.1f} GB",
                    "_size_gb": size_gb,
                }
                enrich_result_with_scores(result, specs)
                results.append(result)

                if len(results) >= limit:
                    break

        except RequestException as exc:
            message = f"Docker Model Runner request failed: {exc}"
            errors.append(message)
            code = "timeout" if isinstance(exc, Timeout) else "transport_error"
            return SearchResult(
                results=results,
                errors=errors,
                structured_errors=[
                    ProviderError(
                        provider=self.slug,
                        code=code,
                        message=message,
                        retryable=True,
                    )
                ],
            )

        # Docker Model Runner has no page-offset contract and the loop above stops
        # at ``limit``, so there is never a next page to advertise.
        return SearchResult(results=results, errors=errors, has_more_pages=False)

    def list_installed(self) -> list[str]:
        """List installed Docker models."""
        try:
            resp = get_session().get(f"{self.host}/models", timeout=2)
            if resp.status_code != 200:
                return []
            model_ids = self._parse_model_ids(resp.json())
        except (RequestException, ValueError, TypeError, AttributeError):
            return []

        return [model_id.lower() for model_id in model_ids]
