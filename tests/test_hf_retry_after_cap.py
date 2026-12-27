"""A long Retry-After must not block Hugging Face search (#189)."""

from unittest.mock import patch

from huggingface_hub.errors import HfHubHTTPError
from requests import Response

from llm_model_explorer.providers.hf_provider import search_hf_models

SPECS = {"has_gpu": False, "vram_total": 0.0, "vram_free": 0.0, "ram_total": 16.0, "ram_free": 16.0}


def _rate_limited(retry_after):
    response = Response()
    response.status_code = 429
    response.headers["Retry-After"] = str(retry_after)
    return HfHubHTTPError("HTTP 429", response=response)


def test_long_retry_after_is_reported_without_sleeping():
    with (
        patch("llm_model_explorer.providers.hf_provider.HfApi.list_models", side_effect=_rate_limited(3600)) as calls,
        patch("llm_model_explorer.providers.hf_provider.time.sleep") as sleep,
    ):
        results, errors = search_hf_models("test", SPECS, {})

    assert results == []
    assert errors == ["Hugging Face rate-limited (429). Retry in 3600s."]
    assert calls.call_count == 1
    sleep.assert_not_called()


def test_short_retry_after_is_still_honoured():
    with (
        patch(
            "llm_model_explorer.providers.hf_provider.HfApi.list_models",
            side_effect=[_rate_limited(2), []],
        ) as calls,
        patch("llm_model_explorer.providers.hf_provider.time.sleep") as sleep,
    ):
        _results, errors = search_hf_models("test", SPECS, {})

    assert errors == []
    assert calls.call_count == 2
    sleep.assert_called_once_with(2.0)
