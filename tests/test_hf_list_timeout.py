"""HF model listing must be time-bounded (#189).

``HfApi.list_models`` in huggingface_hub 0.36.x accepts no timeout and its
pagination issues ``session.get`` without one, so materialization is bounded
by a daemon thread in ``_list_models_bounded``. A hung listing must surface
as a retryable RequestException instead of blocking search forever.
"""

import threading
import time
from unittest.mock import patch

import pytest
from requests.exceptions import RequestException

from llm_model_explorer.providers.hf_provider import (
    _list_hf_models_with_retry,
    _list_models_bounded,
)


class _SlowApi:
    def __init__(self):
        self.calls = 0
        self.kwargs = None

    def list_models(self, **kwargs):
        self.calls += 1
        self.kwargs = kwargs
        # Event.wait, not time.sleep: tests patch time.sleep for backoff.
        threading.Event().wait(5)
        return ["late"]


class _FastApi:
    def __init__(self):
        self.kwargs = None

    def list_models(self, **kwargs):
        self.kwargs = kwargs
        return iter(["a", "b"])


def test_slow_listing_times_out_instead_of_blocking():
    api = _SlowApi()
    started = time.monotonic()
    with pytest.raises(RequestException, match="timed out"):
        _list_models_bounded(api, timeout=0.2)
    assert time.monotonic() - started < 2.0
    assert api.kwargs == {}


def test_timeout_is_retried_then_raised():
    api = _SlowApi()
    with (
        patch("llm_model_explorer.providers.hf_provider.time.sleep") as sleep,
        pytest.raises(RequestException, match="timed out"),
    ):
        _list_hf_models_with_retry(api, timeout=0.2, search="llama", limit=10)
    assert api.calls == 3
    assert sleep.call_count == 2


def test_fast_listing_returns_value_and_forwards_kwargs():
    api = _FastApi()
    result = _list_models_bounded(api, timeout=5.0, search="llama", limit=10)
    assert result == ["a", "b"]
    assert api.kwargs == {"search": "llama", "limit": 10}


def test_listing_exception_propagates_unchanged():
    class _BoomApi:
        def list_models(self, **kwargs):
            raise RequestException("connection reset")

    with pytest.raises(RequestException, match="connection reset"):
        _list_models_bounded(_BoomApi(), timeout=5.0)


def test_timeout_thread_is_daemon():
    # A hung listing thread must not block interpreter shutdown.
    api = _SlowApi()
    with pytest.raises(RequestException):
        _list_models_bounded(api, timeout=0.1)
    threads = [t for t in threading.enumerate() if t.name == "hf-list-models"]
    assert threads and all(t.daemon for t in threads)
