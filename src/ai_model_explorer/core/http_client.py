"""Shared HTTP client with connection pooling + retry for provider API calls."""

from __future__ import annotations

import threading

import requests
from urllib3.util.retry import Retry

# One pooled session per thread: requests sessions are not documented as
# thread-safe for concurrent use, so workers must not share a single
# module-global session object (#188).
_local = threading.local()


def _build_adapter(*, retry: bool = True) -> requests.adapters.HTTPAdapter:
    retry_strategy = Retry(
        total=2 if retry else 0,
        backoff_factor=0.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods={"GET"},
    )
    adapter = requests.adapters.HTTPAdapter(
        pool_connections=10,
        pool_maxsize=20,
        max_retries=retry_strategy,
    )
    return adapter


def create_session(*, retry: bool = True) -> requests.Session:
    """Create an owned client; optional local probes can disable retries."""
    session = requests.Session()
    adapter = _build_adapter(retry=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def get_session() -> requests.Session:
    """Return this thread's pooled session, creating it on first use."""
    session = getattr(_local, "session", None)
    if session is None:
        session = create_session()
        _local.session = session
    return session


def close_session() -> None:
    """Close this thread's pooled session, if it has one."""
    session = getattr(_local, "session", None)
    if session is not None:
        session.close()
        _local.session = None
