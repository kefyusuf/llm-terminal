"""Validation for user-configured provider endpoint base URLs (#187).

Local provider endpoints (Ollama, LM Studio, Docker Model Runner) come from
settings or environment variables. They must be plain HTTP(S) base URLs:
no embedded credentials, query string, or fragment, and no trailing slash
(callers append ``/api/...`` style paths). Stdlib only.
"""

from __future__ import annotations

from urllib.parse import urlsplit


def validate_http_base_url(value: object, *, name: str = "endpoint") -> str:
    """Return ``value`` normalized (stripped, no trailing slash) or raise ValueError.

    The error message deliberately does not echo the supplied value, which
    may carry credentials.
    """
    if not isinstance(value, str):
        raise ValueError(f"Invalid {name} URL: expected an http(s) base URL.")
    candidate = value.strip()
    try:
        parsed = urlsplit(candidate)
        _port = parsed.port  # raises ValueError for a malformed port
    except ValueError:
        raise ValueError(f"Invalid {name} URL: malformed port.") from None
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            f"Invalid {name} URL: expected an http(s) base URL "
            "without credentials, query, or fragment."
        )
    return candidate.rstrip("/")
