"""Logging setup: stderr + rotating file sinks with secret redaction (#194).

Entry points (`main.py`, `cli.py`, `api_server.py`) call `setup_logging()`
once at startup. All log records pass through a redaction filter so the
configured Hugging Face token, bearer credentials, URL userinfo, and
`key=value` secrets never reach stderr or the log file.
"""

from __future__ import annotations

import re
import sys

from loguru import logger

from llm_model_explorer import config

_SECRET_PATTERNS = (
    (re.compile(r"(?i)(bearer\s+)[^\s'\"]+"), r"\1<redacted>"),
    (re.compile(r"://[^/\s:@]+:[^/\s:@]+@"), "://<redacted>@"),
    (
        re.compile(
            r"(?i)((?:hf_token|api[_-]?key|access[_-]?token|token|password|secret)\s*[:=]\s*)[^\s'\"]+"
        ),
        r"\1<redacted>",
    ),
)


def redact_secrets(message: str) -> str:
    """Remove configured tokens and credential-shaped substrings from text."""
    token = config.resolved_hf_token()
    if token:
        message = message.replace(token, "<redacted>")
    for pattern, replacement in _SECRET_PATTERNS:
        message = pattern.sub(replacement, message)
    return message


_redact = redact_secrets


def _redacting_filter(record) -> bool:
    record["message"] = _redact(str(record["message"]))
    return True


def setup_logging():
    logger.remove()

    logger.add(
        sys.stderr,
        format="<level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level="INFO",
        colorize=True,
        filter=_redacting_filter,
    )

    log_dir = config.settings.cache_db_path.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    logger.add(
        log_dir / "app_{time}.log",
        rotation="10 MB",
        retention="7 days",
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        filter=_redacting_filter,
    )

    return logger


def get_logger(name: str):
    return logger.bind(name=name)
