"""Shared SQLite connection setup for the cache and download stores (#188).

Every store connection gets WAL journaling (readers do not block the
single writer, and vice versa) and a 5s busy timeout so concurrent
writers wait instead of failing instantly with ``database is locked``.
Stdlib only.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

BUSY_TIMEOUT_MS = 5000


def connect_sqlite(path: str | Path) -> sqlite3.Connection:
    """Open a connection with row factory, busy timeout, and WAL mode."""
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    conn.execute("PRAGMA journal_mode=WAL")
    return conn
