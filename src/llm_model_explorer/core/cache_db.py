import json
import sqlite3
import threading
import time
from pathlib import Path

from llm_model_explorer import config
from llm_model_explorer.core.logging_ import get_logger
from llm_model_explorer.core.sqlite_utils import connect_sqlite

logger = get_logger(__name__)

_cache_db_path: Path | None = None
_init_lock = threading.Lock()
_conn: sqlite3.Connection | None = None
_db_lock = threading.RLock()


def get_cache_db_path() -> Path:
    global _cache_db_path
    if _cache_db_path is None:
        _cache_db_path = config.settings.cache_db_path
    return _cache_db_path


_conn_path: str | None = None


def _get_conn() -> sqlite3.Connection:
    """Return the shared cache connection, reopening it when the configured path changes."""
    global _conn, _conn_path
    current_path = str(Path(get_cache_db_path()))
    if _conn is None or _conn_path != current_path:
        with _db_lock:
            if _conn is None or _conn_path != current_path:
                if _conn is not None:
                    _conn.close()
                Path(get_cache_db_path()).parent.mkdir(parents=True, exist_ok=True)
                conn = connect_sqlite(current_path)
                _create_schema(conn)
                _conn = conn
                _conn_path = current_path
    return _conn


def _close_conn():
    """Close and clear the shared cache connection under the database lock."""
    global _conn, _conn_path
    with _db_lock:
        if _conn is not None:
            _conn.close()
            _conn = None
            _conn_path = None


def _connect():
    """Legacy per-operation connection."""
    Path(get_cache_db_path()).parent.mkdir(parents=True, exist_ok=True)
    return connect_sqlite(get_cache_db_path())


def _execute_locked(sql: str, params=(), fetch: str | None = None):
    """Execute one statement under the shared-connection lock.

    With ``fetch="one"``/``"all"`` rows are materialized while the lock is
    held, so callers never fetch from a cursor another thread may be using.
    On a SQLite error the shared connection is reopened and retried once.
    """
    with _db_lock:
        try:
            conn = _get_conn()
            cur = conn.execute(sql, params)
            result = cur.fetchone() if fetch == "one" else cur.fetchall() if fetch == "all" else cur
            conn.commit()
            return result
        except sqlite3.Error:
            _close_conn()
            conn = _get_conn()
            cur = conn.execute(sql, params)
            result = cur.fetchone() if fetch == "one" else cur.fetchall() if fetch == "all" else cur
            conn.commit()
            return result


def _execute(sql: str, params=()):
    """Execute and commit one write/query while serializing shared-connection access."""
    return _execute_locked(sql, params)


def _query_one(sql: str, params=()):
    """Execute a SELECT and fetch one row while holding the shared-connection lock."""
    return _execute_locked(sql, params, fetch="one")


def _query_all(sql: str, params=()):
    """Execute a SELECT and fetch all rows while holding the shared-connection lock."""
    return _execute_locked(sql, params, fetch="all")


def _create_schema(conn: sqlite3.Connection) -> None:
    """Create the cache tables on a freshly opened connection if they are missing."""
    conn.execute(
        """
            CREATE TABLE IF NOT EXISTS model_cache (
                source TEXT NOT NULL,
                model_id TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                cached_at REAL NOT NULL,
                PRIMARY KEY (source, model_id)
            )
            """
    )
    conn.execute(
        """
            CREATE TABLE IF NOT EXISTS hardware_snapshot (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                specs_json TEXT NOT NULL,
                cached_at REAL NOT NULL
            )
            """
    )
    conn.commit()


def init_db():
    """Create cache tables once while serializing schema work with normal queries.

    The schema is also created lazily whenever a connection is opened, so callers
    no longer need to run this at import time.
    """
    with _init_lock, _db_lock:
        _create_schema(_get_conn())


def get_model_cache(source: str, model_id: str) -> dict | None:
    try:
        row = _query_one(
            "SELECT metadata_json, cached_at FROM model_cache WHERE source = ? AND model_id = ?",
            (source, model_id),
        )

        if row is None:
            return None

        cached_at = row["cached_at"]
        if time.time() - cached_at > config.settings.cache_ttl_seconds:
            _execute(
                "DELETE FROM model_cache WHERE source = ? AND model_id = ?",
                (source, model_id),
            )
            return None

        return json.loads(row["metadata_json"])
    except (sqlite3.Error, json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to read model cache for {}/{}: {}", source, model_id, exc)
        return None


def set_model_cache(source: str, model_id: str, metadata: dict) -> None:
    try:
        _execute(
            """
            INSERT OR REPLACE INTO model_cache (source, model_id, metadata_json, cached_at)
            VALUES (?, ?, ?, ?)
            """,
            (source, model_id, json.dumps(metadata), time.time()),
        )
    except (sqlite3.Error, json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to write model cache for {}/{}: {}", source, model_id, exc)


def cleanup_old_entries(
    max_per_source: int | None = None,
    ttl_seconds: int | None = None,
) -> None:
    if max_per_source is None:
        max_per_source = config.settings.cache_max_per_source
    if ttl_seconds is None:
        ttl_seconds = config.settings.cache_ttl_seconds
    try:
        cutoff_time = time.time() - ttl_seconds
        _execute(
            "DELETE FROM model_cache WHERE cached_at < ?",
            (cutoff_time,),
        )

        if max_per_source <= 0:
            _execute("DELETE FROM model_cache")
            return

        _execute(
            """
            DELETE FROM model_cache WHERE rowid IN (
                SELECT rowid FROM (
                    SELECT rowid, ROW_NUMBER() OVER (
                        PARTITION BY source ORDER BY cached_at DESC
                    ) AS rn
                    FROM model_cache
                ) ranked
                WHERE rn > ?
            )
            """,
            (max_per_source,),
        )
    except (sqlite3.Error, OSError) as exc:
        logger.warning("Failed to clean up old cache entries: {}", exc)


def get_cache_stats() -> tuple[list[tuple[str, int]], int]:
    """Return per-source model cache counts and the hardware snapshot count.

    Creates the cache directory and tables first, so a fresh install reports
    an empty cache instead of failing to open a missing database file.
    """
    init_db()
    counts = [
        (row["source"], int(row["count"]))
        for row in _query_all(
            "SELECT source, COUNT(*) AS count FROM model_cache GROUP BY source ORDER BY source"
        )
    ]
    hardware_count = int(_query_one("SELECT COUNT(*) FROM hardware_snapshot")[0])
    return counts, hardware_count


def get_hardware_snapshot() -> dict | None:
    try:
        row = _query_one("SELECT specs_json, cached_at FROM hardware_snapshot WHERE id = 1")

        if row is None:
            return None

        cached_at = row["cached_at"]
        if time.time() - cached_at > config.settings.cache_ttl_seconds:
            _execute("DELETE FROM hardware_snapshot WHERE id = 1")
            return None

        return json.loads(row["specs_json"])
    except (sqlite3.Error, json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to read hardware snapshot: {}", exc)
        return None


def set_hardware_snapshot(specs: dict) -> None:
    try:
        _execute(
            """
            INSERT OR REPLACE INTO hardware_snapshot (id, specs_json, cached_at)
            VALUES (1, ?, ?)
            """,
            (json.dumps(specs), time.time()),
        )
    except (sqlite3.Error, json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to write hardware snapshot: {}", exc)
