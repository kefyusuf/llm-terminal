"""SQLite WAL/busy-timeout setup everywhere, and cache fetch-under-lock (#188)."""

from __future__ import annotations

from llm_model_explorer.core import cache_db
from llm_model_explorer.core.sqlite_utils import BUSY_TIMEOUT_MS, connect_sqlite
from llm_model_explorer.downloads.store import DownloadStore


def _assert_wal_and_timeout(conn):
    mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    assert mode == "wal"
    assert timeout == BUSY_TIMEOUT_MS


def test_connect_sqlite_enables_wal_and_busy_timeout(tmp_path):
    conn = connect_sqlite(tmp_path / "plain.db")
    try:
        _assert_wal_and_timeout(conn)
    finally:
        conn.close()


def test_cache_db_connections_enable_wal_and_busy_timeout(tmp_path, monkeypatch):
    db_path = tmp_path / "cache.db"
    monkeypatch.setattr("llm_model_explorer.config.settings.cache_db_path", db_path)
    monkeypatch.setattr(cache_db, "_cache_db_path", db_path)
    cache_db._close_conn()
    try:
        _assert_wal_and_timeout(cache_db._get_conn())
        legacy = cache_db._connect()
        try:
            _assert_wal_and_timeout(legacy)
        finally:
            legacy.close()
    finally:
        cache_db._close_conn()


def test_download_store_connections_enable_wal_and_busy_timeout(tmp_path):
    store = DownloadStore(tmp_path / "llm_model_explorer.downloads.db")
    with store._connect() as conn:
        _assert_wal_and_timeout(conn)


def test_query_helpers_fetch_under_lock(tmp_path, monkeypatch):
    db_path = tmp_path / "cache.db"
    monkeypatch.setattr("llm_model_explorer.config.settings.cache_db_path", db_path)
    monkeypatch.setattr(cache_db, "_cache_db_path", db_path)
    cache_db._close_conn()
    try:
        cache_db.init_db()
        cache_db.set_model_cache("ollama", "llama3", {"size_gb": 4.0})
        row = cache_db._query_one(
            "SELECT metadata_json FROM model_cache WHERE source = ? AND model_id = ?",
            ("ollama", "llama3"),
        )
        assert row is not None and "4.0" in row["metadata_json"]
        rows = cache_db._query_all("SELECT source FROM model_cache ORDER BY source")
        assert [r["source"] for r in rows] == ["ollama"]
        assert cache_db._query_one("SELECT 1 AS x WHERE 0") is None
        # Public readers keep working through the new helpers.
        assert cache_db.get_model_cache("ollama", "llama3") == {"size_gb": 4.0}
        counts, hardware = cache_db.get_cache_stats()
        assert counts == [("ollama", 1)] and hardware == 0
    finally:
        cache_db._close_conn()
