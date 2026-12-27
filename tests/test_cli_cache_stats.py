"""Regression tests for ``cache-stats`` on fresh and populated caches (#190)."""

import json
import time

from click.testing import CliRunner

from llm_model_explorer.cli import cli
from llm_model_explorer.core import cache_db


def _use_cache_path(tmp_path, monkeypatch, db_path):
    monkeypatch.setattr("llm_model_explorer.config.settings.cache_db_path", db_path)
    monkeypatch.setattr(cache_db, "_cache_db_path", db_path)
    cache_db._close_conn()


def test_cache_stats_on_fresh_install_reports_empty_cache(tmp_path, monkeypatch):
    db_path = tmp_path / "missing" / "nested" / "cache.db"
    _use_cache_path(tmp_path, monkeypatch, db_path)

    result = CliRunner().invoke(cli, ["cache-stats"])

    assert result.exit_code == 0, result.output
    assert "model cache: empty" in result.output
    assert "hardware snapshots: 0" in result.output
    assert db_path.exists()
    cache_db._close_conn()


def test_cache_stats_counts_entries_per_source(tmp_path, monkeypatch):
    _use_cache_path(tmp_path, monkeypatch, tmp_path / "cache.db")
    cache_db.init_db()
    cache_db.set_model_cache("ollama", "a", {"x": 1})
    cache_db.set_model_cache("ollama", "b", {"x": 2})
    cache_db.set_model_cache("huggingface", "c", {"x": 3})

    counts, hw_count = cache_db.get_cache_stats()
    result = CliRunner().invoke(cli, ["cache-stats"])

    assert counts == [("huggingface", 1), ("ollama", 2)]
    assert hw_count == 0
    assert result.exit_code == 0, result.output
    assert "ollama: 2 entries" in result.output
    assert "huggingface: 1 entries" in result.output
    cache_db._close_conn()


def test_cache_stats_reports_unreadable_database(tmp_path, monkeypatch):
    db_path = tmp_path / "cache.db"
    db_path.write_text(json.dumps({"not": "sqlite"}) + str(time.time()))
    _use_cache_path(tmp_path, monkeypatch, db_path)

    result = CliRunner().invoke(cli, ["cache-stats"])

    assert result.exit_code == 1
    assert "Could not read the cache database" in result.output
    cache_db._close_conn()
