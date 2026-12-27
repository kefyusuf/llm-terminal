"""The cache database is created on first use, not at import time (#189)."""

import subprocess
import sys
from pathlib import Path

from llm_model_explorer.core import cache_db

ROOT = Path(__file__).resolve().parents[1]


def _use_cache_path(monkeypatch, db_path):
    monkeypatch.setattr("llm_model_explorer.config.settings.cache_db_path", db_path)
    monkeypatch.setattr(cache_db, "_cache_db_path", db_path)
    cache_db._close_conn()


def test_reads_and_writes_work_without_calling_init_db(tmp_path, monkeypatch):
    _use_cache_path(monkeypatch, tmp_path / "fresh" / "cache.db")
    try:
        assert cache_db.get_model_cache("ollama", "missing") is None
        cache_db.set_model_cache("ollama", "llama3", {"size": 4})
        assert cache_db.get_model_cache("ollama", "llama3") == {"size": 4}
        assert cache_db.get_hardware_snapshot() is None
    finally:
        cache_db._close_conn()


def test_switching_cache_path_creates_schema_in_the_new_database(tmp_path, monkeypatch):
    _use_cache_path(monkeypatch, tmp_path / "first.db")
    cache_db.set_model_cache("ollama", "a", {"x": 1})
    _use_cache_path(monkeypatch, tmp_path / "second.db")
    try:
        cache_db.set_model_cache("ollama", "b", {"x": 2})
        assert cache_db.get_model_cache("ollama", "b") == {"x": 2}
    finally:
        cache_db._close_conn()


def test_importing_ollama_provider_does_not_touch_the_cache(tmp_path):
    db_path = tmp_path / "never" / "cache.db"
    code = (
        "from pathlib import Path\n"
        f"import llm_model_explorer.config as config\n"
        f"config.settings.cache_db_path = Path({str(db_path)!r})\n"
        "import llm_model_explorer.providers.ollama_provider\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)
    assert not db_path.parent.exists()


def test_init_db_still_works_for_existing_callers(tmp_path, monkeypatch):
    _use_cache_path(monkeypatch, tmp_path / "cache.db")
    try:
        cache_db.init_db()
        cache_db.init_db()
        assert (tmp_path / "cache.db").exists()
    finally:
        cache_db._close_conn()
