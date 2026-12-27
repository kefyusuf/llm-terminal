"""Manager cleanup guarantees, SearchCache isolation, thread-local sessions (#188)."""

from __future__ import annotations

import threading

import pytest

from llm_model_explorer.core import http_client
from llm_model_explorer.downloads.manager import DownloadManager
from llm_model_explorer.search.search_cache import SearchCache


def _specs():
    return {"has_gpu": True, "ram_free": 30.0, "vram_free": 20.0}


def _make_cache():
    return SearchCache(
        ttl_seconds=60, max_entries=4, ram_threshold_gb=1.0, vram_threshold_gb=1.0
    )


def test_search_cache_get_returns_isolated_copy():
    cache = _make_cache()
    cache.set("q", results=[{"name": "llama3"}], error="", has_more_pages=False, specs=_specs())

    first = cache.get("q", _specs())
    assert first is not None
    first["results"][0]["name"] = "mutated"
    first["specs"]["ram_free"] = -1

    second = cache.get("q", _specs())
    assert second is not None
    assert second["results"][0]["name"] == "llama3"
    assert second["specs"]["ram_free"] == 30.0


def test_search_cache_get_stale_returns_isolated_copy():
    cache = _make_cache()
    cache.set("q", results=[{"name": "a"}], error="", has_more_pages=False, specs=_specs())

    stale = cache.get_stale("q")
    assert stale is not None
    stale["results"].append({"name": "injected"})

    again = cache.get_stale("q")
    assert again is not None
    assert [item["name"] for item in again["results"]] == ["a"]


def test_search_cache_concurrent_set_get_is_consistent():
    cache = _make_cache()
    errors: list[BaseException] = []

    def worker(index):
        try:
            for round_ in range(50):
                cache.set(
                    "q",
                    results=[{"name": f"m{index}-{round_}"}],
                    error="",
                    has_more_pages=False,
                    specs=_specs(),
                )
                cache.get("q", _specs())
                cache.get_stale("q")
        except BaseException as exc:  # collected and asserted below
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert errors == []
    final = cache.get("q", _specs())
    assert final is not None and final["results"][0]["name"].startswith("m")


def test_http_client_sessions_are_per_thread():
    main_session = http_client.get_session()
    assert http_client.get_session() is main_session

    worker_sessions: list[object] = []

    def worker():
        worker_sessions.append(http_client.get_session())
        http_client.close_session()

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(timeout=10)

    assert worker_sessions and worker_sessions[0] is not main_session
    # Closing the worker's session must not disturb this thread's session.
    assert http_client.get_session() is main_session
    http_client.close_session()
    assert http_client.get_session() is not main_session
    http_client.close_session()


def test_manager_finish_cleans_state_when_store_update_fails(tmp_path, monkeypatch):
    manager = DownloadManager(db_path=tmp_path / "dl.db", models_dir=tmp_path / "models")
    try:
        cancel = threading.Event()
        manager._jobs["t1"] = cancel
        manager._running.add("t1")
        manager._progress["t1"] = {"detail": "half", "progress": "50%"}

        def failing_update(*args, **kwargs):
            raise RuntimeError("db exploded")

        monkeypatch.setattr(manager.store, "update_job", failing_update)
        with pytest.raises(RuntimeError, match="db exploded"):
            manager._finish("t1", "failed", "boom")

        assert "t1" not in manager._jobs
        assert "t1" not in manager._running
        assert "t1" not in manager._progress
    finally:
        manager.shutdown()


def test_manager_run_start_failure_cleans_state(tmp_path, monkeypatch):
    backend_calls: list[object] = []
    manager = DownloadManager(
        db_path=tmp_path / "dl.db",
        models_dir=tmp_path / "models",
        backend=lambda *args: backend_calls.append(args),
    )
    try:
        cancel = threading.Event()

        def failing_update(*args, **kwargs):
            raise RuntimeError("db exploded")

        monkeypatch.setattr(manager.store, "update_job", failing_update)
        manager._jobs["t1"] = cancel

        manager._run("t1", cancel)  # must not raise, must not leak state

        assert backend_calls == []
        assert "t1" not in manager._jobs
        assert "t1" not in manager._running
    finally:
        manager.shutdown()


def test_api_server_monitor_is_per_instance():
    import inspect

    from llm_model_explorer.api_server import ModelAPIHandler, create_server

    assert isinstance(inspect.getattr_static(ModelAPIHandler, "monitor"), property)

    class StubMonitor:
        def __init__(self, label):
            self.label = label

        def get_specs(self):
            return {"label": self.label}

    first = create_server("127.0.0.1", 0, monitor=StubMonitor("first"))
    second = create_server("127.0.0.1", 0, monitor=StubMonitor("second"))
    try:
        assert first.monitor.get_specs() == {"label": "first"}
        assert second.monitor.get_specs() == {"label": "second"}
    finally:
        first.server_close()
        second.server_close()
