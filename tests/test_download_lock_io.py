"""Manager lock must not be held across SQLite/preflight I/O; Ollama streams abort on shutdown (#188)."""

from __future__ import annotations

import threading

import pytest

from ai_model_explorer.downloads import backends
from ai_model_explorer.downloads.manager import DownloadManager

MODEL = {"source": "Ollama", "name": "test:latest"}


def _make_manager(tmp_path, backend):
    return DownloadManager(tmp_path / "jobs.db", models_dir=tmp_path / "models", backend=backend)


def test_create_job_does_not_hold_manager_lock_during_upsert(tmp_path, monkeypatch):
    manager = _make_manager(tmp_path, backend=lambda *args: None)
    entered = threading.Event()
    release = threading.Event()
    real_upsert = manager.store.upsert_job

    def blocking_upsert(model, *, models_dir):
        entered.set()
        assert release.wait(5)
        return real_upsert(model, models_dir=models_dir)

    monkeypatch.setattr(manager.store, "upsert_job", blocking_upsert)
    outcome: dict = {}

    def create():
        outcome.update(manager.create_job(MODEL))

    thread = threading.Thread(target=create)
    try:
        thread.start()
        assert entered.wait(5)
        # The manager lock must be free while the store upsert/preflight runs.
        assert manager._lock.acquire(timeout=2)
        manager._lock.release()
    finally:
        release.set()
        thread.join(timeout=5)
        manager.shutdown()
    assert outcome.get("queued") is True


def test_report_persists_outside_manager_lock(tmp_path, monkeypatch):
    persisted_blocked = threading.Event()
    release_persist = threading.Event()
    backend_done = threading.Event()

    def backend(job, command, cancel, report):
        report("detail-x", "50%")
        backend_done.set()

    manager = _make_manager(tmp_path, backend=backend)
    real_update = manager.store.update_job

    def blocking_update(target_id, **kwargs):
        if kwargs.get("detail") == "detail-x" and "progress" in kwargs:
            persisted_blocked.set()
            assert release_persist.wait(5)
        return real_update(target_id, **kwargs)

    monkeypatch.setattr(manager.store, "update_job", blocking_update)
    try:
        manager.create_job(MODEL)
        assert persisted_blocked.wait(5)
        # Progress persistence is in flight; the manager lock must be free.
        assert manager._lock.acquire(timeout=2)
        manager._lock.release()
        release_persist.set()
        assert backend_done.wait(5)
    finally:
        release_persist.set()
        manager.shutdown()


def test_close_active_ollama_sessions_closes_registered_sessions():
    closed: list[bool] = []

    class FakeSession:
        def close(self):
            closed.append(True)

    event = threading.Event()
    backends._register_ollama_session(FakeSession(), event)
    try:
        backends.close_active_ollama_sessions()
    finally:
        backends._unregister_ollama_session(event)
    assert closed == [True]


def test_manager_shutdown_closes_active_ollama_sessions(tmp_path, monkeypatch):
    calls: list[bool] = []
    monkeypatch.setattr(
        "ai_model_explorer.downloads.manager.close_active_ollama_sessions",
        lambda: calls.append(True),
    )
    manager = _make_manager(tmp_path, backend=lambda *args: None)
    manager.shutdown()
    assert calls == [True]
