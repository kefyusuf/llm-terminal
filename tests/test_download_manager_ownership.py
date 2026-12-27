"""Only the DB-owning DownloadManager instance may recover interrupted jobs (#188)."""

from __future__ import annotations

from llm_model_explorer.downloads.manager import DownloadManager
from llm_model_explorer.downloads.store import DownloadStore

MODEL = {"source": "Ollama", "name": "test:latest"}
MODEL_2 = {"source": "Ollama", "name": "other:latest"}


def _seed_running_job(db_path, model):
    store = DownloadStore(db_path)
    job, _queued = store.upsert_job(model, models_dir=db_path.parent / "models")
    store.update_job(job["target_id"], status="running", detail="Downloading")
    return job["target_id"]


def _status_of(db_path, target_id):
    store = DownloadStore(db_path)
    job = store.get_job_by_target(target_id)
    assert job is not None
    return job["status"]


def test_owner_recovers_interrupted_jobs_on_startup(tmp_path):
    db_path = tmp_path / "jobs.db"
    target = _seed_running_job(db_path, MODEL)

    manager = DownloadManager(db_path, backend=lambda *args: None)
    try:
        assert manager.get_active_download_debug()["owns_download_db"] is True
        assert _status_of(db_path, target) == "interrupted"
    finally:
        manager.shutdown()


def test_second_live_instance_does_not_recover(tmp_path):
    db_path = tmp_path / "jobs.db"
    first_target = _seed_running_job(db_path, MODEL)

    first = DownloadManager(db_path, backend=lambda *args: None)
    second_target = _seed_running_job(db_path, MODEL_2)
    try:
        assert _status_of(db_path, first_target) == "interrupted"

        second = DownloadManager(db_path, backend=lambda *args: None)
        try:
            assert second.get_active_download_debug()["owns_download_db"] is False
            # The non-owner must not reset the other instance's running job.
            assert _status_of(db_path, second_target) == "running"
        finally:
            second.shutdown()

        # Releasing the first manager frees ownership for the next one.
        first.shutdown()
        third = DownloadManager(db_path, backend=lambda *args: None)
        try:
            assert third.get_active_download_debug()["owns_download_db"] is True
            assert _status_of(db_path, second_target) == "interrupted"
        finally:
            third.shutdown()
    except BaseException:
        first.shutdown()
        raise


def test_shutdown_is_idempotent_for_ownership(tmp_path):
    manager = DownloadManager(tmp_path / "jobs.db", backend=lambda *args: None)
    manager.shutdown()
    manager.shutdown()  # second call must not raise or double-release
    assert manager.get_active_download_debug()["owns_download_db"] is False


def test_lock_file_is_released_on_shutdown(tmp_path):
    db_path = tmp_path / "jobs.db"
    manager = DownloadManager(db_path, backend=lambda *args: None)
    manager.shutdown()

    replacement = DownloadManager(db_path, backend=lambda *args: None)
    try:
        assert replacement.get_active_download_debug()["owns_download_db"] is True
    finally:
        replacement.shutdown()
