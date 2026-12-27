"""Tests for app.download_tracker.DownloadTracker."""

from __future__ import annotations

from unittest.mock import MagicMock, patch
from urllib.error import URLError

import pytest

from llm_model_explorer.app.download_tracker import DownloadTracker
from llm_model_explorer.downloads.manager import DownloadManager as BackendDownloadManager


@pytest.fixture
def manager():
    callbacks = {
        "update_status": MagicMock(),
        "refresh_table": MagicMock(),
        "refresh_download_history_table": MagicMock(),
        "request_download_history_refresh": MagicMock(),
        "render_download_debug": MagicMock(),
        "find_model_by_target_id": MagicMock(return_value=None),
    }
    return DownloadTracker(**callbacks, backend_manager=BackendDownloadManager.__new__(BackendDownloadManager))


class TestInit:
    def test_creates_empty_registry(self, manager):
        assert manager.download_registry == {}

    def test_creates_empty_active_set(self, manager):
        assert manager.active_downloads == set()

    def test_poll_not_running(self, manager):
        assert manager._download_poll_running is False

    def test_preview_and_shutdown_use_the_owned_backend(self, manager):
        backend = MagicMock()
        backend.preview_job.return_value = {"allowed": False, "status": "insufficient_space"}
        manager._backend_manager = backend
        model = {"source": "Hugging Face", "id": "owner/repo"}

        assert manager.preview_job(model) == backend.preview_job.return_value
        backend.preview_job.assert_called_once_with(model)
        manager.shutdown()
        backend.shutdown.assert_called_once_with()
        with pytest.raises(RuntimeError, match="closed"):
            manager.preview_job(model)

    def test_unmount_shuts_down_the_owned_downloads(self, manager):
        from llm_model_explorer.tui_app import AIModelViewer

        backend = MagicMock()
        manager._backend_manager = backend
        viewer = AIModelViewer()
        viewer.dl = manager
        viewer.on_unmount()
        backend.shutdown.assert_called_once_with()


class TestDownloadCellText:
    def test_idle_state_returns_markup(self, manager):
        text = manager.download_cell_text({"download_state": "idle"})
        assert isinstance(text, str)

    def test_active_state_returns_markup(self, manager):
        text = manager.download_cell_text({"download_state": "downloading", "download_label": "Downloading"})
        assert isinstance(text, str)

    def test_missing_state_defaults_idle(self, manager):
        text = manager.download_cell_text({})
        assert isinstance(text, str)


class TestStatusTextFromState:
    def test_known_state(self, manager):
        text = manager.status_text_from_state("completed", label="Completed")
        assert isinstance(text, str)

    def test_unknown_state(self, manager):
        text = manager.status_text_from_state("unknown")
        assert isinstance(text, str)


class TestCanPoll:
    def test_allows_poll_when_idle(self, manager):
        assert manager.can_poll(modal_poll_pause_count=0, force=False) is True

    def test_blocks_poll_when_modal_paused(self, manager):
        assert manager.can_poll(modal_poll_pause_count=1, force=False) is False

    def test_force_overrides_modal_pause(self, manager):
        assert manager.can_poll(modal_poll_pause_count=1, force=True) is True

    def test_blocks_poll_when_already_running(self, manager):
        manager.set_poll_running(True)
        assert manager.can_poll(modal_poll_pause_count=0, force=False) is False

    def test_force_overrides_running(self, manager):
        manager.set_poll_running(True)
        assert manager.can_poll(modal_poll_pause_count=0, force=True) is True

    def test_resume_after_set_false(self, manager):
        manager.set_poll_running(True)
        manager.set_poll_running(False)
        assert manager.can_poll(modal_poll_pause_count=0, force=False) is True


class TestRecordEntry:
    def test_adds_entry_to_registry(self, manager):
        manager._record_entry("test-id", state="downloading", label="Downloading", detail="50%")
        assert "test-id" in manager.download_registry

    def test_entry_has_expected_keys(self, manager):
        manager._record_entry("test-id", state="completed", label="Done")
        entry = manager.download_registry["test-id"]
        assert entry["state"] == "completed"
        assert entry["label"] == "Done"

    def test_trim_respects_limit(self, manager):
        manager.download_history_limit = 2
        for i in range(5):
            manager._record_entry(f"id-{i}", state="idle")
        assert len(manager.download_registry) <= 2


class TestEnsureDownloadFields:
    def test_adds_download_fields_from_registry(self, manager):
        manager.download_registry["test-id"] = {"state": "downloading", "label": "Active", "detail": "50%"}
        results = [{"source": "Ollama", "name": "llama3"}]
        with patch("llm_model_explorer.app.download_tracker.download_target_id", return_value="test-id"):
            changed = manager.ensure_download_fields(results)
        assert changed is True
        assert results[0]["download_state"] == "downloading"

    def test_no_change_when_already_synced(self, manager):
        manager.download_registry["test-id"] = {"state": "idle", "label": "Idle", "detail": ""}
        results = [{"download_state": "idle", "download_label": "Idle", "download_detail": ""}]
        with patch("llm_model_explorer.app.download_tracker.download_target_id", return_value="test-id"):
            changed = manager.ensure_download_fields(results)
        assert changed is False


class TestRefreshHistoryTable:
    def test_returns_sorted_entries(self, manager):
        manager.download_registry = {
            "a": {"target_id": "a", "state": "completed", "label": "Done", "source": "HF", "publisher": "meta", "name": "llama", "detail": "", "created_at": 1},
            "b": {"target_id": "b", "state": "downloading", "label": "Active", "source": "Ollama", "publisher": "ollama", "name": "qwen", "detail": "50%", "created_at": 2},
        }
        rows = manager.refresh_history_table(manager.download_registry)
        assert len(rows) == 2
        # Most recent first
        assert rows[0]["key"] == "b"

    def test_empty_registry(self, manager):
        rows = manager.refresh_history_table({})
        assert rows == []


class TestRequestHistoryRefresh:
    def test_returns_true_when_due(self, manager):
        manager.last_download_history_refresh_at = 0
        result = manager.request_history_refresh(force=False)
        assert result is True

    def test_returns_false_when_not_due(self, manager):
        import time
        manager.last_download_history_refresh_at = time.monotonic()
        result = manager.request_history_refresh(force=False)
        assert result is False

    def test_force_overrides_interval(self, manager):
        import time
        manager.last_download_history_refresh_at = time.monotonic()
        result = manager.request_history_refresh(force=True)
        assert result is True


class TestCancelDownload:
    @patch("llm_model_explorer.downloads.manager.DownloadManager.cancel_job")
    def test_success_returns_ok(self, mock_cancel, manager):
        mock_cancel.return_value = {"job": {}}
        ok, _ = manager.cancel_download({"source": "Ollama", "name": "llama3"})
        assert ok is True

    @patch("llm_model_explorer.downloads.manager.DownloadManager.cancel_job", side_effect=Exception("fail"))
    def test_failure_returns_error(self, mock_cancel, manager):
        ok, _ = manager.cancel_download({"source": "Ollama", "name": "llama3"})
        assert ok is False


class TestStartDownload:
    @patch("llm_model_explorer.downloads.manager.DownloadManager.create_job")
    def test_queues_download(self, mock_create, manager):
        mock_create.return_value = {"queued": True}
        ok, msg = manager.start_download({"source": "HF", "name": "qwen"})
        assert ok is True
        assert "queued" in msg.lower()

    @patch("llm_model_explorer.downloads.manager.DownloadManager.create_job")
    def test_canonical_huggingface_source_is_downloadable(self, mock_create, manager):
        mock_create.return_value = {"queued": True}
        ok, _ = manager.start_download({"source": "Hugging Face", "name": "qwen"})
        assert ok is True

    @patch("llm_model_explorer.downloads.manager.DownloadManager.create_job")
    def test_non_downloadable_provider_is_rejected_before_submission(self, mock_create, manager):
        ok, msg = manager.start_download({"source": "LM Studio", "name": "local-model"})
        assert ok is False
        assert "not supported" in msg.lower()
        mock_create.assert_not_called()

    @patch("llm_model_explorer.downloads.manager.DownloadManager.create_job", side_effect=RuntimeError("closed"))
    def test_closed_manager_reports_error(self, mock_create, manager):
        ok, message = manager.start_download({"source": "Ollama", "name": "llama3"})
        assert ok is False
        assert "closed" in message

    @patch("llm_model_explorer.downloads.manager.DownloadManager.create_job", side_effect=Exception("fail"))
    def test_create_fails(self, mock_create, manager):
        ok, _ = manager.start_download({"source": "Ollama", "name": "llama3"})
        assert ok is False


class TestDeleteEntry:
    def test_hf_data_removal_is_owned_by_backend(self, manager):
        manager.download_registry["test-id"] = {"state": "completed", "source": "Hugging Face"}
        with patch("llm_model_explorer.downloads.manager.DownloadManager.delete_job") as remove:
            ok, _, _, _ = manager.delete_entry("test-id", delete_data=True)
        assert ok
        remove.assert_called_once_with("test-id", delete_data=True)

    def test_ollama_rm_is_skipped_for_names_that_look_like_flags(self, manager):
        manager.download_registry["bad-id"] = {"state": "completed", "source": "Ollama", "name": "--all"}
        with (
            patch("llm_model_explorer.downloads.manager.DownloadManager.delete_job"),
            patch("subprocess.run") as run,
        ):
            ok, message, _, _ = manager.delete_entry("bad-id", delete_data=True)
        run.assert_not_called()
        assert ok is True
        assert "not a valid Ollama model name" in message

    def test_ollama_rm_runs_for_valid_names(self, manager):
        manager.download_registry["ok-id"] = {"state": "completed", "source": "Ollama", "name": "llama3"}
        with (
            patch("llm_model_explorer.downloads.manager.DownloadManager.delete_job"),
            patch("subprocess.run", return_value=MagicMock(returncode=0, stderr="")) as run,
        ):
            manager.delete_entry("ok-id", delete_data=True)
        assert run.call_args.args[0] == ["ollama", "rm", "llama3"]

    def test_deletes_idle_entry(self, manager):
        manager.download_registry["test-id"] = {"state": "completed", "source": "Ollama", "name": "llama3"}
        with patch("llm_model_explorer.downloads.manager.DownloadManager.delete_job"):
            ok, _, _, _ = manager.delete_entry("test-id", delete_data=False)
        assert ok is True
        assert "test-id" not in manager.download_registry

    def test_returns_none_keys_on_delete_failure(self, manager):
        manager.download_registry["test-id"] = {"state": "idle"}
        with patch("llm_model_explorer.downloads.manager.DownloadManager.delete_job", side_effect=Exception("fail")):
            ok, _, keys, _ = manager.delete_entry("test-id")
        assert ok is False
        assert keys is None


class TestPollJobs:
    @patch("llm_model_explorer.downloads.manager.DownloadManager.list_jobs")
    @patch("llm_model_explorer.downloads.manager.DownloadManager.get_active_download_debug")
    def test_returns_jobs_and_debug(self, mock_debug, mock_jobs, manager):
        mock_jobs.return_value = [{"target_id": "x", "status": "running"}]
        mock_debug.return_value = {"count": 1}
        jobs, debug, _health = manager.poll_jobs()
        assert jobs == [{"target_id": "x", "status": "running"}]
        assert debug == {"count": 1}
        assert manager.take_poll_status_message() is None

    @patch("llm_model_explorer.downloads.manager.DownloadManager.list_jobs", side_effect=URLError("offline"))
    @patch("llm_model_explorer.downloads.manager.DownloadManager.get_active_download_debug", return_value={"count": 0})
    def test_expected_jobs_failure_surfaces_stale_status_once(
        self, mock_debug, mock_jobs, manager
    ):
        jobs, debug, health = manager.poll_jobs()
        assert jobs is None
        assert debug == {"count": 0}
        assert health is None
        assert manager.take_poll_status_message() == (
            "Download history is unavailable; showing last known download state."
        )

        manager.poll_jobs()
        assert manager.take_poll_status_message() is None

    @patch("llm_model_explorer.downloads.manager.DownloadManager.list_jobs")
    @patch("llm_model_explorer.downloads.manager.DownloadManager.get_active_download_debug", return_value={"count": 0})
    def test_success_after_poll_failure_surfaces_one_recovery_status(
        self, mock_debug, mock_jobs, manager
    ):
        mock_jobs.side_effect = [
            URLError("offline"),
            [{"target_id": "x", "status": "completed"}],
            [{"target_id": "x", "status": "completed"}],
        ]

        manager.poll_jobs()
        assert "last known download state" in manager.take_poll_status_message()

        jobs, _debug, _health = manager.poll_jobs()
        assert jobs == [{"target_id": "x", "status": "completed"}]
        assert manager.take_poll_status_message() == "Download status refresh restored."

        manager.poll_jobs()
        assert manager.take_poll_status_message() is None

    @patch(
        "llm_model_explorer.downloads.manager.DownloadManager.list_jobs",
        side_effect=AssertionError("programming bug"),
    )
    def test_unexpected_jobs_failure_is_not_silently_swallowed(self, mock_jobs, manager):
        with pytest.raises(AssertionError, match="programming bug"):
            manager.poll_jobs()


class TestSyncJobs:
    @pytest.mark.parametrize("source, target, detail", [
        ("Hugging Face", "hugging face:owner/repo", "Downloading | 50 MiB / 100 MiB | 2 MiB/s | ETA 25s"),
        ("Ollama", "ollama:qwen:7b", "pulling abc | 50 MiB / 100 MiB | 2 MiB/s | ETA 25s"),
    ])
    def test_preserves_percentage_speed_and_eta(self, manager, source, target, detail):
        manager.sync_jobs(jobs=[{
            "target_id": target, "source": source, "status": "running",
            "detail": detail, "progress": "50%",
        }])
        entry = next(iter(manager.download_registry.values()))
        assert detail in entry["detail"]
        assert "50%" in entry["detail"]
        assert manager.download_cell_text({"download_state": "downloading",
                                           "download_detail": entry["detail"]}) == "[yellow]50%[/yellow]"

    @patch("llm_model_explorer.downloads.manager.DownloadManager.list_jobs")
    @patch("llm_model_explorer.app.download_tracker.download_target_id", side_effect=lambda x: x.get("id", x.get("source", "?")))
    def test_sync_populates_registry(self, mock_dtid, mock_list, manager):
        mock_list.return_value = [
            {"target_id": "hf:test/model", "source": "HF", "publisher": "meta", "name": "llama", "status": "completed"},
        ]
        manager.sync_jobs(force=True)
        assert len(manager.download_registry) > 0
