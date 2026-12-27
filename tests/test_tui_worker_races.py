"""Worker-flag safety, captured search page, startup announcement, registry lock (#191)."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from llm_model_explorer.app.download_controller import DownloadController
from llm_model_explorer.app.download_tracker import DownloadTracker
from llm_model_explorer.app.search_controller import SearchController
from llm_model_explorer.app.status_bar import StatusController
from llm_model_explorer.downloads.manager import DownloadManager as BackendDownloadManager


class _FakeWidget:
    def __init__(self):
        self.updates: list[str] = []
        self.renderable = ""

    def update(self, text):
        self.updates.append(text)
        self.renderable = text

    def update_info(self, specs, running):
        pass


class _FakeApp:
    def __init__(self):
        self.widget = _FakeWidget()

    def query_one(self, *args, **kwargs):
        return self.widget


def _status_controller():
    app = _FakeApp()
    return StatusController(app), app


def test_specs_for_search_never_touches_db():
    status, _app = _status_controller()
    specs = status.specs_for_search()
    assert specs["cpu_name"] == "Detecting hardware"
    specs["cpu_name"] = "tampered"
    assert status.specs_for_search()["cpu_name"] == "Detecting hardware"


def test_system_info_apply_announces_ollama_once_and_resets_flag():
    status, app = _status_controller()
    specs = {"cpu_name": "X"}

    status._refresh_running = True
    status.apply_system_info_refresh(specs, False)
    assert status._refresh_running is False
    assert any("not running" in text for text in app.widget.updates)

    updates_after_first = len(app.widget.updates)
    status.apply_system_info_refresh(specs, False)
    assert len(app.widget.updates) == updates_after_first  # no repeat warning

    status.apply_system_info_refresh(specs, True)
    assert any("started" in text for text in app.widget.updates)


def test_refresh_worker_dispatch_failure_resets_flag(monkeypatch):
    status, app = _status_controller()

    def broken_monitor():
        raise RuntimeError("no hardware")

    monkeypatch.setattr(status, "hardware_monitor", broken_monitor)

    def broken_call_from_thread(*args, **kwargs):
        raise RuntimeError("app closing")

    app.call_from_thread = broken_call_from_thread
    status._refresh_running = True
    status._refresh_worker()
    assert status._refresh_running is False


def test_poll_worker_failure_resets_poll_flag():
    controller = object.__new__(DownloadController)
    calls: list[bool] = []

    class StubTracker:
        def poll_jobs(self):
            raise RuntimeError("db gone")

        def set_poll_running(self, value):
            calls.append(value)

    class StubApp:
        @staticmethod
        def call_from_thread(fn, *args):
            return fn(*args)

    controller.dl = StubTracker()
    controller.app = StubApp()

    with pytest.raises(RuntimeError, match="db gone"):
        controller._poll_worker()
    assert calls == [False]


def test_search_worker_uses_captured_page_and_size(monkeypatch):
    captured: dict = {}

    class FakeOrchestrator:
        def __init__(self, **kwargs):
            captured["init"] = kwargs

        def search(self, **kwargs):
            captured["search"] = kwargs
            return SimpleNamespace(cancelled=True)

    class FakeMonitor:
        def get_specs(self):
            return {}

    monkeypatch.setattr("llm_model_explorer.search.search_orchestrator.SearchOrchestrator", FakeOrchestrator)

    controller = object.__new__(SearchController)
    controller.state = SimpleNamespace(active_id=7, current_page=99, page_size=3)
    controller.app = SimpleNamespace(
        status=SimpleNamespace(hardware_monitor=lambda: FakeMonitor()),
        call_from_thread=lambda fn, *args: fn(*args),
    )
    controller.hf_provider = object()
    controller.ollama_provider = object()

    controller._search_worker("q", "key", 7, ["ollama"], page=2, page_size=5)

    assert captured["search"]["page"] == 2
    assert captured["search"]["page_size"] == 5


def test_registry_concurrent_record_and_refresh():
    callbacks = {
        "update_status": MagicMock(),
        "refresh_table": MagicMock(),
        "refresh_download_history_table": MagicMock(),
        "request_download_history_refresh": MagicMock(),
        "render_download_debug": MagicMock(),
        "find_model_by_target_id": MagicMock(return_value=None),
    }
    tracker = DownloadTracker(
        **callbacks, backend_manager=BackendDownloadManager.__new__(BackendDownloadManager)
    )
    errors: list[BaseException] = []

    def record(worker):
        try:
            for index in range(60):
                tracker._record_entry(
                    f"t{worker}-{index}",
                    model={"source": "Ollama", "publisher": "-", "name": f"m{index}"},
                    state="running",
                )
        except BaseException as exc:  # collected and asserted below
            errors.append(exc)

    threads = [threading.Thread(target=record, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)
        rows = tracker.refresh_history_table(tracker.download_registry)
        assert isinstance(rows, list)

    assert errors == []
    assert tracker.download_registry
