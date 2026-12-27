"""Download start/cancel and clipboard copy run off the UI thread (#191)."""

from __future__ import annotations

import sys
import types

from llm_model_explorer.app.download_controller import DownloadController
from llm_model_explorer.app.modals import ModelDetailModal


class _StubApp:
    def __init__(self):
        self.workers: list[tuple[object, dict]] = []
        self.status_texts: list[str] = []

    def run_worker(self, fn, **kwargs):
        self.workers.append((fn, kwargs))

    def call_from_thread(self, fn, *args):
        return fn(*args)

    def update_status(self, text):
        self.status_texts.append(text)


class _StubTracker:
    def __init__(self):
        self.calls: list[tuple[str, object]] = []

    def start_download(self, model):
        self.calls.append(("start", model))
        return True, "Download queued: x"

    def cancel_download(self, model):
        self.calls.append(("cancel", model))
        return True, "Cancel requested: x"

    def sync_jobs(self, force=False):
        self.calls.append(("sync", force))
        return True


def _controller():
    controller = object.__new__(DownloadController)
    controller.app = _StubApp()
    controller.dl = _StubTracker()
    controller.state = None
    return controller


def test_start_download_is_offloaded_to_worker():
    controller = _controller()
    refreshed: list[bool] = []
    controller.refresh_history_table = lambda: refreshed.append(True)  # type: ignore[method-assign]
    statuses: list[str] = []
    controller._status = statuses.append  # type: ignore[method-assign]

    controller.start_download({"source": "Ollama", "name": "x"})

    # Nothing ran synchronously: the work is queued as a threaded worker.
    assert controller.dl.calls == []
    (worker_fn, kwargs), = controller.app.workers
    assert kwargs["thread"] is True and kwargs["group"] == "downloads"

    worker_fn()
    assert controller.dl.calls[0][0] == "start"
    assert ("sync", True) in controller.dl.calls
    assert statuses == ["Download queued: x"]
    assert refreshed == [True]


def test_cancel_download_is_offloaded_to_worker():
    controller = _controller()
    table_refreshes: list[bool] = []
    controller.refresh_history_table = lambda: table_refreshes.append(True)  # type: ignore[method-assign]
    controller.app.table = types.SimpleNamespace(refresh=lambda: table_refreshes.append(True))
    statuses: list[str] = []
    controller._status = statuses.append  # type: ignore[method-assign]

    controller.cancel_download({"source": "Ollama", "name": "x"})
    assert controller.dl.calls == []

    (worker_fn, kwargs), = controller.app.workers
    assert kwargs["thread"] is True
    worker_fn()
    assert controller.dl.calls[0][0] == "cancel"
    assert statuses == ["Cancel requested: x"]
    assert table_refreshes == [True, True]


def test_clipboard_copy_is_offloaded_to_worker(monkeypatch):
    copied: list[str] = []
    fake_pyperclip = types.SimpleNamespace(copy=copied.append)
    monkeypatch.setitem(sys.modules, "pyperclip", fake_pyperclip)
    stub_app = _StubApp()
    monkeypatch.setattr(ModelDetailModal, "app", property(lambda self: stub_app))

    modal = object.__new__(ModelDetailModal)
    modal.data = {"source": "Ollama", "name": "llama3:latest"}

    modal.copy_command()
    assert copied == []  # not run on the UI thread

    (worker_fn, kwargs), = stub_app.workers
    assert kwargs["thread"] is True and kwargs["group"] == "clipboard"
    worker_fn()
    assert copied == ["ollama run llama3:latest"]
    assert stub_app.status_texts == ["Command copied to clipboard!"]


def test_clipboard_failure_reports_command(monkeypatch):
    def boom(_text):
        raise RuntimeError("no clipboard")

    monkeypatch.setitem(sys.modules, "pyperclip", types.SimpleNamespace(copy=boom))
    stub_app = _StubApp()
    monkeypatch.setattr(ModelDetailModal, "app", property(lambda self: stub_app))

    modal = object.__new__(ModelDetailModal)
    modal.data = {"source": "Ollama", "name": "llama3:latest"}

    modal.copy_command()
    (worker_fn, _kwargs), = stub_app.workers
    worker_fn()
    assert stub_app.status_texts == ["Copy failed. Command: ollama run llama3:latest"]
