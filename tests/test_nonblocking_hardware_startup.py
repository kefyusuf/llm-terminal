"""Hardware detection must not delay mounting or consume the UI thread."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock

import pytest
from textual.widgets import DataTable, Input, Select

from llm_model_explorer import tui_app
from llm_model_explorer.app.widgets import SystemInfoWidget
from llm_model_explorer.providers import SearchResult
from llm_model_explorer.tui_app import AIModelViewer

SPECS = {
    "cpu_name": "Detected CPU",
    "cpu_cores": 8,
    "ram_free": 8.0,
    "ram_total": 16.0,
    "vram_free": 4.0,
    "vram_total": 8.0,
    "gpu_name": "Detected GPU",
    "has_gpu": True,
}

# Worker startup on loaded CI runners can exceed a sub-second polling budget;
# wait for conditions with a generous deadline instead (#263). The deadline is
# an upper bound, not a speed assertion: every post-wait assertion is unchanged.
STARTUP_TIMEOUT = 10.0


async def wait_until(predicate, *, timeout=STARTUP_TIMEOUT, interval=0.01):
    """Poll *predicate* until true; raise TimeoutError if *timeout* elapses."""

    async def poll():
        while not predicate():
            await asyncio.sleep(interval)

    await asyncio.wait_for(poll(), timeout=timeout)


def configure(monkeypatch, cached=None):
    monkeypatch.delenv("AIMODEL_SMOKE", raising=False)
    monkeypatch.setattr(
        "llm_model_explorer.app.search_controller.get_provider_filter_labels", lambda: ["Ollama", "Hugging Face"]
    )
    # Keep an unrelated startup failure from racing the hardware-status assertions.
    monkeypatch.setattr("llm_model_explorer.app.download_tracker.DownloadManager",
                        lambda: MagicMock(list_jobs=lambda **kwargs: []))
    monkeypatch.setattr(tui_app.cache_db, "get_hardware_snapshot", lambda: cached)
    monkeypatch.setattr(tui_app.cache_db, "set_hardware_snapshot", lambda specs: None)
    monkeypatch.setattr("llm_model_explorer.app.download_controller.DownloadController.request_poll", lambda self, force=False: None)


@pytest.mark.parametrize("cached", [None, dict(SPECS, cpu_name="Cached CPU")])
def test_hardware_probe_leaves_mounted_input_and_cached_header_usable(monkeypatch, cached):
    configure(monkeypatch, cached)
    ui_thread = threading.get_ident()
    entered = threading.Event()
    release = threading.Event()
    searches = []

    class SlowMonitor:
        def __init__(self):
            assert threading.get_ident() != ui_thread, "hardware constructed on UI thread"
            entered.set()
            # Outlast a slow startup plus the test body so the "Detecting
            # hardware"/"checking" header assertions cannot race the probe.
            release.wait(30)

        def get_specs(self):
            return SPECS.copy()

    def check_running():
        assert threading.get_ident() != ui_thread, "process scan ran on UI thread"
        return True

    monkeypatch.setattr("llm_model_explorer.app.status_bar.HardwareMonitor", SlowMonitor)
    monkeypatch.setattr("llm_model_explorer.app.status_bar.check_ollama_running", check_running)

    async def run():
        app = AIModelViewer()
        # Exercise a scheduled search that outlives a single pilot pause.
        app.search.debounce_delay = 0.5

        def search(query, specs, **kwargs):
            searches.append((query, specs.copy()))
            return SearchResult.empty()

        monkeypatch.setattr(app.search.hf_provider, "search", search)
        async with app.run_test(size=(120, 40)) as pilot:
            try:
                await wait_until(entered.is_set)
                header = app.query_one(SystemInfoWidget)
                if cached:
                    assert "Cached CPU" in str(header.render())
                    assert "checking" in str(header.render())
                    assert app.status.specs_for_search()["cpu_name"] == "Cached CPU"
                else:
                    assert "Detecting hardware" in str(header.render())
                    assert app.status.specs_for_search()["cpu_name"] == "Detecting hardware"
                search_input = app.query_one("#search-input", Input)
                search_input.focus()
                await pilot.press("x")
                assert search_input.value == "x"
                app.query_one("#provider-select", Select).value = "Hugging Face"
                await pilot.pause()
                await pilot.press("enter")
                await wait_until(lambda: app.state.counter == 1)
                assert app.state.counter == 1
                assert app.query_one("#results-table", DataTable).loading
                release.set()
                await wait_until(
                    lambda: (
                        app.status.latest_specs == SPECS
                        and app.status.ollama_running
                        and searches
                        and not app.query_one("#results-table", DataTable).loading
                    )
                )
                assert app.status.latest_specs == SPECS
                assert app.status.ollama_running is True
                assert searches == [("x", SPECS)]
                assert not app.query_one("#results-table", DataTable).loading
                assert "Detected GPU" in str(header.render())
            finally:
                release.set()
                if app.search._debounce_timer is not None:
                    app.search._debounce_timer.stop()

    try:
        asyncio.run(run())
    finally:
        release.set()


def test_concurrent_workers_reuse_one_hardware_initialization(monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    attempts = []

    class SlowMonitor:
        def __init__(self):
            attempts.append(True)
            entered.set()
            release.wait(30)

    monkeypatch.setattr("llm_model_explorer.app.status_bar.HardwareMonitor", SlowMonitor)
    app = AIModelViewer()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(app.status.hardware_monitor)
            assert entered.wait(STARTUP_TIMEOUT)
            second = pool.submit(app.status.hardware_monitor)
            # Both concurrent consumers must remain pending until detection completes.
            threading.Event().wait(0.1)
            assert not first.done() and not second.done()
            release.set()
            assert first.result(1) is second.result(1)
        assert len(attempts) == 1
    finally:
        release.set()


def test_failed_hardware_initialization_reports_pending_retry_and_recovers(monkeypatch):
    configure(monkeypatch)
    attempts = []
    recover = threading.Event()

    class RecoveringMonitor:
        def __init__(self):
            attempts.append(True)
            if not recover.is_set():
                raise OSError("probe unavailable")

        def get_specs(self):
            return SPECS.copy()

    monkeypatch.setattr("llm_model_explorer.app.status_bar.HardwareMonitor", RecoveringMonitor)
    monkeypatch.setattr("llm_model_explorer.app.status_bar.check_ollama_running", lambda: False)

    async def run():
        app = AIModelViewer()
        async with app.run_test(size=(120, 40)):
            for _ in range(80):
                if attempts and not app.status._refresh_running:
                    break
                await asyncio.sleep(0.01)
            assert app.status.latest_specs is None
            assert "unavailable" in str(app.query_one(SystemInfoWidget).render())
            prior_attempts = len(attempts)
            recover.set()
            app.status.request_system_info_refresh(force=True)
            for _ in range(80):
                if app.status.latest_specs == SPECS:
                    break
                await asyncio.sleep(0.01)
            assert app.status.latest_specs == SPECS
            assert len(attempts) == prior_attempts + 1
            assert "Detected GPU" in str(app.query_one(SystemInfoWidget).render())

    asyncio.run(run())


@pytest.mark.parametrize("operation", ["search", "detail"])
@pytest.mark.parametrize("worker_delay", [0.0, 0.6])
def test_hardware_failure_in_user_workers_keeps_application_open(monkeypatch, operation, worker_delay):
    configure(monkeypatch)

    def unavailable():
        if worker_delay:
            threading.Event().wait(worker_delay)
        raise OSError("private probe path")

    monkeypatch.setattr("llm_model_explorer.app.status_bar.HardwareMonitor", unavailable)

    async def run():
        app = AIModelViewer()
        monkeypatch.setattr(app.search.cache, "get", lambda *args: None)
        monkeypatch.setattr(app.search.cache, "get_stale", lambda *args: None)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
            await pilot.pause()
            if operation == "search":
                app.search.start("example")
            else:
                app.details.open_hf_detail({"id": "example/model"})

            async def wait_for_hardware_failure():
                while "Hardware detection unavailable" not in str(app.query_one("#status-bar").render()):
                    await pilot.pause(0.02)

            await asyncio.wait_for(wait_for_hardware_failure(), timeout=5)
            await asyncio.wait_for(app.workers.wait_for_complete(), timeout=5)
            assert "Hardware detection unavailable" in str(app.query_one("#status-bar").render())
            assert "private probe path" not in str(app.query_one("#status-bar").render())
            assert not app.query_one("#results-table", DataTable).loading
            search_input = app.query_one("#search-input", Input)
            search_input.focus()
            await pilot.press("x")
            assert search_input.value == "x"
            if app.search._debounce_timer is not None:
                app.search._debounce_timer.stop()

    asyncio.run(run())
