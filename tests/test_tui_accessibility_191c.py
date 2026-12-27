"""Modal Escape dismissal, 80x24 fit, WCAG AA contrast, idle poll gate (#191)."""

from __future__ import annotations

import asyncio
import re
import threading

import pytest

from llm_model_explorer.app.download_controller import DownloadController
from llm_model_explorer.app.download_tracker import DownloadTracker
from llm_model_explorer.app.modals import ComparisonModal, DownloadJobModal, PlanModeModal
from llm_model_explorer.app.responsive_modals import ModelDetailModal
from llm_model_explorer.terminal_ui.themes import THEMES


def _luminance(hex_color: str) -> float:
    raw = hex_color.lstrip("#")
    channels = [int(raw[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    linearized = [
        c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels
    ]
    return 0.2126 * linearized[0] + 0.7152 * linearized[1] + 0.0722 * linearized[2]


def _contrast(fg: str, bg: str) -> float:
    low, high = sorted((_luminance(fg), _luminance(bg)))
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("theme_name", sorted(THEMES))
def test_theme_muted_text_meets_aa_on_background_and_surface(theme_name):
    theme = THEMES[theme_name]
    assert _contrast(theme.text_muted, theme.background) >= 4.5
    assert _contrast(theme.text_muted, theme.surface) >= 4.5


def test_modal_button_backgrounds_meet_aa_with_white_text():
    from llm_model_explorer.app.modals import ComparisonModal, DownloadJobModal, PlanModeModal

    for css in (
        DownloadJobModal.CSS,
        PlanModeModal.CSS,
        ComparisonModal.CSS,
    ):
        for selector, background in re.findall(
            r"(#[\w-]+)\s*\{[^}]*background:\s*(#[0-9a-fA-F]{6})", css
        ):
            if selector.endswith("-btn"):
                assert _contrast("#ffffff", background) >= 4.5, (selector, background)


def _tracker_stub():
    tracker = object.__new__(DownloadTracker)
    tracker._synced_once = False
    tracker.active_downloads = set()
    return tracker


def test_should_poll_gates_idle_after_first_sync():
    tracker = _tracker_stub()
    assert tracker.should_poll(force=False) is True  # not yet synced
    tracker._synced_once = True
    assert tracker.should_poll(force=False) is False  # synced and idle
    tracker.active_downloads = {"t1"}
    assert tracker.should_poll(force=False) is True
    tracker.active_downloads = set()
    assert tracker.should_poll(force=True) is True


def test_request_poll_skips_worker_when_idle():
    controller = object.__new__(DownloadController)
    calls: list[str] = []

    class StubTracker:
        def should_poll(self, force):
            return False

        def can_poll(self, *args):
            raise AssertionError("can_poll must not be reached when gated")

    class StubApp:
        status = threading.local()
        status.modal_poll_pause_count = 0

        def run_worker(self, *args, **kwargs):
            calls.append("worker")

    controller.dl = StubTracker()
    controller.app = StubApp()
    controller.request_poll()
    assert calls == []


def _modal_cases():
    return [
        (
            ModelDetailModal(
                {
                    "source": "Ollama",
                    "id": "llama3",
                    "name": "llama3",
                    "publisher": "meta",
                    "provider": "Ollama",
                    "use_case": "general",
                    "params": "8B",
                    "quant": "Q4_K_M",
                    "size": "4.7 GB",
                    "score": "10M",
                    "fit": "Perfect",
                    "mode": "GPU",
                }
            ),
            "#modal-container",
        ),
        (
            DownloadJobModal(
                {"name": "llama3", "source": "Ollama", "publisher": "meta", "state": "running", "detail": "50%"}
            ),
            "#job-modal",
        ),
        (
            PlanModeModal(
                "llama3",
                [
                    {
                        "quant": "Q4_K_M",
                        "size_gb": 4.0,
                        "vram_needed": 5.0,
                        "mode": "GPU",
                        "min_gpu_class": "RTX 3060",
                        "quality_rank": 6,
                    }
                ],
            ),
            "#plan-container",
        ),
        (
            ComparisonModal([{"name": "a", "source": "HF"}, {"name": "b", "source": "Ollama"}]),
            "#comparison-container",
        ),
    ]


def test_modals_fit_80x24_and_dismiss_on_escape():
    async def run():
        from textual.app import App

        class HostApp(App):
            def _set_modal_poll_pause(self, _enabled):
                pass

        app = HostApp()
        async with app.run_test(size=(80, 24)) as pilot:
            for modal, container_id in _modal_cases():
                app.push_screen(modal)
                await pilot.pause()
                container = modal.query_one(container_id)
                assert container.outer_size.width <= 80, container_id
                assert container.outer_size.height <= 24, container_id
                await pilot.press("escape")
                await pilot.pause()
                assert app.screen is not modal

    asyncio.run(run())
