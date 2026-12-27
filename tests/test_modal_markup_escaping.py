"""Model names and other provider data must render literally in modal labels (#185)."""

from __future__ import annotations

import asyncio
import shlex

from rich.text import Text
from textual.app import App
from textual.widgets import Label

from llm_model_explorer.app.modals import ComparisonModal, DownloadJobModal, PlanModeModal
from llm_model_explorer.app.responsive_modals import ModelDetailModal

# "[/]" with nothing open raises a MarkupError if it is parsed as markup;
# the link tag would become a clickable link.
HOSTILE = "evil[/] [link=https://example.invalid]click[/link] [bold]x"


class _HostApp(App):
    def _set_modal_poll_pause(self, _enabled: bool) -> None:
        pass


def _label_texts(screen) -> list[str]:
    """Plain text of each label, parsing string content as Rich markup like Textual does."""
    texts = []
    for label in screen.query(Label):
        content = label.render()
        if isinstance(content, str):
            texts.append(Text.from_markup(content).plain)
        elif isinstance(content, Text):
            texts.append(content.plain)
        else:  # textual.content.Content (Textual >=1): str() is the plain text
            texts.append(str(content))
    return texts


def _render(modal) -> list[str]:
    async def run():
        app = _HostApp()
        async with app.run_test(size=(120, 40)) as pilot:
            app.push_screen(modal)
            await pilot.pause()
            return _label_texts(modal)

    return asyncio.run(run())


def _assert_literal(texts: list[str], value: str = HOSTILE) -> None:
    joined = "\n".join(texts)
    assert value in joined, joined


def test_model_detail_renders_hostile_fields_literally():
    data = {
        "source": "Ollama",
        "id": HOSTILE,
        "name": HOSTILE,
        "publisher": HOSTILE,
        "provider": HOSTILE,
        "use_case": HOSTILE,
        "params": HOSTILE,
        "quant": HOSTILE,
        "size": HOSTILE,
        "score": HOSTILE,
        "fit": "[bold green]Perfect[/bold green]",
        "mode": "[green]GPU[/green]",
    }
    texts = _render(ModelDetailModal(data))
    _assert_literal(texts)
    assert sum(HOSTILE in text for text in texts) >= 8
    # The copyable command shell-quotes the name, and the quoted text renders literally.
    _assert_literal(texts, f"ollama run {shlex.quote(HOSTILE)}")
    # Fit and mode come from our own markup and still render as styled text.
    assert any(text.endswith("Perfect") for text in texts)
    assert not any("[bold green]" in text for text in texts)


def test_download_job_modal_renders_hostile_fields_literally():
    entry = {
        "name": HOSTILE,
        "source": HOSTILE,
        "publisher": HOSTILE,
        "state": HOSTILE,
        "detail": HOSTILE,
    }
    texts = _render(DownloadJobModal(entry))
    assert sum(HOSTILE in text for text in texts) >= 4
    _assert_literal(texts, f"Status: {HOSTILE.lower()}")


def test_plan_modal_renders_hostile_model_name_literally():
    plans = [
        {
            "quant": "Q4[/]",
            "size_gb": 4.0,
            "vram_needed": 5.0,
            "mode": "GPU",
            "min_gpu_class": "[x]",
            "quality_rank": 6,
        }
    ]
    texts = _render(PlanModeModal(HOSTILE, plans))
    _assert_literal(texts, f"Hardware Plan: {HOSTILE}")
    _assert_literal(texts, "Q4[/]")
    _assert_literal(texts, "[x]")


def test_comparison_modal_renders_hostile_names_literally():
    models = [
        {"name": "a[/]b", "source": "[x]", "fit": "[bold green]Perfect[/bold green]"},
        {"name": "c[link=x]d", "source": "HF", "mode": "[green]GPU[/green]"},
    ]
    texts = _render(ComparisonModal(models))
    _assert_literal(texts, "a[/]b")
    _assert_literal(texts, "c[link=x]d")
    _assert_literal(texts, "[x]")
    assert any("Perfect" in text and "[bold" not in text for text in texts)
