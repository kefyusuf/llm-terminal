"""Reusable widgets for the AI Model Explorer TUI."""

from __future__ import annotations

from textual.widgets import Static


class SystemInfoWidget(Static):
    """Header widget displaying live CPU, RAM, GPU VRAM, and Ollama status."""

    def update_info(self, specs, ollama_running):
        """Re-render the widget with fresh hardware *specs* and Ollama running state."""
        gpu_color = "#f0ef8a" if specs["has_gpu"] else "#ff7f8f"
        ollama_status = "checking" if ollama_running is None else (
            "[bold #4fe08a]running[/bold #4fe08a]"
            if ollama_running
            else "[bold #ff7f8f]stopped[/bold #ff7f8f]"
        )
        text = (
            f"[#a2b8ef]CPU:[/#a2b8ef] {specs['cpu_name']} ({specs['cpu_cores']} cores)  "
            f"| [#a2b8ef]RAM:[/#a2b8ef] [bold #7edfff]{specs['ram_free']:.1f} GB avail[/bold #7edfff] / {specs['ram_total']:.1f} GB  "
            f"| [#a2b8ef]GPU:[/#a2b8ef] [{gpu_color}]{specs['gpu_name']} ({specs['vram_free']:.1f} GB)[/{gpu_color}]  "
            f"| [#a2b8ef]Ollama:[/#a2b8ef] {ollama_status}"
        )
        self.update(text)
