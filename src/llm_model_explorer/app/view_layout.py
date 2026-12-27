"""Viewer styling, view modes, themes, and debounced resize handling."""

from textual.containers import Horizontal, Vertical
from textual.css.query import NoMatches
from textual.widgets import (
    Checkbox,
    DataTable,
    Footer,
    Input,
    Label,
    Static,
)

from llm_model_explorer.core.logging_ import get_logger
from llm_model_explorer.terminal_ui.themes import THEMES, get_theme, next_theme

logger = get_logger(__name__)


VIEWER_CSS = """
    Screen { layout: vertical; padding: 1; background: $background; }
    SystemInfoWidget {
        height: 3;
        border: round $boost;
        background: $surface;
        color: $text;
        padding: 0 1;
        content-align: center middle;
        margin-bottom: 1;
    }
    Input {
        width: 100%;
        margin-bottom: 0;
        background: $surface;
        color: $text;
        border: round $boost;
    }
    #search-filters-row { height: 3; margin-bottom: 1; }
    #search-panel { width: 34%; min-width: 28; margin-right: 1; height: 3; }
    #provider-panel { width: 22; margin-right: 1; height: 3; }
    #use-case-panel { width: 1fr; height: 3; }
    #search-input { height: 3; }
    #provider-select, #use-case-select { width: 100%; height: 3; }
    #gem-toggle {
        margin-top: 1;
        margin-bottom: 1;
        height: auto;
        padding: 0 1;
        background: transparent;
        border: none;
        color: $text-muted;
    }
    #results-meta {
        margin-bottom: 1;
        color: $text-muted;
        text-style: bold;
    }
    #compact-chipbar {
        height: 1;
        margin-bottom: 1;
        color: $text-muted;
        text-style: bold;
    }
    #results-table {
        scrollbar-gutter: stable;
        height: 2fr;
        min-height: 15;
        border: round $boost;
        background: $background;
        color: $text;
        overflow-x: hidden;
    }
    #results-table .datatable--header {
        overflow-x: hidden;
    }
    #results-table .datatable--header:first-of-type {
        min-width: 8;
        padding-left: 1;
    }
    #pagination-controls {
        height: 3;
        margin-top: 1;
        margin-bottom: 1;
        align: center middle;
        width: 100%;
    }
    #pagination-controls Button {
        margin: 0 1;
        min-width: 12;
        width: auto;
    }
    #page-indicator {
        color: $info;
        text-style: bold;
        padding: 0 1;
        min-width: 18;
        text-align: center;
        content-align: center middle;
        width: auto;
    }
    .hidden {
        display: none;
    }
    .datatable--header { background: $surface; color: $info; text-style: bold; }
    .datatable--cursor { background: $primary; color: #ffffff; text-style: bold; }
    .datatable--fixed-cursor { background: $primary; color: #ffffff; text-style: bold; }
    .datatable--odd-row { background: $panel; }
    .datatable--even-row { background: $surface; }
    #downloads-label { margin-top: 1; color: $text; }
    #downloads-debug { color: $text-muted; margin-bottom: 1; }
    #download-history-table {
        height: 6;
        min-height: 4;
        border: round $boost;
        background: $background;
        color: $text;
    }
    #download-history-table .datatable--cursor {
        background: $boost;
    }
    .action-cancel {
        color: $warning;
        text-style: bold;
    }
    .action-delete {
        color: $error;
        text-style: bold;
    }
    #status-bar { height: 1; color: $text-muted; margin-top: 1; }
    Footer { background: $surface; color: $text; }
    """


class LayoutController:
    """Own view mode, color theme, and debounced resize reflow."""

    def __init__(self, app, *, ui_mode: str, theme: str):
        self.app = app
        self.ui_mode = ui_mode
        self.compact_mode = ui_mode == "compact"
        self.color_theme = get_theme(theme).name
        self._resize_timer = None
        self._resize_generation = 0
        self._register_themes()
        self.apply_theme(self.color_theme)

    def _register_themes(self) -> None:
        for preset in THEMES.values():
            try:
                self.app.register_theme(preset.to_textual_theme())
            except Exception:
                logger.warning("Failed to register theme {}", preset.name)

    def apply_theme(self, name: str) -> None:
        """Apply a registered theme by name (startup value and `t` cycling share this)."""
        theme = get_theme(name)
        self.color_theme = theme.name
        try:
            self.app.theme = theme.name
        except Exception:
            logger.warning("Failed to apply theme {}", theme.name)

    def apply_ui_mode(self) -> None:
        app = self.app
        try:
            results_table = app.query_one("#results-table", DataTable)
            downloads_label = app.query_one("#downloads-label", Label)
            downloads_debug = app.query_one("#downloads-debug", Static)
            download_table = app.query_one("#download-history-table", DataTable)
            gem_toggle = app.query_one("#gem-toggle", Checkbox)
            compact_chipbar = app.query_one("#compact-chipbar", Static)
            search_input = app.query_one("#search-input", Input)
            search_row = app.query_one("#search-filters-row", Horizontal)
            search_panel = app.query_one("#search-panel", Vertical)
            pagination_controls = app.query_one("#pagination-controls", Horizontal)
            results_meta = app.query_one("#results-meta", Static)
            footer = app.query_one(Footer)
        except Exception:
            logger.debug("UI mode widgets not yet mounted, skipping apply")
            return

        compact = self.compact_mode
        comfortable_display = "none" if compact else "block"
        results_table.styles.height = "3fr" if compact else "2fr"
        gem_toggle.styles.display = comfortable_display
        compact_chipbar.styles.display = "block" if compact else "none"
        for widget in (
            results_meta,
            pagination_controls,
            downloads_label,
            downloads_debug,
            download_table,
            footer,
        ):
            widget.styles.display = comfortable_display
        search_row.styles.height = "3"
        search_panel.styles.width = "30%" if compact else "34%"
        search_panel.styles.height = "3"
        search_input.styles.height = "3"
        search_input.placeholder = (
            "Press / to search..."
            if compact
            else "Press / to search Ollama models (e.g., qwen, llama)"
        )
        app.table.update_meta(results_table.row_count)

    def toggle_view_mode(self) -> None:
        self.compact_mode = not self.compact_mode
        self.ui_mode = "compact" if self.compact_mode else "comfortable"
        self.apply_ui_mode()
        self.app.table.configure_columns(force=True, refresh_rows=True)
        if self.compact_mode:
            self.app.status.update(
                "View mode: compact. Keys: p provider, u use, s sort, f fit, h gems, [/] page."
            )
        else:
            self.app.status.update("View mode: comfortable")

    def schedule_reflow(self) -> None:
        self._resize_generation += 1
        generation = self._resize_generation
        if self._resize_timer is not None:
            try:
                self._resize_timer.stop()
            except Exception:
                logger.debug("Resize reflow timer already stopped")
        self._resize_timer = self.app.set_timer(0.16, lambda: self.apply_reflow(generation))

    def apply_reflow(self, generation: int) -> None:
        """Reflow columns unless a newer resize superseded this one or the table unmounted."""
        if generation != self._resize_generation:
            return
        self._resize_timer = None
        try:
            self.app.query_one("#results-table", DataTable)
        except NoMatches:
            return
        self.app.table.configure_columns(refresh_rows=True)

    def cycle_theme(self) -> None:
        # Assigning App.theme swaps CSS variables in place; unlike the old
        # add_source approach, repeated cycling never accumulates sources.
        self.apply_theme(next_theme(self.color_theme))
        self.app.status.update(f"Theme: {self.color_theme}")

