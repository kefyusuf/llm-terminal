"""Tests for theme system."""

import asyncio

from llm_model_explorer.terminal_ui.themes import THEME_NAMES, THEMES, get_theme, next_theme


class TestThemes:
    def test_all_themes_have_required_fields(self):
        for name, theme in THEMES.items():
            assert theme.name == name
            assert theme.primary.startswith("#")
            assert theme.background.startswith("#")
            assert theme.text.startswith("#")

    def test_default_theme_exists(self):
        assert "default" in THEMES

    def test_at_least_five_themes(self):
        assert len(THEMES) >= 5


class TestGetTheme:
    def test_returns_correct_theme(self):
        theme = get_theme("dracula")
        assert theme.name == "dracula"

    def test_unknown_name_returns_default(self):
        theme = get_theme("nonexistent")
        assert theme.name == "default"


class TestNextTheme:
    def test_cycles_through_themes(self):
        current = THEME_NAMES[0]
        nxt = next_theme(current)
        assert nxt == THEME_NAMES[1]

    def test_wraps_around(self):
        last = THEME_NAMES[-1]
        nxt = next_theme(last)
        assert nxt == THEME_NAMES[0]

    def test_unknown_returns_first(self):
        nxt = next_theme("nonexistent")
        assert nxt == THEME_NAMES[0]


class TestThemeCss:
    def test_css_vars(self):
        theme = get_theme("dracula")
        vars = theme.css_vars
        assert "$primary" in vars
        assert vars["$primary"] == "#bd93f9"
        assert vars["$text-muted"] == theme.text_muted
        assert vars["$info"] == theme.info

    def test_to_textual_theme_mapping(self):
        theme = get_theme("dracula").to_textual_theme()
        assert theme.name == "dracula"
        assert theme.primary == "#bd93f9"
        assert theme.background == "#282a36"
        assert theme.foreground == "#f8f8f2"
        assert theme.variables["text-muted"] == "#a0baff"


def test_configured_theme_applies_at_startup_and_cycles_cleanly(monkeypatch):
    from llm_model_explorer import config
    from llm_model_explorer.tui_app import AIModelViewer

    monkeypatch.setattr(config.settings, "theme", "dracula")

    async def run():
        app = AIModelViewer()
        async with app.run_test(size=(120, 40)) as pilot:
            assert app.theme == "dracula"
            app.action_cycle_theme()
            after_first = app.theme
            await pilot.pause()
            sources_after_first = len(app.stylesheet.source)
            app.action_cycle_theme()
            app.action_cycle_theme()
            app.action_cycle_theme()
            await pilot.pause()
            assert after_first == next_theme("dracula")
            assert app.theme == next_theme(next_theme(next_theme(after_first)))
            # Cycling swaps variables; stylesheet sources must not keep growing.
            assert len(app.stylesheet.source) == sources_after_first

    asyncio.run(run())
