"""Theme definitions for AI Model Explorer.

Provides color theme presets registered as Textual themes: the configured
theme (`AIMODEL_THEME`, via `config.settings.theme`) applies at startup and
the ``t`` key cycles cleanly by assigning `App.theme` — no stylesheet
sources accumulate (#191). UI CSS references the semantic variables
($background, $surface, $text, $text-muted, $primary, $secondary, $success,
$warning, $error, $info) instead of hardcoded hex values.
"""

from __future__ import annotations

from dataclasses import dataclass

from textual.theme import Theme as TextualTheme


@dataclass(frozen=True)
class Theme:
    """Color theme with semantic color slots for UI components."""

    name: str
    primary: str  # Main accent color (buttons, highlights)
    secondary: str  # Secondary accent (headers, links)
    background: str  # App background
    surface: str  # Panel/card background
    text: str  # Primary text color
    text_muted: str  # Secondary/muted text
    success: str  # Fit/perfect indicators
    warning: str  # Partial/fit indicators
    error: str  # No fit/error indicators
    info: str  # Informational highlights

    @property
    def css_vars(self) -> dict[str, str]:
        """Return CSS variable overrides for Textual styling."""
        return {
            "$primary": self.primary,
            "$secondary": self.secondary,
            "$background": self.background,
            "$surface": self.surface,
            "$text": self.text,
            "$text-muted": self.text_muted,
            "$success": self.success,
            "$warning": self.warning,
            "$error": self.error,
            "$info": self.info,
        }

    def to_textual_theme(self) -> TextualTheme:
        """Convert this preset to a Textual theme (register via `App.register_theme`)."""
        return TextualTheme(
            name=self.name,
            primary=self.primary,
            secondary=self.secondary,
            warning=self.warning,
            error=self.error,
            success=self.success,
            foreground=self.text,
            background=self.background,
            surface=self.surface,
            panel=self.surface,
            variables={
                "text-muted": self.text_muted,
                "info": self.info,
            },
        )


THEMES: dict[str, Theme] = {
    "default": Theme(
        name="default",
        primary="#00d4aa",
        secondary="#7c3aed",
        background="#0f172a",
        surface="#1e293b",
        text="#e2e8f0",
        text_muted="#94a3b8",
        success="#4fe08a",
        warning="#f2c46d",
        error="#ff7f8f",
        info="#7edfff",
    ),
    "dracula": Theme(
        name="dracula",
        primary="#bd93f9",
        secondary="#ff79c6",
        background="#282a36",
        surface="#44475a",
        text="#f8f8f2",
        # Lightened for WCAG AA (>=4.5:1) against surface/background (#191).
        text_muted="#a0baff",
        success="#50fa7b",
        warning="#f1fa8c",
        error="#ff5555",
        info="#8be9fd",
    ),
    "nord": Theme(
        name="nord",
        primary="#88c0d0",
        secondary="#81a1c1",
        background="#2e3440",
        surface="#3b4252",
        text="#eceff4",
        text_muted="#d8dee9",
        success="#a3be8c",
        warning="#ebcb8b",
        error="#bf616a",
        info="#8fbcbb",
    ),
    "solarized": Theme(
        name="solarized",
        primary="#268bd2",
        secondary="#b58900",
        background="#002b36",
        surface="#073642",
        text="#fdf6e3",
        text_muted="#93a1a1",
        success="#859900",
        warning="#b58900",
        error="#dc322f",
        info="#2aa198",
    ),
    "monokai": Theme(
        name="monokai",
        primary="#a6e22e",
        secondary="#f92672",
        background="#272822",
        surface="#3e3d32",
        text="#f8f8f2",
        # Lightened for WCAG AA (>=4.5:1) against surface/background (#191).
        text_muted="#b6af92",
        success="#a6e22e",
        warning="#e6db74",
        error="#f92672",
        info="#66d9ef",
    ),
}

THEME_NAMES: list[str] = list(THEMES.keys())


def get_theme(name: str) -> Theme:
    """Return a theme by name, falling back to 'default'."""
    return THEMES.get(name, THEMES["default"])


def next_theme(current: str) -> str:
    """Return the next theme name in the cycle."""
    try:
        idx = THEME_NAMES.index(current)
        return THEME_NAMES[(idx + 1) % len(THEME_NAMES)]
    except ValueError:
        return THEME_NAMES[0]
