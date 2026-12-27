"""Rich-markup presentation for download states (app layer only, #194).

Plain state logic (labels, active-state checks, service-status mapping)
lives in `llm_model_explorer.downloads.download_status`; the markup
rendering of those states belongs to the TUI and lives here.
"""

from __future__ import annotations

from llm_model_explorer.downloads.download_status import normalize_state

STATE_MARKUP = {
    "idle": "[grey50]Idle[/grey50]",
    "queued": "[cyan]Queued[/cyan]",
    "downloading": "[yellow]Downloading[/yellow]",
    "running": "[yellow]Running[/yellow]",
    "canceling": "[orange]Canceling[/orange]",
    "completed": "[green]Completed[/green]",
    "failed": "[red]Failed[/red]",
    "interrupted": "[yellow]Interrupted[/yellow]",
    "cancelled": "[yellow]Canceled[/yellow]",
}


def state_markup_from_state_and_label(
    state: str | None,
    label: str | None = None,
    *,
    unknown_is_external: bool = False,
) -> str:
    """Return Rich markup text for a state/label pair."""
    normalized_state = normalize_state(state)
    if normalized_state in STATE_MARKUP:
        return STATE_MARKUP[normalized_state]

    normalized_label = str(label or "").strip().lower()
    if "completed" in normalized_label or "done" in normalized_label:
        return STATE_MARKUP["completed"]
    if "failed" in normalized_label or "error" in normalized_label:
        return STATE_MARKUP["failed"]
    if "cancel" in normalized_label:
        return STATE_MARKUP["cancelled"]
    if "download" in normalized_label or "pull" in normalized_label:
        return STATE_MARKUP["downloading"]
    if "queue" in normalized_label:
        return STATE_MARKUP["queued"]

    if unknown_is_external:
        return "[red]![/red] External"
    return STATE_MARKUP["idle"]
