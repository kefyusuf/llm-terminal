"""Plain download-state logic shared by service and UI layers (no markup, #194)."""

from __future__ import annotations

STATE_LABELS = {
    "idle": "Idle",
    "queued": "Queued",
    "downloading": "Downloading",
    "running": "Running",
    "canceling": "Canceling",
    "completed": "Completed",
    "failed": "Failed",
    "interrupted": "Interrupted",
    "cancelled": "Canceled",
}

ACTIVE_STATES = frozenset({"queued", "downloading", "running", "canceling"})


def normalize_state(value: str | None) -> str:
    """Return a normalized state key used across UI and service layers."""
    state = str(value or "idle").strip().lower()
    if state == "canceled":
        return "cancelled"
    return state


def label_for_state(state: str | None) -> str:
    """Return user-facing label text for a state key."""
    return STATE_LABELS.get(normalize_state(state), "Idle")


def is_active_state(state: str | None) -> bool:
    """Return ``True`` when a state represents an active in-progress job."""
    return normalize_state(state) in ACTIVE_STATES


def map_service_job_status(
    raw_status: str | None,
    *,
    cancel_requested: bool = False,
    detail: str | None = None,
) -> str:
    """Map service job status values to app-facing download states."""
    status = normalize_state(raw_status)
    detail_text = str(detail or "").strip().lower()

    if status == "running":
        if cancel_requested or detail_text.startswith("cancel"):
            return "canceling"
        return "downloading"
    if status in {"queued", "completed", "failed", "cancelled", "canceling", "interrupted"}:
        return status
    return "idle"
