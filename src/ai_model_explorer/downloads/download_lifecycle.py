"""Helpers for download lifecycle state and error handling."""

from __future__ import annotations

import re
import shlex
import subprocess
from collections.abc import Callable
from typing import Any

from .download_status import is_active_state


def should_cancel_before_delete(delete_data: bool, state: str) -> bool:
    """Return ``True`` when an active job should be canceled before delete."""
    return bool(delete_data and is_active_state(state))


# Ollama model references: an optional namespace, a name and an optional tag,
# e.g. ``llama3``, ``qwen2.5-coder:7b`` or ``user/model:latest``. The first
# character of each part is alphanumeric, so a name can never look like a flag.
_OLLAMA_MODEL_RE = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}"
    r"(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,127})?"
    r"(?::[A-Za-z0-9][A-Za-z0-9._-]{0,127})?"
)


def is_valid_ollama_model_name(name: object) -> bool:
    """Return whether ``name`` is a plain Ollama model reference safe to pass to the CLI."""
    return isinstance(name, str) and _OLLAMA_MODEL_RE.fullmatch(name) is not None


def ollama_run_command(name: str) -> str:
    """Return a copyable ``ollama run`` command with the model name shell-quoted."""
    return f"ollama run {shlex.quote(name)}"


def remove_ollama_model(name: str, timeout: float = 10) -> str:
    """Remove local Ollama model data via the CLI; return a user-facing detail.

    Tries ``ollama rm <name>``, then falls back to ``<name>:latest``, matching
    the tracker's previous inline behavior. Callers must validate the name
    with :func:`is_valid_ollama_model_name` first.
    """
    try:
        result = subprocess.run(
            ["ollama", "rm", name], capture_output=True, text=True, timeout=timeout
        )
        if result.returncode == 0:
            return f"Deleted model data: {name}"
        fallback = f"{name.split(':', 1)[0]}:latest"
        result2 = subprocess.run(
            ["ollama", "rm", fallback], capture_output=True, text=True, timeout=timeout
        )
        if result2.returncode == 0:
            return f"Deleted model data: {name}:latest"
        return f"Could not delete model data: {result2.stderr.strip()}"
    except subprocess.TimeoutExpired:
        return f"Timeout deleting model data: {name}"
    except Exception as exc:
        return f"Delete model data error: {exc}"


def should_delete_ollama_data(delete_data: bool, source: str, model_name: str) -> bool:
    """Return ``True`` when local Ollama model files should be removed."""
    return bool(delete_data and source == "ollama" and model_name)


def entry_identity_keys(entry: dict[str, Any] | None) -> tuple[str, str]:
    """Return normalized source/name identity keys from a registry entry."""
    if entry is None:
        return "", ""
    source_key = str(entry.get("source", "")).strip().lower()
    name_key = str(entry.get("name", "")).strip().lower()
    return source_key, name_key


def reset_results_download_state(
    all_results: list[dict[str, Any]],
    *,
    target_id: str,
    source_key: str,
    name_key: str,
    target_id_for_item: Callable[[dict[str, Any]], str],
) -> int:
    """Reset matching result entries to idle download state.

    Returns number of rows updated.
    """
    updated = 0
    for item in all_results:
        item_target = target_id_for_item(item)
        if item_target == target_id:
            item["download_state"] = "idle"
            item["download_label"] = "Idle"
            item["download_detail"] = ""
            updated += 1
            continue
        if (
            source_key
            and name_key
            and str(item.get("source", "")).strip().lower() == source_key
            and str(item.get("name", "")).strip().lower() == name_key
        ):
            item["download_state"] = "idle"
            item["download_label"] = "Idle"
            item["download_detail"] = ""
            updated += 1
    return updated


def upsert_download_registry_entry(
    registry: dict[str, dict[str, Any]],
    *,
    target_id: str,
    model: dict[str, Any] | None,
    state: str | None,
    label: str | None,
    detail: str | None,
    now: float,
) -> None:
    """Insert or update a download registry entry in-place."""
    existing = registry.get(target_id, {})
    source = existing.get("source", "-")
    publisher = existing.get("publisher", "-")
    name = existing.get("name", target_id)

    if model is not None:
        source = model.get("source", source)
        publisher = model.get("publisher", publisher)
        name = model.get("name", name)

    registry[target_id] = {
        "target_id": target_id,
        "source": source,
        "publisher": publisher,
        "name": name,
        "created_at": existing.get("created_at", now),
        "state": state if state is not None else existing.get("state", "idle"),
        "label": label if label is not None else existing.get("label", "Idle"),
        "detail": detail if detail is not None else existing.get("detail", ""),
        "updated_at": now,
    }


def trim_download_registry(registry: dict[str, dict[str, Any]], limit: int) -> None:
    """Trim oldest download registry entries to keep at most *limit* items."""
    if len(registry) <= limit:
        return
    sorted_keys = sorted(registry, key=lambda key: registry[key].get("updated_at", 0))
    for key in sorted_keys[: len(registry) - limit]:
        registry.pop(key, None)
