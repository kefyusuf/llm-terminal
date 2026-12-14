"""Download lifecycle manager — owns registry, job sync, and poll state."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

from core.utils import extract_download_progress
from downloads.download_history import (
    action_label_for_entry,
)
from downloads.download_lifecycle import (
    entry_identity_keys,
    is_valid_ollama_model_name,
    should_cancel_before_delete,
    should_delete_ollama_data,
    trim_download_registry,
    upsert_download_registry_entry,
)
from downloads.download_manager import download_target_id
from downloads.download_status import (
    is_active_state,
    label_for_state,
    map_service_job_status,
    state_markup_from_state_and_label,
)
from downloads.manager import DownloadManager
from providers.capabilities import get_all_provider_capabilities

_DOWNLOAD_POLL_ERRORS = (OSError, ValueError, RuntimeError)


def _provider_slug_for_source(source: Any) -> str | None:
    """Resolve model source text to a canonical provider slug."""
    normalized = str(source or "").strip().lower()
    if normalized == "hf":
        return "huggingface"

    for slug, capabilities in get_all_provider_capabilities().items():
        if normalized in {slug.lower(), capabilities.display_name.lower()}:
            return slug
    return None


def _source_is_downloadable(source: Any) -> bool:
    """Return whether canonical provider metadata permits downloads."""
    slug = _provider_slug_for_source(source)
    if slug is None:
        return False
    return get_all_provider_capabilities()[slug].downloadable


def _download_poll_failure_status(exc: Exception) -> str:
    """Return a stable user-facing status for expected history read failures."""
    suffix = "showing last known download state."
    if isinstance(exc, TimeoutError):
        return f"Download status refresh timed out; {suffix}"
    if isinstance(exc, OSError):
        return f"Download history is unavailable; {suffix}"
    if isinstance(exc, ValueError):
        return f"Download history contains invalid status data; {suffix}"
    return f"Download manager is unavailable; {suffix}"


_INVALID_OLLAMA_NAME_MESSAGE = "Model data was kept: the name is not a valid Ollama model name."


class DownloadTracker:
    """Manages download registry, job lifecycle, and polling state.

    Owns all download-related state and provides methods for the UI layer
    to delegate operations to.
    """

    def __init__(
        self,
        *,
        update_status: Callable[[str], None],
        refresh_table: Callable[[], None],
        refresh_download_history_table: Callable[[], None],
        request_download_history_refresh: Callable[[bool], None],
        render_download_debug: Callable[[Any, Any], None],
        find_model_by_target_id: Callable[[str], dict | None],
        history_limit: int = 50,
        history_refresh_interval: float = 0.9,
        backend_manager: DownloadManager | None = None,
    ):
        self._backend_manager = backend_manager
        self._backend_lock = threading.Lock()
        self._closed = False
        self._update_status = update_status
        self._refresh_table = refresh_table
        self._refresh_download_history_table = refresh_download_history_table
        self._request_download_history_refresh = request_download_history_refresh
        self._render_download_debug = render_download_debug
        self._find_model_by_target_id = find_model_by_target_id

        self.download_registry: dict[str, dict] = {}
        # Guards registry mutation/iteration: workers (delete/sync) mutate
        # while the UI thread iterates for tables/panels (#191).
        self._registry_lock = threading.RLock()
        self.active_downloads: set[str] = set()
        self._download_poll_running = False
        self._synced_once = False
        self._poll_error_status: str | None = None
        self._pending_poll_status: str | None = None
        self.last_download_history_refresh_at = 0.0
        self.download_history_refresh_pending = False
        self.download_history_limit = history_limit
        self.download_history_refresh_interval = history_refresh_interval

    @property
    def backend(self) -> DownloadManager:
        with self._backend_lock:
            if self._closed:
                raise RuntimeError("Download manager is closed")
            if self._backend_manager is None:
                self._backend_manager = DownloadManager()
            return self._backend_manager

    def shutdown(self) -> None:
        with self._backend_lock:
            self._closed = True
            backend = self._backend_manager
        if backend is not None:
            backend.shutdown()

    def preview_job(self, model):
        return self.backend.preview_job(model)

    def _record_entry(self, target_id, model=None, state=None, label=None, detail=None):
        if model is None:
            model = self._find_model_by_target_id(target_id)
        now = time.time()
        with self._registry_lock:
            upsert_download_registry_entry(
                self.download_registry,
                target_id=target_id,
                model=model,
                state=state,
                label=label,
                detail=detail,
                now=now,
            )
            trim_download_registry(self.download_registry, self.download_history_limit)

    def set_download_state(
        self,
        target_id,
        state,
        label,
        detail,
        model=None,
        refresh_results=True,
        refresh_history=True,
    ):
        self._record_entry(target_id, model=model, state=state, label=label, detail=detail)
        model = self._find_model_by_target_id(target_id)
        if model and refresh_results:
            model["download_state"] = state
            model["download_label"] = label
            model["download_detail"] = detail
            self._refresh_table()
        elif model:
            model["download_state"] = state
            model["download_label"] = label
            model["download_detail"] = detail
        if refresh_history:
            self._request_download_history_refresh(False)

    def download_cell_text(self, model):
        state = model.get("download_state", "idle")
        if state in {"downloading", "running"}:
            progress = extract_download_progress(str(model.get("download_detail") or ""))
            if progress is not None:
                return f"[yellow]{progress}%[/yellow]"
        return state_markup_from_state_and_label(state, model.get("download_label"))

    def status_text_from_state(self, state, label=None):
        return state_markup_from_state_and_label(state, label, unknown_is_external=True)

    def sync_jobs(self, force=False, jobs=None):
        if jobs is None:
            try:
                jobs = self.backend.list_jobs(
                    limit=self.download_history_limit,
                )
            except _DOWNLOAD_POLL_ERRORS as exc:
                self._update_status(_download_poll_failure_status(exc))
                return False

        running_targets = set()
        for job in jobs:
            target_id = job.get("target_id")
            if not target_id:
                continue
            target_id = download_target_id(
                {
                    "source": job.get("source", "unknown"),
                    "id": target_id.split(":", maxsplit=1)[1] if ":" in target_id else target_id,
                }
            )
            mapped_status = map_service_job_status(
                job.get("status", "idle"),
                cancel_requested=bool(job.get("cancel_requested")),
                detail=job.get("detail", ""),
            )
            label = label_for_state(mapped_status)
            provider_detail = str(job.get("detail") or "")
            progress = str(job.get("progress") or "")
            detail = provider_detail
            if progress and progress not in provider_detail:
                detail = " | ".join(part for part in (provider_detail, progress) if part)
            self._record_entry(
                target_id,
                model={
                    "source": job.get("source", "-"),
                    "publisher": job.get("publisher", "-"),
                    "name": job.get("name", target_id),
                },
                state=mapped_status,
                label=label,
                detail=detail,
            )
            with self._registry_lock:
                self.download_registry[target_id]["created_at"] = job.get(
                    "created_at",
                    self.download_registry[target_id].get("created_at", time.time()),
                )
                self.download_registry[target_id]["updated_at"] = job.get(
                    "updated_at",
                    self.download_registry[target_id].get("updated_at", time.time()),
                )
            if is_active_state(mapped_status):
                running_targets.add(target_id)

        self.active_downloads = running_targets
        self._synced_once = True
        return True

    def ensure_download_fields(self, all_results: list[dict]) -> bool:
        changed = False
        for item in all_results:
            target_id = download_target_id(item)
            entry = self.download_registry.get(target_id)
            if entry is None:
                source_key = str(item.get("source", "")).strip().lower()
                name_key = str(item.get("name", "")).strip().lower()
                with self._registry_lock:
                    candidates = list(self.download_registry.values())
                for value in candidates:
                    if (
                        str(value.get("source", "")).strip().lower() == source_key
                        and str(value.get("name", "")).strip().lower() == name_key
                    ):
                        entry = value
                        break
            if entry:
                next_state = entry.get("state", "idle")
                next_label = entry.get("label", "Idle")
                if (
                    item.get("download_state") != next_state
                    or item.get("download_label") != next_label
                    or item.get("download_detail") != entry.get("detail", "")
                ):
                    changed = True
                item["download_state"] = next_state
                item["download_label"] = next_label
                item["download_detail"] = entry.get("detail", "")
            else:
                if item.get("download_state") not in {None, "idle"}:
                    changed = True
                item.setdefault("download_state", "idle")
                item.setdefault("download_label", "Idle")
                item.setdefault("download_detail", "")
        return changed

    def refresh_history_table(self, registry: dict[str, dict]):
        with self._registry_lock:
            snapshot = list(registry.values())
        entries = sorted(
            snapshot,
            key=lambda item: (
                item.get("created_at", 0),
                item.get("target_id", ""),
            ),
            reverse=True,
        )
        rows = []
        for entry in entries[: self.download_history_limit]:
            target_id = entry.get("target_id", "-")
            action_btn = action_label_for_entry(entry)
            rows.append(
                {
                    "source": entry.get("source", "-"),
                    "publisher": entry.get("publisher", "-"),
                    "name": entry.get("name", "-"),
                    "state": entry.get("state", "idle"),
                    "label": entry.get("label", "Idle"),
                    "detail": entry.get("detail", ""),
                    "action": action_btn,
                    "key": target_id,
                }
            )
        return rows

    def request_history_refresh(self, force=False):
        now = time.monotonic()
        if force or (
            now - self.last_download_history_refresh_at >= self.download_history_refresh_interval
        ):
            self.last_download_history_refresh_at = now
            self.download_history_refresh_pending = False
            return True
        self.download_history_refresh_pending = True
        return False

    def can_poll(self, modal_poll_pause_count: int, force: bool) -> bool:
        if modal_poll_pause_count > 0 and not force:
            return False
        return force or not self._download_poll_running

    def should_poll(self, force: bool) -> bool:
        """Skip the periodic DB poll while idle once state has synced (#191).

        Before the first successful sync, or while anything is active,
        polling proceeds. `force` (modal resume, explicit refresh) always
        polls. Download start/cancel syncs directly, bypassing this gate.
        """
        return force or not self._synced_once or bool(self.active_downloads)

    def set_poll_running(self, running: bool):
        self._download_poll_running = running

    def _record_poll_status_transition(self, error_status: str | None) -> None:
        """Queue one user-visible message when poll error state changes."""
        previous = self._poll_error_status
        self._poll_error_status = error_status
        if error_status is not None:
            if error_status != previous:
                self._pending_poll_status = error_status
            return
        if previous is not None:
            self._pending_poll_status = "Download status refresh restored."

    def take_poll_status_message(self) -> str | None:
        """Consume the next deduplicated poll status message for the UI thread."""
        message = self._pending_poll_status
        self._pending_poll_status = None
        return message

    def poll_jobs(self):
        jobs = None
        debug = None
        health = None
        try:
            jobs = self.backend.list_jobs(
                limit=self.download_history_limit,
            )
        except _DOWNLOAD_POLL_ERRORS as exc:
            jobs = None
            self._record_poll_status_transition(_download_poll_failure_status(exc))
        else:
            self._record_poll_status_transition(None)

        try:
            debug = self.backend.get_active_download_debug()
        except _DOWNLOAD_POLL_ERRORS:
            health = None
        return jobs, debug, health

    def cancel_download(self, model):
        target_id = download_target_id(model)
        try:
            response = self.backend.cancel_job(target_id)
            _ = response.get("job")
            return True, f"Cancel requested: {model.get('name', target_id)}"
        except Exception as exc:
            return False, f"Failed to cancel download: {exc}"

    def start_download(self, model):
        source = model.get("source")
        if not _source_is_downloadable(source):
            label = str(source or "this provider").strip() or "this provider"
            return False, f"Downloads are not supported for {label}."
        target_id = download_target_id(model)
        try:
            response = self.backend.create_job(model)
            if not isinstance(response, dict) or type(response.get("queued")) is not bool:
                return False, (
                    "Download manager returned an invalid queue response. "
                    "Check download history before retrying."
                )
            queued = response["queued"]
            if queued:
                return True, f"Download queued: {model.get('name', target_id)}"
            return True, f"Download already active: {model.get('name', target_id)}"
        except Exception as exc:
            return False, f"Failed to queue download: {exc}"

    def delete_entry(self, target_id, delete_data=False):
        entry = self.download_registry.get(target_id)
        source = entry.get("source", "").lower() if entry else ""
        model_name = entry.get("name", "") if entry else ""
        state = entry.get("state", "idle") if entry else "idle"
        messages = []

        if should_cancel_before_delete(delete_data, state):
            try:
                self.backend.cancel_job(target_id)
                deadline = time.monotonic() + 4
                while True:
                    latest = next((job for job in self.backend.list_jobs(limit=1000)
                                   if job.get("target_id") == target_id), None)
                    if latest and latest.get("status") not in {"queued", "running"}:
                        break
                    if time.monotonic() >= deadline:
                        return False, "Cancellation is still pending; data was preserved.", None, None
                    time.sleep(0.1)
                messages.append(f"Download canceled: {model_name}")
            except Exception as e:
                return False, f"Could not confirm cancellation: {e}", None, None

        if should_delete_ollama_data(delete_data, source, model_name) and not (
            is_valid_ollama_model_name(model_name)
        ):
            messages.append(_INVALID_OLLAMA_NAME_MESSAGE)
        elif should_delete_ollama_data(delete_data, source, model_name):
            import subprocess

            try:
                result = subprocess.run(
                    ["ollama", "rm", model_name],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if result.returncode == 0:
                    messages.append(f"Deleted model data: {model_name}")
                else:
                    result2 = subprocess.run(
                        ["ollama", "rm", f"{model_name.split(':', 1)[0]}:latest"],
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    if result2.returncode == 0:
                        messages.append(f"Deleted model data: {model_name}:latest")
                    else:
                        messages.append(f"Could not delete model data: {result2.stderr.strip()}")
            except subprocess.TimeoutExpired:
                messages.append(f"Timeout deleting model data: {model_name}")
            except Exception as e:
                messages.append(f"Delete model data error: {e!s}")

        try:
            if delete_data and source == "hugging face":
                self.backend.delete_job(target_id, delete_data=True)
            else:
                self.backend.delete_job(target_id)
        except Exception as exc:
            return False, f"Failed to delete download entry: {exc}", None, None

        with self._registry_lock:
            deleted_entry = self.download_registry.pop(target_id, None)
        source_key, name_key = entry_identity_keys(deleted_entry)
        message = "Download entry deleted."
        if delete_data and source == "hugging face":
            message = "Selected managed file and entry deleted; SDK cache files were retained."
        elif _INVALID_OLLAMA_NAME_MESSAGE in messages:
            message = f"Download entry deleted. {_INVALID_OLLAMA_NAME_MESSAGE}"
        return True, message, (source_key, name_key), target_id
