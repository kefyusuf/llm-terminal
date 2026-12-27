"""Per-machine speed calibration store (opt-in, measurement-first personal loop).

A calibration entry records a *measured* generation throughput for an exact
``(model, backend, mode)`` on this machine, derived from an opt-in Ollama
calibration report. The speed estimate uses it ONLY for that exact case
(marked measured); other models stay heuristic. There is no extrapolation to
other models and no benchmark corpus — this is a personal measurement loop,
not a claim of universal accuracy.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from llm_model_explorer import config

_SCHEMA_VERSION = 1
_KIND = "speed_calibration"
_STORE_FILENAME = "speed_calibration.json"

# Cached store keyed by path + mtime so enrichment does not re-read per result.
_cache: dict = {"path": None, "mtime": None, "data": {}}


def store_path() -> Path:
    """Return the per-machine calibration store path in the user-data dir."""
    return Path(config.settings.cache_db_path).parent / _STORE_FILENAME


def _entry_key(entry: dict) -> tuple:
    return (entry.get("model"), entry.get("backend"), entry.get("mode"))


def calibration_from_report(report: dict) -> dict:
    """Derive a speed-calibration entry from a measured runtime calibration report.

    Raises ``ValueError`` for reports that are not measured ``runtime_calibration``
    documents or lack a positive measured median throughput / model identity.
    """
    if (
        not isinstance(report, dict)
        or report.get("schema_version") != _SCHEMA_VERSION
        or report.get("kind") != "runtime_calibration"
        or report.get("status") != "measured"
    ):
        raise ValueError("calibration requires a measured runtime_calibration report")
    summary = report.get("summary") or {}
    generation = summary.get("generation_tok_s") or {}
    measured = generation.get("median")
    if not isinstance(measured, (int, float)) or isinstance(measured, bool) or measured <= 0:
        raise ValueError("calibration report has no positive measured median throughput")
    facts = report.get("model_facts") or {}
    model = facts.get("model")
    if not isinstance(model, str) or not model:
        raise ValueError("calibration report has no model identity")
    hardware = report.get("hardware") or {}
    backend = hardware.get("backend") or "cuda"
    mode = (report.get("prediction") or {}).get("mode")
    if not isinstance(mode, str) or not mode:
        raise ValueError("calibration report has no inference mode")
    size_bytes = facts.get("disk_size_bytes")
    size_gb = None
    if isinstance(size_bytes, (int, float)) and not isinstance(size_bytes, bool) and size_bytes > 0:
        size_gb = round(size_bytes / 1024**3, 3)
    workload = report.get("workload") or {}
    return {
        "schema_version": _SCHEMA_VERSION,
        "kind": _KIND,
        "model": model,
        "backend": backend,
        "mode": mode,
        "size_gb": size_gb,
        "measured_tok_s": round(float(measured), 2),
        "workload_context": workload.get("requested_context"),
        "source": "ollama_calibration",
        "measured_at": time.time(),
    }


def _load_store(path: Path) -> dict:
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    if _cache["path"] == str(path) and _cache["mtime"] == mtime:
        return _cache["data"]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    entries = data.get("entries") if isinstance(data, dict) else None
    store: dict = {}
    if isinstance(entries, list):
        for entry in entries:
            if isinstance(entry, dict) and entry.get("kind") == _KIND and entry.get("model"):
                store[_entry_key(entry)] = entry
    _cache.update(path=str(path), mtime=mtime, data=store)
    return store


def load_calibration(model: str, backend: str, mode: str, path: Path | None = None) -> dict | None:
    """Return the calibration entry for an exact ``(model, backend, mode)``, or None."""
    return _load_store(path or store_path()).get((model, backend, mode))


def save_calibration(entry: dict, path: Path | None = None) -> Path:
    """Persist a calibration entry, replacing any prior entry for the same key."""
    if entry.get("kind") != _KIND or not entry.get("model"):
        raise ValueError("invalid speed calibration entry")
    target = path or store_path()
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    entries = data.get("entries") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        entries = []
    key = _entry_key(entry)
    entries = [e for e in entries if not (isinstance(e, dict) and _entry_key(e) == key)]
    entries.append(entry)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps({"schema_version": _SCHEMA_VERSION, "entries": entries}, indent=2),
        encoding="utf-8",
    )
    _cache.update(path=None, mtime=None, data={})  # invalidate cache
    return target
