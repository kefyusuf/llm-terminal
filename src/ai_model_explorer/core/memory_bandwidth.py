"""Local memory-bandwidth probe (pure stdlib, cross-platform).

CPU-mode LLM decode is bound by system memory bandwidth, not GPU bandwidth.
This measures achievable memory *copy* bandwidth with ``ctypes.memmove``
(C-level memcpy, no third-party dependency), which is a conservative proxy
for the read bandwidth that decode actually uses. The buffer is larger than
a typical L3 cache so the probe reads RAM rather than cache.

The result is a heuristic input to the speed estimate (provenance stays
``heuristic``/``measured: false``); real per-machine validation belongs to the
calibration loop. The probe fails soft: any error returns ``None`` so callers
fall back to a documented default.
"""

from __future__ import annotations

import ctypes
import os
import time
from concurrent.futures import ThreadPoolExecutor

# Larger than typical L3 (<= ~96 MiB) so the copy streams from RAM, not cache.
_BUFFER_BYTES = 256 * 1024 * 1024
_MAX_THREADS = 8
_ROUNDS = 3


def measure_memory_bandwidth_gb_s(
    buffer_bytes: int = _BUFFER_BYTES,
    max_threads: int = _MAX_THREADS,
    rounds: int = _ROUNDS,
) -> float | None:
    """Return achievable memory copy bandwidth in GB/s, or ``None`` on failure.

    Copies *buffer_bytes* between two buffers across up to *max_threads*
    threads (capped by CPU count), best of *rounds* runs. Copy bandwidth
    (read + write) is a conservative stand-in for decode's read bandwidth.
    """
    try:
        if buffer_bytes <= 0 or rounds <= 0:
            return None
        threads = max(1, min(max_threads, os.cpu_count() or 1))
        src = ctypes.create_string_buffer(buffer_bytes)
        dst = ctypes.create_string_buffer(buffer_bytes)
        # Touch every page so the copy measures steady-state bandwidth.
        ctypes.memset(src, 1, buffer_bytes)
        ctypes.memset(dst, 0, buffer_bytes)
        src_addr = ctypes.addressof(src)
        dst_addr = ctypes.addressof(dst)
        chunk = buffer_bytes // threads
        ranges = [(i * chunk, chunk) for i in range(threads)]

        def copy_range(offset_size: tuple[int, int]) -> None:
            offset, size = offset_size
            ctypes.memmove(dst_addr + offset, src_addr + offset, size)

        best = 0.0
        for _ in range(rounds):
            start = time.perf_counter()
            if threads == 1:
                copy_range(ranges[0])
            else:
                with ThreadPoolExecutor(max_workers=threads) as pool:
                    list(pool.map(copy_range, ranges))
            elapsed = time.perf_counter() - start
            if elapsed > 0:
                best = max(best, (buffer_bytes / 1e9) / elapsed)
        return round(best, 1) if best > 0 else None
    except Exception:
        return None
