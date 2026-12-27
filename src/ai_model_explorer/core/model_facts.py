"""Runtime declarations and bounded memory scenarios; no rescoring or allocation proof."""
from __future__ import annotations

import json
import re
import time


def _positive(value, maximum=1048576):
    return value if type(value) is int and 0 < value <= maximum else None


def _text(value):
    return value if isinstance(value, str) and 0 < len(value) <= 256 else None


def ollama_model_facts(show, entry, runtime_version):
    info = show.get("model_info") or {}
    info = info if isinstance(info, dict) else {}
    architecture = _text(info.get("general.architecture"))
    if architecture and not re.fullmatch(r"[a-z0-9_]+", architecture):
        architecture = None

    def field(name):
        return _positive(info.get(f"{architecture}.{name}"))

    heads, embedding = field("attention.head_count"), field("embedding_length")
    derived = embedding // heads if heads and embedding and embedding % heads == 0 else None
    key_declared = f"{architecture}.attention.key_length" in info
    value_declared = f"{architecture}.attention.value_length" in info
    details = show.get("details") or {}
    digest = entry.get("digest")
    digest = digest.lower() if isinstance(digest, str) and re.fullmatch(r"[a-fA-F0-9]{64}", digest) else None
    capabilities = show.get("capabilities") or []
    return {"schema_version": 1, "kind": "model_facts", "model": _text(entry.get("name")),
            "model_digest": digest, "architecture": architecture,
            "declared_supported_context": field("context_length"), "layers": field("block_count"),
            "kv_heads": field("attention.head_count_kv"),
            "key_head_dim": field("attention.key_length") if key_declared else derived,
            "value_head_dim": field("attention.value_length") if value_declared else derived,
            "head_dimension_provenance": {"key": "declared" if key_declared else "embedding_divided_by_attention_heads",
                                          "value": "declared" if value_declared else "embedding_divided_by_attention_heads"},
            "disk_size_bytes": _positive(entry.get("size"), 2**60),
            "quantization": _text(details.get("quantization_level")) if isinstance(details, dict) else None,
            "capabilities": [item for item in capabilities[:16] if _text(item)] if isinstance(capabilities, list) else [],
            "special_cache_layout": any(field(name) for name in (
                "attention.sliding_window", "attention.shared_kv_layers", "expert_count")),
            "provenance": {"kind": "runtime_declaration", "provider": "ollama",
                           "runtime_version": _text(runtime_version), "observed_at": time.time()}}


def read_model_facts(path, model):
    with open(path, "rb") as handle:
        raw = handle.read(65537)
    if len(raw) > 65536:
        raise ValueError("saved facts exceed the 64 KiB limit")
    data = json.loads(raw)
    if isinstance(data, dict) and data.get("kind") == "runtime_calibration":
        if data.get("schema_version") != 1:
            raise ValueError("unsupported calibration envelope schema")
        data = data.get("model_facts")
    if (not isinstance(data, dict) or data.get("schema_version") != 1 or data.get("kind") != "model_facts"
        or data.get("model") != model or not isinstance(data.get("model_digest"), str)
        or not re.fullmatch(r"[a-fA-F0-9]{64}", data["model_digest"])):
        raise ValueError("saved model facts schema or identity does not match the selection")
    # Refuse non-finite or unsupported values even in fields not used by the formula.
    json.dumps(data, allow_nan=False)
    return data


def memory_scenario(facts, *, requested_context, concurrency=1, gpu_weight_percent=100,
                    kv_type="fp16", kv_device="gpu", overhead_mib=256):
    for value, low, high in ((requested_context, 1, 1048576), (concurrency, 1, 16),
                             (gpu_weight_percent, 0, 100), (overhead_mib, 0, 4096)):
        if type(value) is not int or not low <= value <= high:
            raise ValueError("memory scenario assumption is outside the supported range")
    if kv_type not in ("fp16", "fp32") or kv_device not in ("gpu", "cpu"):
        raise ValueError("memory scenario assumption is unsupported")
    supported = _positive(facts.get("declared_supported_context"))
    result = {"status": "estimated", "requested_context": requested_context,
              "declared_supported_context": supported,
              "estimated_gpu_bytes": None, "estimated_cpu_bytes": None,
              "estimated_cpu_weight_bytes": None,
              "facts_provenance": {"model_digest": facts.get("model_digest"),
                                   "kind": "saved_runtime_declaration", "revalidated": False},
              "assumptions": {"concurrency": concurrency, "gpu_weight_percent": gpu_weight_percent,
                              "kv_type": kv_type, "kv_device": kv_device,
                              "overhead_mib": overhead_mib, "overhead_device": kv_device,
                              "weights": "one shared disk-size resident-weight proxy",
                              "cache": "full attention with uniform per-layer dimensions",
                              "runtime_allocation_measured": False}}
    if supported and requested_context > supported:
        result["status"] = "context_exceeds_declared_support"
        return result
    if facts.get("architecture") != "llama":
        result["status"] = "unsupported_architecture"
        return result
    if facts.get("special_cache_layout"):
        result["status"] = "unsupported_cache_layout"
        return result
    layers, heads, key_dim, value_dim, weights = (
        _positive(facts.get(name), 2**60 if name == "disk_size_bytes" else 1048576)
        for name in ("layers", "kv_heads", "key_head_dim", "value_head_dim", "disk_size_bytes")
    )
    if not all((layers, heads, key_dim, value_dim, weights)):
        result["status"] = "insufficient_metadata"
        return result
    cache = layers * heads * (key_dim + value_dim) * requested_context * concurrency * (2 if kv_type == "fp16" else 4)
    overhead = overhead_mib * 1024**2
    gpu_weights = (weights * gpu_weight_percent + 99) // 100
    cpu_weights = weights - gpu_weights
    result["components"] = {"weight_proxy_bytes": weights, "kv_cache_bytes": cache,
                            "reserved_overhead_bytes": overhead}
    result["estimated_gpu_bytes"] = gpu_weights + (cache + overhead if kv_device == "gpu" else 0)
    result["estimated_cpu_weight_bytes"] = cpu_weights
    result["estimated_cpu_bytes"] = cpu_weights + (cache + overhead if kv_device == "cpu" else 0)
    return result


def context_aware_fit(
    facts,
    specs,
    *,
    requested_context,
    concurrency=1,
    kv_type="fp16",
    overhead_mib=256,
):
    """Classify KV-inclusive memory fit against detected hardware capacity.

    Reuses the gated :func:`memory_scenario` (llama architecture + declared
    runtime facts only) and compares the KV-inclusive required memory
    (weights + KV cache + reserved overhead) against total VRAM/RAM capacity,
    returning a mode aligned with ``calculate_fit`` semantics: ``GPU`` (fits
    in VRAM), ``GPU+CPU`` (offload), ``CPU`` (RAM only), or ``No Fit``.

    Scenarios that cannot be estimated (unsupported architecture/cache layout,
    insufficient metadata, or context beyond declared support) return
    ``fit: "unknown"`` with the scenario status as the reason — no false
    verdict is produced. The result is a heuristic estimate; no runtime
    allocation or benchmark is measured.
    """
    scenario = memory_scenario(
        facts,
        requested_context=requested_context,
        concurrency=concurrency,
        kv_type=kv_type,
        kv_device="gpu",
        overhead_mib=overhead_mib,
    )
    vram_gb = float(specs.get("vram_total", 0) or 0)
    ram_gb = float(specs.get("ram_total", 0) or 0)
    result = {
        "scenario": scenario,
        "vram_total_gb": vram_gb,
        "ram_total_gb": ram_gb,
        "fit": "unknown",
        "required_gb": None,
        "provenance": {
            "kind": "heuristic",
            "measured": False,
            "basis": "kv_inclusive_memory_vs_total_capacity",
            "runtime_allocation_measured": False,
        },
    }
    if scenario.get("status") != "estimated":
        result["reason"] = scenario.get("status")
        return result
    components = scenario["components"]
    required_bytes = (
        components["weight_proxy_bytes"]
        + components["kv_cache_bytes"]
        + components["reserved_overhead_bytes"]
    )
    required_gb = required_bytes / 1024**3
    result["required_gb"] = round(required_gb, 2)
    if required_gb <= vram_gb:
        result["fit"] = "GPU"
    elif vram_gb > 0 and required_gb <= vram_gb + ram_gb:
        result["fit"] = "GPU+CPU"
    elif required_gb <= ram_gb:
        result["fit"] = "CPU"
    else:
        result["fit"] = "No Fit"
    return result


def kv_aware_fit_score(facts, specs, target_context, mode):
    """Fit score from KV-inclusive required memory at *target_context*, or None.

    Reuses the gated :func:`memory_scenario` (llama architecture + declared
    facts). Returns ``(score, required_gb)`` where required memory includes
    weights + KV cache + reserved overhead; ``None`` when the scenario is not
    estimable (unsupported architecture/layout, insufficient metadata, or
    context beyond declared support).
    """
    from .scoring import compute_fit_score

    scenario = memory_scenario(facts, requested_context=target_context, kv_device="gpu")
    if scenario.get("status") != "estimated":
        return None
    components = scenario["components"]
    required_gb = (
        components["weight_proxy_bytes"]
        + components["kv_cache_bytes"]
        + components["reserved_overhead_bytes"]
    ) / 1024**3
    vram_gb = float(specs.get("vram_total", 0) or 0)
    ram_gb = float(specs.get("ram_total", 0) or 0)
    score = compute_fit_score(required_gb, vram_gb, ram_gb, mode)
    return score, round(required_gb, 2)


def context_capacity_score(facts, target_context):
    """Context score from declared supported context vs *target_context*, or None.

    A real capacity signal (not a size proxy): full support scores 80-100
    (headroom bonus), while a target beyond declared support is penalized
    proportionally. Returns ``(score, declared_context)``; ``None`` when no
    supported context is declared.
    """
    declared = _positive(facts.get("declared_supported_context"))
    if not declared or target_context <= 0:
        return None
    if declared >= target_context:
        headroom = min(declared / target_context - 1.0, 1.0)
        score = min(100, 80 + int(headroom * 20))
    else:
        score = max(5, int(80 * declared / target_context))
    return score, declared
