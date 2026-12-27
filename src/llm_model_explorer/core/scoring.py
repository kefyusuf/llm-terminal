"""4-dimension scoring engine for LLM model evaluation.

Scores models on Quality, Speed, Fit, and Context dimensions (0-100 each),
then computes a use-case-weighted composite score.
These are unmeasured ranking heuristics; provenance records their inputs and defaults.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .model_intelligence import QUANT_MULTIPLIERS

# ---------------------------------------------------------------------------
# GPU Bandwidth Lookup Table (GB/s)
# ---------------------------------------------------------------------------

GPU_BANDWIDTH: dict[str, int] = {
    # NVIDIA — RTX 50 series
    "RTX 5090": 1792,
    "RTX 5080": 960,
    "RTX 5070 Ti": 896,
    "RTX 5070": 672,
    "RTX 5060 Ti": 448,
    "RTX 5060": 448,
    # NVIDIA — RTX 40 series
    "RTX 4090": 1008,
    "RTX 4080 SUPER": 717,
    "RTX 4080": 717,
    "RTX 4070 Ti SUPER": 672,
    "RTX 4070 Ti": 504,
    "RTX 4070 SUPER": 504,
    "RTX 4070": 504,
    "RTX 4060 Ti": 288,
    "RTX 4060": 272,
    # NVIDIA — RTX 30 series
    "RTX 3090 Ti": 1008,
    "RTX 3090": 936,
    "RTX 3080 Ti": 912,
    "RTX 3080": 760,
    "RTX 3070 Ti": 608,
    "RTX 3070": 448,
    "RTX 3060 Ti": 448,
    "RTX 3060": 360,
    "RTX 3050": 224,
    # NVIDIA — RTX 20 series
    "RTX 2080 Ti": 616,
    "RTX 2080 SUPER": 496,
    "RTX 2080": 448,
    "RTX 2070 SUPER": 448,
    "RTX 2070": 448,
    "RTX 2060": 336,
    # NVIDIA — Data Center
    "H100": 3350,
    "H200": 4800,
    "A100 80GB": 2039,
    "A100 40GB": 1555,
    "L40S": 864,
    "L40": 864,
    "L4": 300,
    "A30": 933,
    "A10": 600,
    "T4": 300,
    "V100": 900,
    "P100": 732,
    # NVIDIA — GTX
    "GTX 1080 Ti": 484,
    "GTX 1080": 320,
    "GTX 1070": 256,
    # AMD — Consumer
    "RX 7900 XTX": 960,
    "RX 7900 XT": 800,
    "RX 7900 GRE": 576,
    "RX 7800 XT": 624,
    "RX 7700 XT": 432,
    "RX 7600": 288,
    "RX 6900 XT": 512,
    "RX 6800 XT": 512,
    "RX 6800": 512,
    "RX 6700 XT": 384,
    # AMD — Data Center
    "MI300X": 5200,
    "MI250X": 3277,
    "MI250": 3277,
    "MI210": 1600,
    "MI100": 1228,
    # Apple Silicon
    "M3 Ultra": 800,
    "M3 Max": 400,
    "M3 Pro": 200,
    "M3": 100,
    "M2 Ultra": 800,
    "M2 Max": 400,
    "M2 Pro": 200,
    "M2": 100,
    "M1 Ultra": 800,
    "M1 Max": 400,
    "M1 Pro": 200,
    "M1": 68,
    # Intel Arc
    "Arc A770": 560,
    "Arc A750": 512,
    "Arc A380": 192,
}

# Backend fallback bandwidths (GB/s) when GPU is unknown
_BACKEND_DEFAULTS: dict[str, int] = {
    "cuda": 220,
    "rocm": 180,
    "metal": 160,
    "sycl": 140,
    "cpu": 50,
}

# Efficiency multipliers per inference mode. CPU mode is applied to measured
# memory copy bandwidth (a conservative read-bandwidth proxy), not GPU
# bandwidth: copy bandwidth understates read bandwidth while llama.cpp CPU
# kernels use a high fraction of it, so the net factor is near 1.0. This is a
# heuristic pending the calibration loop, not a measured coefficient.
_MODE_EFFICIENCY: dict[str, float] = {
    "GPU": 0.55,
    "GPU+CPU": 0.30,
    "CPU": 0.90,
    "No Fit": 0.0,
}

# Fallback memory copy bandwidth (GB/s) when the probe is unavailable; a
# conservative DDR4-class default, deliberately not GPU bandwidth.
_DEFAULT_MEM_BANDWIDTH_GB_S = 30.0


# ---------------------------------------------------------------------------
# Use-Case Weights
# ---------------------------------------------------------------------------

USE_CASE_WEIGHTS: dict[str, dict[str, float]] = {
    "chat": {"quality": 0.25, "speed": 0.35, "fit": 0.25, "context": 0.15},
    "coding": {"quality": 0.35, "speed": 0.30, "fit": 0.20, "context": 0.15},
    "reasoning": {"quality": 0.55, "speed": 0.15, "fit": 0.15, "context": 0.15},
    "vision": {"quality": 0.30, "speed": 0.25, "fit": 0.25, "context": 0.20},
    "math": {"quality": 0.45, "speed": 0.20, "fit": 0.20, "context": 0.15},
    "embedding": {"quality": 0.30, "speed": 0.40, "fit": 0.20, "context": 0.10},
    "general": {"quality": 0.30, "speed": 0.25, "fit": 0.25, "context": 0.20},
}


# ---------------------------------------------------------------------------
# Scores Dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Scores:
    """Four-dimension model scores and weighted composite."""

    quality: int
    speed: int
    fit: int
    context: int
    composite: int
    estimated_tok_s: float
    provenance: dict = field(default_factory=dict, compare=False, hash=False)


def score_provenance(
    size_gb: float,
    params: str,
    quant: str,
    use_case_key: str,
    specs: dict,
    mode: str,
    speed_size_gb: float | None = None,
    calibration: dict | None = None,
) -> dict:
    """Explain the actual heuristic inputs and defaults without claiming measurement."""
    effective_speed_size = size_gb if speed_size_gb is None else speed_size_gb
    moe_speed = effective_speed_size != size_gb
    speed_calibration_fields: dict = {}
    if calibration is not None:
        speed_calibration_fields = {
            "measured": True,
            "measured_tok_s": calibration["measured_tok_s"],
            "calibration_source": calibration.get("source"),
            "calibration_context": calibration.get("workload_context"),
        }
    backend = specs.get("backend", "cuda")
    if mode == "CPU":
        mem_bw = specs.get("mem_bandwidth_gb_s")
        bandwidth = mem_bw if mem_bw else _DEFAULT_MEM_BANDWIDTH_GB_S
        source = "memory_probe" if mem_bw else "memory_default"
    else:
        bandwidth = find_gpu_bandwidth(specs.get("gpu_name", ""))
        if bandwidth is not None:
            source = "gpu_lookup"
        elif backend in _BACKEND_DEFAULTS:
            source = "backend_default"
            bandwidth = _BACKEND_DEFAULTS[backend]
        else:
            source = "cuda_default"
            bandwidth = _BACKEND_DEFAULTS["cuda"]
    quant_match = next(
        (item for item in QUANT_MULTIPLIERS if item.name in (quant or "").upper()), None
    )
    use_case = use_case_key if use_case_key in USE_CASE_WEIGHTS else "general"
    return {
        "schema_version": 1,
        "kind": "heuristic",
        "measured": False,
        "size_gb": size_gb,
        "size_source": "supplied_size_gb",
        "quality": {
            "basis": "parameters_and_quantization",
            "params": params,
            "quant": quant,
            "quantization_default": quant_match is None,
            "limitation": "Parameter count and quantization are proxies, not task benchmark results.",
        },
        "speed": {
            "basis": "measured_calibration" if calibration is not None else "bandwidth_size_efficiency",
            "bandwidth_source": source,
            "bandwidth_gb_s": bandwidth,
            "efficiency": _MODE_EFFICIENCY.get(mode, _MODE_EFFICIENCY["GPU"]),
            "mode": mode,
            "mode_default": mode not in _MODE_EFFICIENCY,
            "computed": mode != "No Fit" and effective_speed_size > 0,
            **speed_calibration_fields,
            "limitation": (
                "Estimated throughput; runtime, context length, batching and offload are not measured. "
                + (
                    "CPU mode uses a measured memory-copy bandwidth probe (a conservative "
                    "read-bandwidth proxy) or a default, with CPU efficiency."
                    if mode == "CPU"
                    else ""
                )
                + (
                    " MoE decode uses an active-weight size (active experts plus an assumed "
                    "always-read shared fraction), not the total size; the shared fraction is a heuristic."
                    if moe_speed
                    else ""
                )
            ),
            **(
                {
                    "moe_active_weighting": True,
                    "active_weight_size_gb": effective_speed_size,
                    "moe_shared_weight_fraction": _MOE_SHARED_WEIGHT_FRACTION,
                }
                if moe_speed
                else {}
            ),
        },
        "fit": {
            "basis": "size_memory_utilization",
            "memory_basis": "total_capacity",
            "vram_gb": specs.get("vram_total", 0),
            "ram_gb": specs.get("ram_total", 0),
            "mode": mode,
            "limitation": "Uses total capacity, not current free memory; KV cache and runtime overhead are not included in this score.",
        },
        "context": {
            "basis": "model_size_proxy",
            "limitation": "Size-based ranking proxy, not a context-window measurement or supported token capacity.",
        },
        "composite": {
            "basis": "weighted_heuristics",
            "use_case": use_case,
            "use_case_default": use_case_key not in USE_CASE_WEIGHTS,
            "weights": dict(USE_CASE_WEIGHTS[use_case]),
        },
    }


# ---------------------------------------------------------------------------
# GPU Bandwidth Lookup
# ---------------------------------------------------------------------------


# Pre-built normalized lookup for find_gpu_bandwidth


def _normalize_gpu_name(name: str) -> str:
    return re.sub(r"[\s_\-]+", " ", name.lower()).strip()


def _key_pattern(key: str) -> re.Pattern[str]:
    # Whole-token match, so "a10" does not match inside "a100" and "l4" not inside "l40s".
    body = r"\s".join(re.escape(part) for part in key.split())
    return re.compile(rf"(?<![a-z0-9]){body}(?![a-z0-9])")


_GPU_BANDWIDTH_NORMALIZED: list[tuple[re.Pattern[str], int]] = [
    (_key_pattern(_normalize_gpu_name(key)), bw)
    for key, bw in sorted(GPU_BANDWIDTH.items(), key=lambda x: -len(x[0]))
]


def _build_parts_map() -> dict[str, int]:
    """Map model-number tokens (``4090``, ``a100``, ``m2``) to a bandwidth.

    Brand and tier words such as ``rtx``, ``super``, ``max`` or ``ultra`` are
    skipped: they are shared by many GPUs, so matching on them alone returned
    an arbitrary card's bandwidth (an unknown RTX card got the RTX 2060's).
    A token shared by several entries keeps the lowest, most conservative value.
    """
    parts: dict[str, int] = {}
    for key, bw in GPU_BANDWIDTH.items():
        for part in _normalize_gpu_name(key).split():
            if not any(ch.isdigit() for ch in part) or part.endswith("gb"):
                continue
            parts[part] = min(bw, parts.get(part, bw))
    return parts


_GPU_PARTS_MAP: dict[str, int] = _build_parts_map()


def find_gpu_bandwidth(gpu_name: str) -> int | None:
    """Find the memory bandwidth in GB/s for a GPU by name.

    Tries whole-token matches of the known names, longest first, then falls back
    to a model-number token such as ``4090`` or ``a100``.
    Returns ``None`` if no match is found.
    """
    if not gpu_name:
        return None

    normalized = _normalize_gpu_name(gpu_name)

    for pattern, bw in _GPU_BANDWIDTH_NORMALIZED:
        if pattern.search(normalized):
            return bw

    for token in normalized.split():
        if token in _GPU_PARTS_MAP:
            return _GPU_PARTS_MAP[token]

    return None


# ---------------------------------------------------------------------------
# Speed Estimation
# ---------------------------------------------------------------------------


def estimate_tok_per_s(
    model_size_gb: float,
    gpu_name: str,
    mode: str,
    backend: str = "cuda",
    mem_bandwidth_gb_s: float | None = None,
) -> float:
    """Estimate tokens per second for a model on given hardware.

    Formula: ``tok/s = (bandwidth_GB/s / model_size_GB) x efficiency_factor``

    GPU/GPU+CPU modes use the GPU bandwidth lookup (or backend default). CPU
    mode is bound by system memory bandwidth, so it uses *mem_bandwidth_gb_s*
    (a measured memory copy-bandwidth probe) or a conservative default — never
    GPU bandwidth.

    Args:
        model_size_gb: Model size in GB (per-token read size for MoE).
        gpu_name: GPU name string for bandwidth lookup.
        mode: Inference mode (``"GPU"``, ``"GPU+CPU"``, ``"CPU"``, ``"No Fit"``).
        backend: Backend type for fallback bandwidth (``"cuda"``, ``"rocm"``,
                 ``"metal"``, etc.).
        mem_bandwidth_gb_s: Measured system memory copy bandwidth for CPU mode.

    Returns:
        Estimated tokens per second, or ``0.0`` for No Fit.
    """
    if mode == "No Fit" or model_size_gb <= 0:
        return 0.0

    # Get bandwidth: CPU mode uses system memory bandwidth, not GPU bandwidth.
    bw: float
    if mode == "CPU":
        bw = float(mem_bandwidth_gb_s) if mem_bandwidth_gb_s else _DEFAULT_MEM_BANDWIDTH_GB_S
    else:
        gpu_bw = find_gpu_bandwidth(gpu_name)
        bw = (
            float(gpu_bw)
            if gpu_bw is not None
            else float(_BACKEND_DEFAULTS.get(backend, _BACKEND_DEFAULTS["cuda"]))
        )

    # Get efficiency
    efficiency = _MODE_EFFICIENCY.get(mode, _MODE_EFFICIENCY["GPU"])

    # Calculate
    tok_s = (bw / model_size_gb) * efficiency
    return round(tok_s, 1)


# MoE decode reads only the active experts' weights per token, plus the
# shared weights (attention, embeddings, norms, shared experts) that are
# always read. This constant approximates the always-read shared portion of
# total weights; it varies by architecture and is a heuristic (provenance
# stays ``heuristic``/``measured: false``), to be refined by the calibration
# loop. It is deliberately conservative: it slightly overestimates the
# active size, so MoE throughput is not overpromised.
_MOE_SHARED_WEIGHT_FRACTION = 0.10


def moe_active_size_gb(
    size_gb: float, total_experts: int | None, active_experts: int | None
) -> float:
    """Return the per-token active-weight size used for a MoE decode estimate.

    Decode is bandwidth-bound on the weights read per token: the active
    experts plus the always-read shared weights. Fit/VRAM scoring still uses
    the total size, because all expert weights must reside in memory.

    Returns *size_gb* unchanged for dense models or when expert counts are
    missing/invalid or ``active_experts >= total_experts`` (dense-equivalent),
    so non-MoE scoring is unaffected. The active fraction is
    ``shared + (1 - shared) * (active_experts / total_experts)``.
    """
    if not size_gb or size_gb <= 0:
        return size_gb
    if not total_experts or not active_experts or total_experts <= 0 or active_experts <= 0:
        return size_gb
    if active_experts >= total_experts:
        return size_gb
    gating = active_experts / total_experts
    shared = _MOE_SHARED_WEIGHT_FRACTION
    active_fraction = shared + (1.0 - shared) * gating
    return size_gb * active_fraction


# ---------------------------------------------------------------------------
# Dimension Score Computation
# ---------------------------------------------------------------------------


def compute_quality_score(params: str, quant: str) -> int:
    """Compute quality score (0-100) based on parameter count and quantization.

    Larger models with less aggressive quantization score higher.
    """
    # Parameter count score (0-70 points)
    param_score = 0
    if params and params != "-":
        try:
            param_str = params.upper().replace("B", "").replace("M", "")
            param_val = float(param_str)
            if "M" in params.upper():
                param_val /= 1000  # Convert millions to billions
            # Log scale: 1B→20, 7B→40, 13B→50, 70B→65, 405B→70
            import math

            param_score = min(70, int(15 * math.log2(param_val + 1)))
        except (ValueError, TypeError):
            param_score = 15  # Unknown params get a base score

    # Quantization quality score (0-30 points)
    quant_score = 15  # Default
    quant_upper = quant.upper() if quant else ""
    for qi in QUANT_MULTIPLIERS:
        if qi.name in quant_upper:
            # Map quality_rank (2-10) to (5-30) points
            quant_score = int((qi.quality_rank / 10) * 30)
            break

    return min(100, param_score + quant_score)


def compute_fit_score(
    model_size_gb: float,
    vram_gb: float,
    ram_gb: float,
    mode: str,
) -> int:
    """Compute fit score (0-100) based on VRAM utilization efficiency.

    Sweet spot is 50-80% VRAM utilization. Too tight (<10% free) or too
    wasteful (>95% free) scores lower.
    """
    if mode == "No Fit":
        return 0
    if mode == "CPU":
        return max(5, 30 - int(model_size_gb / max(ram_gb, 1) * 100))

    if mode == "GPU+CPU":
        total_mem = vram_gb + ram_gb
        utilization = model_size_gb / total_mem if total_mem > 0 else 1.0
        base = 40
    else:  # GPU
        utilization = model_size_gb / vram_gb if vram_gb > 0 else 1.0
        base = 60

    # Sweet spot: 50-80% utilization
    if 0.5 <= utilization <= 0.8:
        return min(100, base + 30)
    elif utilization < 0.5:
        # Under-utilized: penalize waste
        waste_penalty = int((0.5 - utilization) * 60)
        return max(10, base + 20 - waste_penalty)
    else:
        # Over-utilized: penalize tight fit
        tight_penalty = int((utilization - 0.8) * 200)
        return max(5, base + 20 - tight_penalty)


def compute_context_score(size_gb: float) -> int:
    """Retain the legacy size-based ranking proxy, not supported token capacity."""
    # Legacy size thresholds in GB do not establish a model's context window.
    if size_gb < 1.5:
        return 25
    elif size_gb < 5:
        return 45
    elif size_gb < 10:
        return 55
    elif size_gb < 22:
        return 65
    elif size_gb < 45:
        return 75
    else:
        return min(100, 80 + int(size_gb / 50))


# ---------------------------------------------------------------------------
# Composite Scoring
# ---------------------------------------------------------------------------


def score_model(
    model_name: str,
    size_gb: float,
    params: str,
    quant: str,
    use_case_key: str,
    specs: dict,
    mode: str,
    calibration: dict | None = None,
) -> Scores:
    """Compute all four dimension scores and weighted composite for a model.

    Args:
        model_name: Model name (used for MoE detection and calibration lookup).
        size_gb: Estimated model size in GB.
        params: Parameter count string (e.g., "8B", "70B").
        quant: Quantization level string.
        use_case_key: Use-case category key for weight selection.
        specs: Hardware specs dict from HardwareMonitor.
        mode: Inference mode ("GPU", "GPU+CPU", "CPU", "No Fit").
        calibration: Optional per-machine speed-calibration entry. When it
            matches the exact model/backend/mode, the speed estimate uses the
            measured throughput (marked measured); other dimensions stay
            heuristic. No extrapolation to other models.

    Returns:
        ``Scores`` dataclass with all dimension and composite values.
    """
    # Dimension scores
    quality = compute_quality_score(params, quant)
    fit = compute_fit_score(
        size_gb,
        specs.get("vram_total", 0),
        specs.get("ram_total", 0),
        mode,
    )
    context = compute_context_score(size_gb)

    # Speed: requires GPU name. MoE decode reads active experts + shared
    # weights per token, not the full model, so the bandwidth roofline uses
    # an active-weight size; fit/context above still use the total size.
    from .model_intelligence import detect_moe, parse_experts

    gpu_name = specs.get("gpu_name", "")
    backend = specs.get("backend", "cuda")
    speed_size_gb = size_gb
    if detect_moe(model_name):
        total_experts, active_experts = parse_experts(model_name)
        speed_size_gb = moe_active_size_gb(size_gb, total_experts, active_experts)
    estimated_tok_s = estimate_tok_per_s(
        speed_size_gb, gpu_name, mode, backend, specs.get("mem_bandwidth_gb_s")
    )

    # Measurement-first personal loop: a calibration for this exact
    # model/backend/mode replaces the heuristic throughput with the measured
    # value (no extrapolation to other models). Other dimensions stay heuristic.
    calibrated = (
        isinstance(calibration, dict)
        and calibration.get("model") == model_name
        and calibration.get("backend") == backend
        and calibration.get("mode") == mode
        and type(calibration.get("measured_tok_s")) in (int, float)
        and calibration["measured_tok_s"] > 0
    )
    if calibrated and calibration is not None:
        estimated_tok_s = round(float(calibration["measured_tok_s"]), 1)

    # Map tok/s to 0-100 score
    # 0 tok/s → 0, 20 tok/s → 30, 50 tok/s → 50, 100 tok/s → 70, 200+ → 90+
    if estimated_tok_s <= 0:
        speed = 0
    elif estimated_tok_s < 10:
        speed = int(estimated_tok_s * 3)
    elif estimated_tok_s < 50:
        speed = 30 + int((estimated_tok_s - 10) * 0.5)
    elif estimated_tok_s < 200:
        speed = 50 + int((estimated_tok_s - 50) * 0.133)
    else:
        speed = min(100, 70 + int((estimated_tok_s - 200) * 0.05))

    # Composite: weighted average
    weights = USE_CASE_WEIGHTS.get(use_case_key, USE_CASE_WEIGHTS["general"])
    composite = round(
        quality * weights["quality"]
        + speed * weights["speed"]
        + fit * weights["fit"]
        + context * weights["context"]
    )

    return Scores(
        quality=quality,
        speed=speed,
        fit=fit,
        context=context,
        composite=composite,
        estimated_tok_s=estimated_tok_s,
        provenance=score_provenance(
            size_gb, params, quant, use_case_key, specs, mode,
            speed_size_gb=speed_size_gb,
            calibration=calibration if calibrated else None,
        ),
    )


def enrich_result_with_scores(result: dict, specs: dict) -> dict:
    """Add 4-dimension scoring fields to a model result dict in-place.

    Reads ``size_gb`` (float), ``params``, ``quant``, ``use_case_key``,
    and ``mode`` from *result*, computes scores, and writes
    ``score_quality``, ``score_speed``, ``score_fit``, ``score_context``,
    ``score_composite``, and ``estimated_tok_s`` back into *result*.

    Also adds MoE metadata from model_intelligence if applicable.
    Returns the mutated *result* dict for convenience.
    """
    from .calibration import load_calibration
    from .model_intelligence import detect_moe, parse_experts

    name = result.get("name", "")
    params = result.get("params", "-")
    quant = result.get("quant", "GGUF")
    use_case_key = result.get("use_case_key", "general")
    mode_text = _strip_mode(result.get("mode", "-"))
    size_gb = result.get("_size_gb", 0.0)
    size_source = "supplied_size_gb" if size_gb else "display_size_parse"
    previous_provenance = result.get("score_provenance") or {}
    if size_gb and previous_provenance.get("size_gb") == size_gb:
        size_source = previous_provenance.get("size_source", size_source)

    # If we don't have a float size, try to parse from display string
    if not size_gb:
        size_text = result.get("size", "0")
        size_gb = _parse_size_text(size_text)
        result["_size_gb"] = size_gb

    scores = score_model(
        model_name=name,
        size_gb=size_gb,
        params=params,
        quant=quant,
        use_case_key=use_case_key,
        specs=specs,
        mode=mode_text,
        calibration=load_calibration(name, specs.get("backend", "cuda"), mode_text),
    )

    result["score_quality"] = scores.quality
    result["score_speed"] = scores.speed
    result["score_fit"] = scores.fit
    result["score_context"] = scores.context
    result["score_composite"] = scores.composite
    result["estimated_tok_s"] = scores.estimated_tok_s
    result["score_provenance"] = {**scores.provenance, "size_source": size_source}

    # KV/context-aware fit and context when architecture facts are present
    # (Ollama-declared llama models); otherwise the legacy size proxies stand.
    facts = result.get("model_facts")
    if isinstance(facts, dict):
        from llm_model_explorer import config

        from . import model_facts as mf

        target_context = config.settings.target_context
        provenance = result["score_provenance"]
        changed = False
        kv_fit = mf.kv_aware_fit_score(facts, specs, target_context, mode_text)
        if kv_fit is not None:
            fit_score, required_gb = kv_fit
            result["score_fit"] = fit_score
            provenance["fit"] = {
                **provenance.get("fit", {}),
                "basis": "kv_inclusive_memory",
                "memory_basis": "kv_inclusive_required",
                "required_gb": required_gb,
                "target_context": target_context,
            }
            changed = True
        ctx = mf.context_capacity_score(facts, target_context)
        if ctx is not None:
            ctx_score, declared = ctx
            result["score_context"] = ctx_score
            provenance["context"] = {
                "basis": "declared_context_capacity",
                "declared_supported_context": declared,
                "target_context": target_context,
                "limitation": "Declared runtime context capacity vs target; not a measured context window.",
            }
            changed = True
        if changed:
            weights = USE_CASE_WEIGHTS.get(use_case_key, USE_CASE_WEIGHTS["general"])
            result["score_composite"] = round(
                result["score_quality"] * weights["quality"]
                + result["score_speed"] * weights["speed"]
                + result["score_fit"] * weights["fit"]
                + result["score_context"] * weights["context"]
            )

    # MoE metadata
    result["is_moe"] = detect_moe(name)
    if result["is_moe"]:
        total, active = parse_experts(name)
        result["total_experts"] = total or 0
        result["active_experts"] = active or 0
    else:
        result["total_experts"] = 0
        result["active_experts"] = 0

    return result


def _strip_mode(mode_text: str) -> str:
    """Extract plain mode string from Rich markup (e.g. '[green]GPU[/green]' -> 'GPU')."""
    import re

    clean = re.sub(r"\[[^\]]+\]", "", mode_text).strip()
    if not clean or clean == "-":
        return "No Fit"
    if "gpu" in clean.lower() and "cpu" in clean.lower():
        return "GPU+CPU"
    if "gpu" in clean.lower():
        return "GPU"
    if "cpu" in clean.lower():
        return "CPU"
    return "No Fit"


def _parse_size_text(size_text: str) -> float:
    """Parse a size string like '4.8 GB' or '~4.8 GB' into float GB."""
    import re

    match = re.search(r"(\d+(?:\.\d+)?)\s*GB", size_text, re.IGNORECASE)
    if match:
        return float(match.group(1))
    match_mb = re.search(r"(\d+(?:\.\d+)?)\s*MB", size_text, re.IGNORECASE)
    if match_mb:
        return float(match_mb.group(1)) / 1024
    return 0.0
