import re
from typing import NamedTuple

USE_CASE_LABELS = {
    "coding": "[bold blue]Coding[/bold blue]",
    "vision": "[bold magenta]Vision[/bold magenta]",
    "math": "[bold cyan]Math[/bold cyan]",
    "reasoning": "[bold yellow]Reasoning[/bold yellow]",
    "embedding": "[grey74]Embedding[/grey74]",
    "chat": "[bold green]Chat[/bold green]",
    "general": "[white]General[/white]",
}


def extract_params(name):
    """Extract the parameter-count token (e.g. ``"8B"``) from a model name.

    Returns ``"-"`` when no match is found.
    """
    match = re.search(r"(\d+(?:\.\d+)?[BbMm])", name, re.IGNORECASE)
    return match.group(1).upper() if match else "-"


def format_likes(num):
    """Format a raw like count into a compact human-readable string (e.g. ``"4.2K"``)."""
    if num >= 1000000:
        return f"{num / 1000000:.1f}M"
    if num >= 1000:
        return f"{num / 1000:.1f}K"
    return str(num)


def determine_use_case_key(name):
    """Return the plain use-case category key for *name* (e.g. ``"coding"``)."""
    name_lower = name.lower()
    if any(kw in name_lower for kw in ["coder", "code", "starcoder", "deepseek-coder"]):
        return "coding"
    if any(kw in name_lower for kw in ["vision", "vl", "llava", "pixtral"]):
        return "vision"
    if any(kw in name_lower for kw in ["math"]):
        return "math"
    if any(kw in name_lower for kw in ["reasoning", "think", "-r1", "deepseek-r1"]):
        return "reasoning"
    if any(kw in name_lower for kw in ["embed", "bge", "nomic"]):
        return "embedding"
    if any(kw in name_lower for kw in ["instruct", "chat", "dolphin", "hermes"]):
        return "chat"
    return "general"


def determine_use_case(name):
    """Return the Rich-markup use-case label for *name* (e.g. ``"[bold blue]Coding[/bold blue]"``)."""
    return USE_CASE_LABELS[determine_use_case_key(name)]


class FitAssessment(NamedTuple):
    """Plain (markup-free) hardware-fit assessment (#194).

    ``level`` is one of ``perfect``/``partial``/``slow``/``no-fit``;
    ``mode`` is one of ``GPU``/``GPU+CPU``/``CPU``/``-``.
    """

    level: str
    mode: str
    resource: str


def fit_assessment(size_gb, specs) -> FitAssessment:
    """Assess whether a model of *size_gb* fits the hardware in *specs* (plain values).

    Missing spec keys are treated as zero/unknown hardware (the
    ``specs_for_search`` placeholder semantics), yielding ``no-fit``
    instead of raising for partial spec dicts.
    """
    buffer = 1.0  # Reduced from 1.5GB for more accurate fit
    req = size_gb + buffer
    has_gpu = bool(specs.get("has_gpu"))
    vram_free = float(specs.get("vram_free") or 0.0)
    ram_free = float(specs.get("ram_free") or 0.0)
    if has_gpu and vram_free >= req:
        return FitAssessment("perfect", "GPU", "VRAM")
    if has_gpu and (vram_free + ram_free) >= req:
        return FitAssessment("partial", "GPU+CPU", "VRAM+RAM")
    if ram_free >= req:
        return FitAssessment("slow", "CPU", "RAM")
    return FitAssessment("no-fit", "-", "Insufficient")


_FIT_MARKUP = {
    "perfect": ("[bold green]Perfect[/bold green]", "[green]GPU[/green]"),
    "partial": ("[bold yellow]Partial[/bold yellow]", "[yellow]GPU+CPU[/yellow]"),
    "slow": ("[bold yellow]Slow[/bold yellow]", "[yellow]CPU[/yellow]"),
    "no-fit": ("[bold red]No Fit[/bold red]", "[red]-[/red]"),
}


def calculate_fit(size_gb, specs):
    """Estimate whether a model of *size_gb* fits in the available hardware.

    Returns:
        A 3-tuple ``(fit_markup, mode_markup, resource_label)`` — Rich markup
        kept for existing display callers. New code should prefer the plain
        :func:`fit_assessment` values and render markup at the surface.
    """
    assessment = fit_assessment(size_gb, specs)
    fit_markup, mode_markup = _FIT_MARKUP[assessment.level]
    return fit_markup, mode_markup, assessment.resource


def estimate_model_size_gb(model_name):
    """Estimate model disk-size in GB using the MoE-aware v2 estimator.

    Delegates to :func:`core.model_intelligence.estimate_model_size_gb_v2`.
    """
    from llm_model_explorer.core.model_intelligence import estimate_model_size_gb as _v2

    return _v2(model_name)


def infer_quant_from_name(name, default="GGUF"):
    """Infer the GGUF quantisation level from a model filename or identifier.

    Returns *default* when no recognised quantisation token is found.
    """
    nm = name.lower().replace("-", "_")
    if "q4_k_m" in nm:
        return "Q4_K_M"
    if "q5_k_m" in nm:
        return "Q5_K_M"
    if "q8_0" in nm:
        return "Q8_0"
    if "q6_k" in nm:
        return "Q6_K"
    if "q5_0" in nm:
        return "Q5_0"
    if "q5_1" in nm:
        return "Q5_1"
    if "q4_0" in nm:
        return "Q4_0"
    if "q4_1" in nm:
        return "Q4_1"
    if "q3_k" in nm:
        return "Q3_K"
    if "q2_k" in nm:
        return "Q2_K"
    if "fp16" in nm:
        return "FP16"
    return default


# ---------------------------------------------------------------------------
# Shared parsing helpers (used by multiple modules)
# ---------------------------------------------------------------------------


def parse_retry_after_seconds(header_value):
    """Parse a ``Retry-After`` HTTP header value into an integer number of seconds.

    Args:
        header_value: Raw header string (e.g. ``"30"``), or ``None``.

    Returns:
        Seconds as an ``int``, or ``None`` if the value is absent or unparseable.
    """
    if not header_value:
        return None
    try:
        return int(header_value)
    except (TypeError, ValueError):
        return None


def extract_download_progress(line):
    """Extract a percentage value from a single line of download output.

    Args:
        line: A text line such as ``"Pulling layer … 47%"``.

    Returns:
        Integer percentage in the range ``[0, 100]``, or ``None`` if not found.
    """
    if not line:
        return None
    match = re.search(r"(\d{1,3})%", line)
    if not match:
        return None
    value = int(match.group(1))
    if 0 <= value <= 100:
        return value
    return None
