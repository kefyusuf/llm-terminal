import json
import sys
from contextlib import nullcontext
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version

import click
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from llm_model_explorer import config
from llm_model_explorer.core import cache_db
from llm_model_explorer.core.hardware import HardwareMonitor, check_ollama_running
from llm_model_explorer.providers.capabilities import get_all_provider_capabilities

console = Console()
# Spinners go to stderr so stdout stays clean for pipes and --json output.
status_console = Console(stderr=True)


_CLI_SEARCH_PROVIDER_ORDER = ("ollama", "huggingface")


def get_cli_search_provider_choices() -> tuple[str, ...]:
    """Return CLI search choices validated against canonical provider metadata."""
    capabilities = get_all_provider_capabilities()
    supported = tuple(
        slug
        for slug in _CLI_SEARCH_PROVIDER_ORDER
        if slug in capabilities and capabilities[slug].searchable
    )
    return ("all", *supported)


def _emit_provider_errors(errors: list[str]) -> None:
    """Emit provider diagnostics on stderr without contaminating command stdout."""
    for error in errors:
        click.echo(f"Warning: {error}", err=True)


def _emit_json(payload):
    try:
        value = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise click.ClickException("export contains non-finite or unsupported JSON values") from exc
    click.echo(value)


def _exit_if_all_providers_failed(outcomes) -> None:
    """Exit with status 1 when every queried provider failed without results.

    ``outcomes`` holds one ``(results, errors)`` pair per provider queried.
    Partial failures keep exit status 0 so callers can still use the results.
    """
    if outcomes and all(not results and errors for results, errors in outcomes):
        sys.exit(1)


def get_version() -> str:
    """Return the installed AI Model Explorer package version."""
    try:
        return package_version("llm-model-explorer")
    except PackageNotFoundError:
        return "0.0.0+local"


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(get_version(), "-V", "--version", prog_name="llm-model-explorer")
def cli():
    """AI Model Explorer - Terminal UI for discovering local LLM models."""
    from llm_model_explorer.core.logging_ import setup_logging

    setup_logging()


@cli.command()
def info():
    """Show system information and configuration."""
    console.print("\n[bold cyan]AI Model Explorer[/bold cyan]\n")

    console.print("[bold]Hardware:[/bold]")
    monitor = HardwareMonitor()
    specs = monitor.get_specs()
    console.print(f"  CPU: {specs['cpu_name']} ({specs['cpu_cores']} cores)")
    console.print(f"  RAM: {specs['ram_free']:.1f} GB free / {specs['ram_total']:.1f} GB")
    console.print(f"  GPU: {specs['gpu_name']}")
    console.print(f"  VRAM: {specs['vram_free']:.1f} GB free")

    console.print("\n[bold]Ollama:[/bold]")
    ollama_running = check_ollama_running()
    if ollama_running:
        console.print("  [green]Running[/green]")
    else:
        console.print("  [red]Not running[/red]")

    console.print("\n[bold]Cache:[/bold]")
    console.print(f"  Database: {config.settings.cache_db_path}")
    console.print(f"  TTL: {config.settings.cache_ttl_seconds // 3600} hours")
    console.print(f"  Max entries per source: {config.settings.cache_max_per_source}")
    console.print()


@cli.command(name="system")
def system_info():
    """Show hardware system information."""
    monitor = HardwareMonitor()
    specs = monitor.get_specs()

    console.print("\n[bold cyan]System Hardware[/bold cyan]\n")
    console.print(f"  CPU:    {specs['cpu_name']} ({specs['cpu_cores']} cores)")
    console.print(f"  RAM:    {specs['ram_total']:.1f} GB total, {specs['ram_free']:.1f} GB free")
    console.print(f"  GPU:    {specs['gpu_name']}")
    console.print(f"  Vendor: {specs.get('gpu_vendor', 'unknown')}")
    console.print(f"  Backend: {specs.get('backend', 'cpu')}")
    console.print(f"  VRAM:   {specs['vram_total']:.1f} GB total, {specs['vram_free']:.1f} GB free")
    console.print(f"  GPUs:   {specs.get('gpu_count', 0)}")
    console.print()


@cli.command()
@click.argument("query")
@click.option(
    "--provider",
    "-p",
    type=click.Choice(get_cli_search_provider_choices()),
    default="all",
)
@click.option("--limit", "-n", type=click.IntRange(min=1), default=10, help="Max results")
@click.option(
    "--sort",
    "-s",
    type=click.Choice(["composite", "speed", "quality", "name"]),
    default="composite",
)
@click.option("--json", "json_output", is_flag=True, help="Emit a schema-1 search export")
def search(query, provider, limit, sort, json_output=False):
    """Search for models matching QUERY."""
    from llm_model_explorer.search.search_service import search_models

    monitor = HardwareMonitor()
    specs = monitor.get_specs()
    wanted = ("ollama", "huggingface") if provider == "all" else (provider,)

    with nullcontext() if json_output else status_console.status(f"Searching for '{query}'..."):
        outcome = search_models(query, specs, providers=wanted, limit=limit, sort_by=sort)
    results = outcome.result.results
    errors = outcome.result.errors
    outcomes = outcome.provider_outcomes

    _emit_provider_errors(errors)

    if json_output:
        from llm_model_explorer.core.exports import export_model

        _emit_json({"schema_version": 1, "kind": "search", "query": query,
                    "provider": provider, "limit": limit, "sort": sort,
                    "models": [export_model(model) for model in results[:limit]], "errors": errors})
        _exit_if_all_providers_failed(outcomes)
        return

    table = Table(title=f"Search: {query}")
    table.add_column("Model", style="bold")
    table.add_column("Source")
    table.add_column("Params")
    table.add_column("Quant")
    table.add_column("Size")
    table.add_column("Fit")
    table.add_column("Q")
    table.add_column("S")
    table.add_column("F")
    table.add_column("C")
    table.add_column("Score", style="bold")

    for r in results[:limit]:
        table.add_row(
            r.get("name", ""),
            r.get("source", ""),
            r.get("params", "-"),
            r.get("quant", ""),
            r.get("size", ""),
            r.get("fit", ""),
            str(r.get("score_quality", 0)),
            str(r.get("score_speed", 0)),
            str(r.get("score_fit", 0)),
            str(r.get("score_context", 0)),
            str(r.get("score_composite", 0)),
        )

    console.print(table)
    console.print(f"\n{len(results)} results found\n")
    _exit_if_all_providers_failed(outcomes)


@cli.command()
@click.option("--perfect", is_flag=True, help="Show only perfect-fit models")
@click.option("--limit", "-n", type=click.IntRange(min=1), default=5, help="Max results")
def fit(perfect, limit):
    """Find models that fit your hardware."""
    from llm_model_explorer.search.search_service import search_models

    monitor = HardwareMonitor()
    specs = monitor.get_specs()

    with status_console.status("Scanning models for hardware fit..."):
        outcome = search_models(
            "*", specs, limit=50, min_fit="perfect" if perfect else None
        )
    results = outcome.result.results
    errors = outcome.result.errors
    outcomes = outcome.provider_outcomes

    _emit_provider_errors(errors)

    table = Table(title="Hardware Fit" + (" (Perfect Only)" if perfect else ""))
    table.add_column("Model", style="bold")
    table.add_column("Source")
    table.add_column("Size")
    table.add_column("Fit")
    table.add_column("Mode")
    table.add_column("Composite")

    for r in results[:limit]:
        table.add_row(
            r.get("name", ""),
            r.get("source", ""),
            r.get("size", ""),
            r.get("fit", ""),
            r.get("mode", ""),
            str(r.get("score_composite", 0)),
        )

    console.print(table)
    console.print(f"\nShowing top {min(limit, len(results))} of {len(results)} results\n")
    _exit_if_all_providers_failed(outcomes)


@cli.command()
@click.option("--limit", "-n", type=click.IntRange(min=1), default=5, help="Max recommendations")
@click.option(
    "--use-case",
    "-u",
    type=click.Choice(["chat", "coding", "vision", "reasoning", "math", "general"]),
    default="general",
)
@click.option("--json", "output_json", is_flag=True, help="Output as JSON")
def recommend(limit, use_case, output_json):
    """Get model recommendations for your hardware."""
    from llm_model_explorer.search.search_service import search_models

    monitor = HardwareMonitor()
    specs = monitor.get_specs()

    with nullcontext() if output_json else status_console.status(f"Finding best {use_case} models..."):
        outcome = search_models(
            "*",
            specs,
            limit=50,
            use_case=None if use_case == "general" else use_case,
            exclude_no_fit=True,
        )
    results = outcome.result.results
    errors = outcome.result.errors
    outcomes = outcome.provider_outcomes

    _emit_provider_errors(errors)

    if output_json:
        data = []
        for r in results[:limit]:
            data.append(
                {
                    "name": r.get("name"),
                    "source": r.get("source"),
                    "scores": {
                        "quality": r.get("score_quality", 0),
                        "speed": r.get("score_speed", 0),
                        "fit": r.get("score_fit", 0),
                        "context": r.get("score_context", 0),
                        "composite": r.get("score_composite", 0),
                    },
                    "score_provenance": r.get("score_provenance"),
                    "artifact_metadata": r.get("artifact_metadata"),
                }
            )
        _emit_json(data)
    else:
        table = Table(title=f"Top {use_case.title()} Recommendations (heuristic estimates)")
        table.add_column("#", style="dim")
        table.add_column("Model", style="bold")
        table.add_column("Source")
        table.add_column("Q")
        table.add_column("S")
        table.add_column("F")
        table.add_column("C")
        table.add_column("Score", style="bold green")

        for i, r in enumerate(results[:limit], 1):
            table.add_row(
                str(i),
                r.get("name", ""),
                r.get("source", ""),
                str(r.get("score_quality", 0)),
                str(r.get("score_speed", 0)),
                str(r.get("score_fit", 0)),
                str(r.get("score_context", 0)),
                str(r.get("score_composite", 0)),
            )

        console.print(table)
        console.print()
    _exit_if_all_providers_failed(outcomes)


@cli.command()
@click.argument("model_name")
@click.option("--context", "-c", type=click.IntRange(min=1), default=4096, help="Target context length")
@click.option("--json", "json_output", is_flag=True, help="Emit a schema-1 heuristic plan")
@click.option("--facts", "facts_path", type=click.Path(exists=True, dir_okay=False), help="Saved schema-1 model facts or calibration report")
@click.option("--concurrency", type=click.IntRange(1, 16), default=1)
@click.option("--gpu-weight-percent", type=click.IntRange(0, 100), default=100)
@click.option("--kv-type", type=click.Choice(["fp16", "fp32"]), default="fp16")
@click.option("--kv-device", type=click.Choice(["gpu", "cpu"]), default="gpu")
@click.option("--overhead-mib", type=click.IntRange(0, 4096), default=256)
def plan(model_name, context, json_output=False, facts_path=None, concurrency=1,
         gpu_weight_percent=100, kv_type="fp16", kv_device="gpu", overhead_mib=256):
    """Show hardware requirements for MODEL_NAME across quantization levels."""
    from llm_model_explorer.core.hardware import HardwareMonitor
    from llm_model_explorer.core.model_intelligence import (
        estimate_param_count_gb,
        plan_hardware_for_model,
        select_best_quant,
        select_speed_aware_quant,
    )

    plans = plan_hardware_for_model(model_name, target_context=context)

    def _pick_dict(pick):
        if pick is None:
            return None
        quant, size, mode = pick
        return {"quant": quant, "size_gb": round(size, 1), "mode": mode}

    hw = HardwareMonitor().get_specs()
    param_gb = estimate_param_count_gb(model_name)
    vram_gb, ram_gb = hw.get("vram_total", 0), hw.get("ram_total", 0)
    quant_picks = {
        "quality_max": _pick_dict(select_best_quant(param_gb, vram_gb, ram_gb)),
        "speed_aware": _pick_dict(select_speed_aware_quant(param_gb, vram_gb, ram_gb)),
    }
    metadata_plan = None
    context_fit = None
    if facts_path:
        from llm_model_explorer.core.model_facts import (
            context_aware_fit,
            memory_scenario,
            read_model_facts,
        )

        try:
            facts = read_model_facts(facts_path, model_name)
            metadata_plan = memory_scenario(facts, requested_context=context,
                                           concurrency=concurrency, gpu_weight_percent=gpu_weight_percent,
                                           kv_type=kv_type, kv_device=kv_device, overhead_mib=overhead_mib)
            from llm_model_explorer.core.hardware import HardwareMonitor

            context_fit = context_aware_fit(facts, HardwareMonitor().get_specs(),
                                            requested_context=context, concurrency=concurrency,
                                            kv_type=kv_type, overhead_mib=overhead_mib)
        except (OSError, ValueError, TypeError) as exc:
            raise click.ClickException(str(exc)) from exc
    elif (concurrency, gpu_weight_percent, kv_type, kv_device, overhead_mib) != (1, 100, "fp16", "gpu", 256):
        raise click.ClickException("Memory scenario assumptions require --facts.")

    if json_output:
        _emit_json({"schema_version": 1, "kind": "hardware_plan", "model_name": model_name,
                    "requested_context": context, "artifact_metadata": None, "plans": plans,
                    "metadata_plan": metadata_plan, "context_aware_fit": context_fit,
                    "quant_picks": quant_picks,
                    "estimate_provenance": {
                        "kind": "heuristic", "weight_size": "model_name_estimate",
                        "context_overhead": "legacy_context_formula",
                        "offload_fraction": 0.7,
                        "limitation": "Requested context is not supported context; no runtime allocation or benchmark was measured."}})
        return

    table = Table(title=f"Hardware Plan: {model_name} (context={context})")
    table.add_column("Quant", style="bold")
    table.add_column("Size")
    table.add_column("VRAM Needed")
    table.add_column("Mode")
    table.add_column("Min GPU")

    for p in plans:
        color = "green" if p["quality_rank"] >= 8 else "yellow" if p["quality_rank"] >= 5 else "red"
        table.add_row(
            f"[{color}]{p['quant']}[/{color}]",
            f"{p['size_gb']:.1f} GB",
            f"{p['vram_needed']:.1f} GB",
            p["mode"],
            p["min_gpu_class"],
        )

    console.print(table)
    if quant_picks["quality_max"]:
        q = quant_picks["quality_max"]
        console.print(f"Quality-max pick (highest quality that fits): {q['quant']} ({q['size_gb']} GB, {q['mode']})")
    if quant_picks["speed_aware"]:
        q = quant_picks["speed_aware"]
        console.print(f"Speed-aware pick (fastest acceptable quality): {q['quant']} ({q['size_gb']} GB, {q['mode']})")
    if metadata_plan:
        console.print(f"Saved metadata scenario: {metadata_plan['status']}; runtime allocation was not measured.")
    if context_fit:
        if context_fit["fit"] == "unknown":
            console.print(f"Context-aware fit: unknown ({context_fit.get('reason')}).")
        else:
            console.print(
                f"Context-aware fit at {context} tokens: {context_fit['fit']} "
                f"(needs ~{context_fit['required_gb']} GB incl. KV cache; heuristic, not measured)."
            )
        if metadata_plan["estimated_gpu_bytes"] is not None:
            console.print(f"GPU estimate: {metadata_plan['estimated_gpu_bytes'] / 1024**3:.2f} GiB; "
                          f"CPU estimate: {metadata_plan['estimated_cpu_bytes'] / 1024**3:.2f} GiB")
    console.print()


@cli.command()
@click.argument("identities", nargs=-1)
@click.option("--input", "input_path", type=click.Path(exists=True, dir_okay=False), required=True)
@click.option("--json", "json_output", is_flag=True, help="Emit a schema-1 comparison")
def compare(identities, input_path, json_output):
    """Compare model IDs from a saved search export without discovery or rescoring."""
    from llm_model_explorer.core.exports import comparison_export, read_search_export

    try:
        payload = comparison_export(read_search_export(input_path), identities)
    except (OSError, ValueError, TypeError, UnicodeError) as exc:
        raise click.ClickException(str(exc)) from exc
    _emit_provider_errors(payload["errors"])
    if json_output:
        _emit_json(payload)
        return
    table = Table(title="Saved model comparison (heuristic estimates)")
    table.add_column("Model")
    table.add_column("Source")
    table.add_column("Composite")
    table.add_column("Revision")
    for model in payload["models"]:
        table.add_row(Text(str(model.get("name") or model.get("id"))),
                      Text(str(model.get("source") or "Unknown")),
                      str(model["scores"]["composite"]), Text(str(model.get("resolved_revision") or "Unknown")))
    console.print(table)
@cli.command()
@click.argument("model_name")
def scores(model_name):
    """Show detailed scoring breakdown for MODEL_NAME."""
    from llm_model_explorer.core.scoring import enrich_result_with_scores
    from llm_model_explorer.core.utils import (
        determine_use_case_key,
        estimate_model_size_gb,
        extract_params,
        infer_quant_from_name,
    )
    from llm_model_explorer.providers.ollama_provider import fetch_ollama_model_facts

    monitor = HardwareMonitor()
    specs = monitor.get_specs()
    params = extract_params(model_name)
    quant = infer_quant_from_name(model_name)
    use_case_key = determine_use_case_key(model_name)
    mode = "GPU" if specs.get("has_gpu") else "CPU"

    result = {
        "name": model_name,
        "params": params,
        "quant": quant,
        "use_case_key": use_case_key,
        "mode": mode,
        "_size_gb": estimate_model_size_gb(model_name),
    }
    # Attach runtime facts for an installed Ollama model when available
    # (graceful: None when Ollama/facts are unavailable -> heuristic scoring).
    facts = fetch_ollama_model_facts(model_name)
    if facts:
        result["model_facts"] = facts
        disk_bytes = facts.get("disk_size_bytes")
        if isinstance(disk_bytes, (int, float)) and disk_bytes > 0:
            result["_size_gb"] = disk_bytes / 1024**3
    enrich_result_with_scores(result, specs)
    size_gb = result["_size_gb"]
    provenance = result["score_provenance"]

    speed_measured = provenance["speed"].get("measured", False)
    console.print(f"\n[bold cyan]Scores for {model_name}[/bold cyan]\n")
    if speed_measured:
        console.print("Speed is measured from a local calibration; other dimensions are heuristic estimates.")
    else:
        console.print("Heuristic estimates; no runtime benchmark was performed.")
    console.print(f"  Params:    {params}")
    console.print(f"  Quant:     {quant}")
    console.print(f"  Size:      ~{size_gb:.1f} GB")
    console.print(f"  Use Case:  {use_case_key}")
    console.print(f"  Mode:      {mode}")
    console.print()
    console.print(f"  Quality:   [bold]{result['score_quality']}[/bold]/100")
    console.print(
        f"  Speed:     [bold]{result['score_speed']}[/bold]/100 ({result['estimated_tok_s']:.0f} tok/s)"
    )
    console.print(f"  Fit:       [bold]{result['score_fit']}[/bold]/100")
    console.print(f"  Context:   [bold]{result['score_context']}[/bold]/100")
    console.print()
    console.print(
        f"  Composite: [bold green]{result['score_composite']}[/bold green]/100 ({use_case_key} weights)"
    )
    for dimension in ("quality", "speed", "fit", "context"):
        console.print(f"  {dimension.title()}: {provenance[dimension]['limitation']}")
    fit_prov = provenance.get("fit", {})
    if fit_prov.get("basis") == "kv_inclusive_memory":
        console.print(
            f"  Fit includes KV cache at {fit_prov['target_context']} tokens "
            f"(required ~{fit_prov['required_gb']} GB)"
        )
    ctx_prov = provenance.get("context", {})
    if ctx_prov.get("basis") == "declared_context_capacity":
        console.print(
            f"  Context from declared capacity: {ctx_prov['declared_supported_context']} tokens "
            f"vs target {ctx_prov['target_context']}"
        )
    speed_basis = provenance["speed"]
    console.print(f"  Bandwidth assumption: {speed_basis['bandwidth_gb_s']} GB/s ({speed_basis['bandwidth_source']})")
    if speed_measured:
        console.print(
            f"  Measured speed: {speed_basis['measured_tok_s']} tok/s "
            f"(source: {speed_basis.get('calibration_source')}, context: {speed_basis.get('calibration_context')})"
        )
    console.print()


@cli.group()
def calibration():
    """Manage per-machine speed calibrations (measurement-first personal loop)."""


@calibration.command("add")
@click.option(
    "--report", "report_path", type=click.Path(exists=True, dir_okay=False), required=True,
    help="A measured runtime_calibration report (from scripts/calibrate_ollama.py).",
)
def calibration_add(report_path):
    """Derive and persist a speed calibration from a measured calibration report."""
    from llm_model_explorer.core.calibration import calibration_from_report, save_calibration

    try:
        with open(report_path, encoding="utf-8") as handle:
            report = json.load(handle)
        entry = calibration_from_report(report)
        target = save_calibration(entry)
    except (OSError, ValueError, TypeError) as exc:
        raise click.ClickException(str(exc)) from exc
    console.print(
        f"[green]Saved calibration[/green] for {escape(entry['model'])} "
        f"({entry['backend']}/{entry['mode']}): {entry['measured_tok_s']} tok/s"
    )
    console.print(f"  Store: {escape(str(target))}")


@cli.command()
def cache_clear():
    """Clear the model metadata cache."""
    cache_db.init_db()
    cache_db.cleanup_old_entries(max_per_source=0, ttl_seconds=0)
    console.print("[green]Cache cleared successfully[/green]")


@cli.command("download-plan")
@click.argument("repository")
@click.argument("filename")
@click.option("--revision", default=None, help="Resolve a specified upstream revision.")
@click.option("--offline", is_flag=True, help="Plan unknown metadata without network requests.")
@click.option("--allow-unknown-size", is_flag=True, help="Acknowledge an unknown disk requirement.")
@click.option("--json", "json_output", is_flag=True, help="Emit the versioned plan JSON.")
def download_plan(repository, filename, revision, offline, allow_unknown_size, json_output):
    """Inspect one exact HF file's destination and disk budget; never queue it."""
    import json
    import re

    from llm_model_explorer.core.artifacts import hf_artifact_metadata
    from llm_model_explorer.downloads.download_manager import validate_hf_target_file
    from llm_model_explorer.downloads.preflight import plan_hf_download

    try:
        validate_hf_target_file(filename)
        info = None
        if not offline:
            from huggingface_hub import HfApi
            from huggingface_hub.errors import HfHubHTTPError
            from requests.exceptions import RequestException

            try:
                info = HfApi(token=config.resolved_hf_token()).model_info(repository, revision=revision, files_metadata=True, timeout=10)
            except (HfHubHTTPError, RequestException, OSError, ValueError) as exc:
                raise click.ClickException("Repository metadata is unavailable. Use doctor for diagnostics or --offline for an explicit unknown plan.") from exc
            if not any(getattr(item, "rfilename", None) == filename for item in info.siblings or []):
                raise click.ClickException("Selected file is absent from repository metadata.")
        artifact = hf_artifact_metadata(repository, filename, info)
        if offline and revision:
            if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
                raise ValueError("Offline revision must be a full immutable commit SHA.")
            artifact["resolved_revision"] = revision
            artifact["revision_status"] = "pinned"
            artifact["revision_origin"] = "requested"
        model = {"source": "Hugging Face", "id": repository, "target_file": filename,
                 "resolved_revision": artifact["resolved_revision"], "artifact_metadata": artifact}
        plan = plan_hf_download(model, config.settings.hf_models_dir, allow_unknown_size=allow_unknown_size)
        plan["artifact_metadata"] = artifact
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    if json_output:
        click.echo(json.dumps(plan, indent=2))
    else:
        click.echo(f"Destination: {plan['destination']}\nFile bytes: {plan['size_bytes']}\nFree bytes: {plan['free_bytes']}\nRequired bytes (with safety margin): {plan['required_bytes']}\nStatus: {plan['status']}\nWarnings: {', '.join(plan['warnings']) or 'none'}")
        click.echo("Read the source/model license terms. This command never queues a download.")


@cli.command()
def cache_stats():
    """Show cache statistics."""
    import sqlite3

    try:
        counts, hw_count = cache_db.get_cache_stats()
    except (sqlite3.Error, OSError) as exc:
        console.print(f"[red]Could not read the cache database:[/red] {escape(str(exc))}")
        raise SystemExit(1) from exc

    console.print("\n[bold]Cache Statistics:[/bold]")
    if not counts:
        console.print("  model cache: empty")
    for source, count in counts:
        console.print(f"  {escape(source)}: {count} entries")
    console.print(f"  hardware snapshots: {hw_count}")
    console.print()


@cli.command()
@click.option("--offline", is_flag=True, help="Check local configuration without network access.")
@click.option("--json", "json_output", is_flag=True, help="Emit shareable JSON diagnostics.")
@click.option(
    "--timeout",
    type=click.FloatRange(min=0, max=30, min_open=True),
    default=3.0,
    show_default=True,
    help="Total network wait budget in seconds.",
)
def doctor(offline: bool, json_output: bool, timeout: float):
    """Diagnose storage, runtime reachability, and TLS without exposing private configuration."""
    import json

    from llm_model_explorer.core.diagnostics import collect_diagnostics

    report = collect_diagnostics(config.settings, offline=offline, timeout=timeout)
    report["app_version"] = get_version()
    if json_output:
        click.echo(json.dumps(report, indent=2))
    else:
        click.echo(f"AI Model Explorer {get_version()} diagnostics: {report['status']}")
        for item in report["checks"]:
            details = f" (version {item['version']})" if "version" in item else ""
            if "free_bytes" in item:
                details += f" ({item['free_bytes'] / 1024**3:.1f} GiB free)"
            click.echo(f"{item['name']}: {item['status']} / {item['code']}{details}")
            if item["action"]:
                click.echo(f"  {item['action']}")
    if report["status"] == "error":
        raise click.exceptions.Exit(1)


@cli.command()
def version():
    """Show version information."""
    console.print(f"AI Model Explorer v{get_version()}")


if __name__ == "__main__":
    cli()
