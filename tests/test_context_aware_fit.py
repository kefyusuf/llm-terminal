"""Context-aware fit verdict from the gated KV formula (facts path) (#275).

KV-inclusive required memory (weights + KV cache + overhead) is classified
against detected total capacity. Unsupported scenarios return ``unknown`` —
no false verdict. Heuristic; no runtime allocation measured.
"""

from __future__ import annotations

from llm_model_explorer.core.model_facts import context_aware_fit, memory_scenario

FACTS = {
    "schema_version": 1,
    "kind": "model_facts",
    "architecture": "llama",
    "declared_supported_context": 8192,
    "layers": 32,
    "kv_heads": 8,
    "key_head_dim": 128,
    "value_head_dim": 128,
    "disk_size_bytes": int(4.8 * 1024**3),
    "model_digest": "fixture",
}


def _specs(vram, ram):
    return {"vram_total": vram, "ram_total": ram}


class TestFitVerdicts:
    def test_fits_gpu(self):
        r = context_aware_fit(FACTS, _specs(24, 64), requested_context=4096)
        assert r["fit"] == "GPU"
        assert r["required_gb"] > 4.8  # KV + overhead on top of weights

    def test_offload_gpu_cpu(self):
        r = context_aware_fit(FACTS, _specs(4, 16), requested_context=4096)
        assert r["fit"] == "GPU+CPU"

    def test_cpu_only_when_no_gpu(self):
        r = context_aware_fit(FACTS, _specs(0, 16), requested_context=4096)
        assert r["fit"] == "CPU"

    def test_no_fit_when_too_small(self):
        r = context_aware_fit(FACTS, _specs(0, 4), requested_context=4096)
        assert r["fit"] == "No Fit"

    def test_kv_makes_requirement_grow_with_context(self):
        small = context_aware_fit(FACTS, _specs(24, 64), requested_context=1024)
        large = context_aware_fit(FACTS, _specs(24, 64), requested_context=8192)
        assert large["required_gb"] > small["required_gb"]

    def test_kv_inclusive_exceeds_weights_only(self):
        r = context_aware_fit(FACTS, _specs(24, 64), requested_context=8192)
        weights_gb = FACTS["disk_size_bytes"] / 1024**3
        assert r["required_gb"] > weights_gb
        # Matches the scenario's KV-inclusive components.
        comp = r["scenario"]["components"]
        expected = (comp["weight_proxy_bytes"] + comp["kv_cache_bytes"] + comp["reserved_overhead_bytes"]) / 1024**3
        assert r["required_gb"] == round(expected, 2)


class TestGating:
    def test_unsupported_architecture_unknown(self):
        facts = {**FACTS, "architecture": "gpt_neox"}
        r = context_aware_fit(facts, _specs(24, 64), requested_context=4096)
        assert r["fit"] == "unknown"
        assert r["reason"] == "unsupported_architecture"
        assert r["required_gb"] is None

    def test_context_beyond_declared_support_unknown(self):
        r = context_aware_fit(FACTS, _specs(24, 64), requested_context=16384)
        assert r["fit"] == "unknown"
        assert r["reason"] == "context_exceeds_declared_support"

    def test_insufficient_metadata_unknown(self):
        facts = {k: v for k, v in FACTS.items() if k != "layers"}
        r = context_aware_fit(facts, _specs(24, 64), requested_context=4096)
        assert r["fit"] == "unknown"
        assert r["reason"] == "insufficient_metadata"

    def test_provenance_heuristic(self):
        r = context_aware_fit(FACTS, _specs(24, 64), requested_context=4096)
        assert r["provenance"]["kind"] == "heuristic"
        assert r["provenance"]["measured"] is False
        assert r["provenance"]["runtime_allocation_measured"] is False


class TestScenarioReuse:
    def test_scenario_matches_memory_scenario(self):
        r = context_aware_fit(FACTS, _specs(24, 64), requested_context=4096)
        direct = memory_scenario(FACTS, requested_context=4096, kv_device="gpu")
        assert r["scenario"]["estimated_gpu_bytes"] == direct["estimated_gpu_bytes"]
        assert r["scenario"]["components"]["kv_cache_bytes"] == direct["components"]["kv_cache_bytes"]


class TestCliPlanFacts:
    def _facts_file(self, tmp_path):
        import json

        facts = {**FACTS, "model": "llama-3-8b", "model_digest": "a" * 64}
        path = tmp_path / "facts.json"
        path.write_text(json.dumps(facts), encoding="utf-8")
        return str(path)

    def test_plan_facts_json_includes_context_aware_fit(self, tmp_path, monkeypatch):
        from types import SimpleNamespace

        from click.testing import CliRunner

        from llm_model_explorer import cli

        monkeypatch.setattr(
            "llm_model_explorer.core.hardware.HardwareMonitor",
            lambda: SimpleNamespace(get_specs=lambda: {"vram_total": 24, "ram_total": 64}),
        )
        result = CliRunner().invoke(
            cli.cli, ["plan", "llama-3-8b", "--context", "4096", "--facts", self._facts_file(tmp_path), "--json"]
        )
        assert result.exit_code == 0, result.output
        import json

        data = json.loads(result.stdout)
        fit = data["context_aware_fit"]
        assert fit["fit"] == "GPU"
        assert fit["required_gb"] > 4.8
        assert fit["provenance"]["measured"] is False
        # Existing fields preserved.
        assert data["metadata_plan"]["status"] == "estimated"
        assert data["plans"]

    def test_plan_facts_prints_fit_line(self, tmp_path, monkeypatch):
        from types import SimpleNamespace

        from click.testing import CliRunner

        from llm_model_explorer import cli

        monkeypatch.setattr(
            "llm_model_explorer.core.hardware.HardwareMonitor",
            lambda: SimpleNamespace(get_specs=lambda: {"vram_total": 0, "ram_total": 4}),
        )
        result = CliRunner().invoke(
            cli.cli, ["plan", "llama-3-8b", "--context", "4096", "--facts", self._facts_file(tmp_path)]
        )
        assert result.exit_code == 0, result.output
        assert "Context-aware fit at 4096 tokens: No Fit" in result.output
