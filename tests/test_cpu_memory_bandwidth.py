"""CPU-mode speed uses system memory bandwidth, not GPU bandwidth (#272).

The memory-bandwidth probe is pure-stdlib (ctypes.memmove) and fails soft.
GPU/GPU+CPU modes are unchanged; MoE active-weight sizing (#269) still applies.
"""

from __future__ import annotations

from llm_model_explorer.core import hardware
from llm_model_explorer.core.memory_bandwidth import measure_memory_bandwidth_gb_s
from llm_model_explorer.core.scoring import estimate_tok_per_s, score_model

GPU = "NVIDIA GeForce RTX 4090"  # 1008 GB/s lookup


class TestProbe:
    def test_returns_positive_bandwidth(self):
        bw = measure_memory_bandwidth_gb_s(buffer_bytes=8 * 1024 * 1024, rounds=2)
        assert bw is not None and bw > 0

    def test_fails_soft_on_invalid_args(self):
        assert measure_memory_bandwidth_gb_s(buffer_bytes=0) is None
        assert measure_memory_bandwidth_gb_s(rounds=0) is None

    def test_fails_soft_on_error(self, monkeypatch):
        def boom(*a, **k):
            raise OSError("no memory")

        monkeypatch.setattr("llm_model_explorer.core.memory_bandwidth.ctypes.create_string_buffer", boom)
        assert measure_memory_bandwidth_gb_s() is None


class TestCpuUsesMemoryBandwidth:
    def test_cpu_uses_provided_memory_bandwidth(self):
        tok = estimate_tok_per_s(4.8, GPU, "CPU", mem_bandwidth_gb_s=25.0)
        assert tok == round(25.0 / 4.8 * 0.90, 1)

    def test_cpu_ignores_gpu_bandwidth(self):
        # Same memory bandwidth, different GPUs => identical CPU throughput.
        a = estimate_tok_per_s(4.8, GPU, "CPU", mem_bandwidth_gb_s=25.0)
        b = estimate_tok_per_s(4.8, "Some Weak GPU", "CPU", mem_bandwidth_gb_s=25.0)
        assert a == b

    def test_cpu_without_probe_uses_default_not_gpu(self):
        tok = estimate_tok_per_s(4.8, GPU, "CPU")
        assert tok == round(30.0 / 4.8 * 0.90, 1)
        # Must not equal the GPU-bandwidth-based value.
        assert tok != estimate_tok_per_s(4.8, GPU, "GPU")

    def test_gpu_mode_unchanged(self):
        assert estimate_tok_per_s(4.8, GPU, "GPU") == round(1008 / 4.8 * 0.55, 1)

    def test_gpu_cpu_offload_unchanged(self):
        assert estimate_tok_per_s(4.8, GPU, "GPU+CPU") == round(1008 / 4.8 * 0.30, 1)


class TestScoreModelCpu:
    def _specs(self, **over):
        s = {"gpu_name": GPU, "vram_total": 24, "ram_total": 64, "backend": "cuda"}
        s.update(over)
        return s

    def test_cpu_score_uses_memory_probe(self):
        scores = score_model(
            model_name="llama-3-8b", size_gb=4.8, params="8B", quant="Q4_K_M",
            use_case_key="general", specs=self._specs(mem_bandwidth_gb_s=25.0), mode="CPU",
        )
        assert scores.estimated_tok_s == round(25.0 / 4.8 * 0.90, 1)
        speed = scores.provenance["speed"]
        assert speed["bandwidth_source"] == "memory_probe"
        assert speed["bandwidth_gb_s"] == 25.0
        assert speed["efficiency"] == 0.90
        assert scores.provenance["kind"] == "heuristic"
        assert scores.provenance["measured"] is False

    def test_cpu_score_without_probe_uses_default(self):
        scores = score_model(
            model_name="llama-3-8b", size_gb=4.8, params="8B", quant="Q4_K_M",
            use_case_key="general", specs=self._specs(), mode="CPU",
        )
        speed = scores.provenance["speed"]
        assert speed["bandwidth_source"] == "memory_default"
        assert speed["bandwidth_gb_s"] == 30.0

    def test_moe_active_size_still_applies_in_cpu_mode(self):
        total = 28.0
        scores = score_model(
            model_name="mixtral-8x7b", size_gb=total, params="8x7B", quant="Q4_K_M",
            use_case_key="general", specs=self._specs(mem_bandwidth_gb_s=25.0), mode="CPU",
        )
        baseline = estimate_tok_per_s(total, GPU, "CPU", mem_bandwidth_gb_s=25.0)
        assert scores.estimated_tok_s > baseline
        assert scores.provenance["speed"]["moe_active_weighting"] is True

    def test_gpu_provenance_source_unchanged(self):
        scores = score_model(
            model_name="llama-3-8b", size_gb=4.8, params="8B", quant="Q4_K_M",
            use_case_key="general", specs=self._specs(), mode="GPU",
        )
        assert scores.provenance["speed"]["bandwidth_source"] == "gpu_lookup"


class TestHardwareSpecs:
    def test_specs_include_memory_bandwidth(self, monkeypatch):
        monkeypatch.setattr(
            "llm_model_explorer.core.memory_bandwidth.measure_memory_bandwidth_gb_s",
            lambda *a, **k: 42.0,
        )
        monitor = hardware.HardwareMonitor.__new__(hardware.HardwareMonitor)
        monitor._mem_bandwidth_gb_s = None
        assert monitor._memory_bandwidth_gb_s() == 42.0
        # Cached: a second call does not re-probe.
        monkeypatch.setattr(
            "llm_model_explorer.core.memory_bandwidth.measure_memory_bandwidth_gb_s",
            lambda *a, **k: 99.0,
        )
        assert monitor._memory_bandwidth_gb_s() == 42.0

    def test_probe_failure_caches_zero(self, monkeypatch):
        monkeypatch.setattr(
            "llm_model_explorer.core.memory_bandwidth.measure_memory_bandwidth_gb_s",
            lambda *a, **k: None,
        )
        monitor = hardware.HardwareMonitor.__new__(hardware.HardwareMonitor)
        monitor._mem_bandwidth_gb_s = None
        assert monitor._memory_bandwidth_gb_s() == 0.0
