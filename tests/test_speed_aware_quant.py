"""Speed-aware quantization selection: avoid a slower 'optimal' quant (#284).

select_best_quant maximizes quality that fits; select_speed_aware_quant picks
the fastest acceptable-quality quant (smaller = faster at fixed hardware).
"""

from __future__ import annotations

from llm_model_explorer.core.model_intelligence import (
    estimate_param_count_gb,
    select_best_quant,
    select_speed_aware_quant,
)


class TestSpeedAwareQuant:
    def test_picks_faster_q4_over_q8_when_both_fit(self):
        # 7B params, 24GB VRAM: Q8_0 (~7.5GB) and Q4_K_M (~4.35GB) both fit GPU.
        speed = select_speed_aware_quant(7.0, 24.0, 32.0)
        quality = select_best_quant(7.0, 24.0, 32.0)
        assert speed is not None and quality is not None
        assert speed[0] == "Q4_K_M"
        assert quality[0] == "Q8_0"
        assert speed[1] < quality[1]  # smaller => faster
        assert speed[2] == "GPU"

    def test_quality_floor_respected(self):
        # With a high floor only Q8_0 is acceptable.
        result = select_speed_aware_quant(7.0, 24.0, 32.0, min_quality_rank=9)
        assert result is not None
        assert result[0] == "Q8_0"

    def test_prefers_gpu_mode(self):
        result = select_speed_aware_quant(14.0, 24.0, 32.0)
        assert result is not None
        assert result[0] == "Q4_K_M"
        assert result[2] == "GPU"

    def test_falls_back_to_offload(self):
        result = select_speed_aware_quant(14.0, 8.0, 32.0)
        assert result is not None
        assert result[2] in ("GPU+CPU", "CPU")

    def test_none_when_nothing_fits(self):
        assert select_speed_aware_quant(70.0, 1.0, 2.0) is None

    def test_quality_max_contract_unchanged(self):
        # select_best_quant still maximizes quality that fits.
        assert select_best_quant(7.0, 24.0, 32.0)[0] == "Q8_0"
        assert select_best_quant(1.0, 8.0, 16.0)[0] == "Q8_0"


class TestEstimateParamCount:
    def test_dense_name(self):
        assert estimate_param_count_gb("llama-3-8b") == 8.0

    def test_moe_shared_expert_heuristic(self):
        assert estimate_param_count_gb("mixtral-8x7b") == 8 * 7 * 0.85

    def test_opaque_name_nominal(self):
        assert estimate_param_count_gb("some-opaque-model") == 8.0
