"""MoE-aware decode speed: active experts + shared weights, not total size (#269).

Dense models must be unchanged; fit/VRAM keeps using total size. The estimate
stays a heuristic (no measured corpus); the shared-weight fraction is a
documented approximation.
"""

from __future__ import annotations

import pytest

from llm_model_explorer.core.scoring import (
    compute_fit_score,
    estimate_tok_per_s,
    moe_active_size_gb,
    score_model,
)

SPECS = {"gpu_name": "NVIDIA GeForce RTX 4090", "vram_total": 24, "ram_total": 64, "backend": "cuda"}


class TestMoeActiveSize:
    def test_dense_or_invalid_counts_unchanged(self):
        assert moe_active_size_gb(28.0, None, None) == 28.0
        assert moe_active_size_gb(28.0, 0, 0) == 28.0
        assert moe_active_size_gb(28.0, 8, 0) == 28.0
        assert moe_active_size_gb(0.0, 8, 2) == 0.0

    def test_active_ge_total_unchanged(self):
        assert moe_active_size_gb(28.0, 8, 8) == 28.0
        assert moe_active_size_gb(28.0, 2, 8) == 28.0

    def test_active_lt_total_reduces_size(self):
        # Mixtral-8x7B: 8 total / 2 active -> shared 0.10 + 0.90 * 0.25 = 0.325
        active = moe_active_size_gb(28.0, 8, 2)
        assert active == pytest.approx(28.0 * 0.325)
        assert 0 < active < 28.0

    def test_shared_floor_keeps_size_positive(self):
        # Even with a tiny gating ratio, always-read shared weights remain.
        active = moe_active_size_gb(28.0, 256, 1)
        assert active >= 28.0 * 0.10


class TestDenseUnchanged:
    def test_dense_speed_matches_total_size_roofline(self):
        scores = score_model(
            model_name="llama-3-8b", size_gb=4.8, params="8B", quant="Q4_K_M",
            use_case_key="general", specs=SPECS, mode="GPU",
        )
        assert scores.estimated_tok_s == estimate_tok_per_s(4.8, SPECS["gpu_name"], "GPU")
        assert "moe_active_weighting" not in scores.provenance["speed"]

    def test_dense_provenance_stays_heuristic(self):
        scores = score_model(
            model_name="llama-3-70b", size_gb=40.0, params="70B", quant="Q4_K_M",
            use_case_key="general", specs=SPECS, mode="GPU",
        )
        assert scores.provenance["kind"] == "heuristic"
        assert scores.provenance["measured"] is False


class TestMoeSpeed:
    def test_moe_faster_than_total_size_baseline(self):
        total = 28.0
        scores = score_model(
            model_name="mixtral-8x7b", size_gb=total, params="8x7B", quant="Q4_K_M",
            use_case_key="general", specs=SPECS, mode="GPU",
        )
        baseline = estimate_tok_per_s(total, SPECS["gpu_name"], "GPU")
        assert scores.estimated_tok_s > baseline

    def test_moe_uses_active_weight_roofline(self):
        total = 28.0
        scores = score_model(
            model_name="mixtral-8x7b", size_gb=total, params="8x7B", quant="Q4_K_M",
            use_case_key="general", specs=SPECS, mode="GPU",
        )
        active = moe_active_size_gb(total, 8, 2)
        assert scores.estimated_tok_s == estimate_tok_per_s(active, SPECS["gpu_name"], "GPU")

    def test_moe_equals_dense_at_active_size(self):
        # Same active-weight size on the same hardware => same throughput.
        total = 28.0
        moe = score_model(
            model_name="mixtral-8x7b", size_gb=total, params="8x7B", quant="Q4_K_M",
            use_case_key="general", specs=SPECS, mode="GPU",
        )
        active = moe_active_size_gb(total, 8, 2)
        dense_equivalent = estimate_tok_per_s(active, SPECS["gpu_name"], "GPU")
        assert moe.estimated_tok_s == dense_equivalent

    def test_fit_still_uses_total_size(self):
        total = 28.0
        scores = score_model(
            model_name="mixtral-8x7b", size_gb=total, params="8x7B", quant="Q4_K_M",
            use_case_key="general", specs=SPECS, mode="GPU",
        )
        assert scores.fit == compute_fit_score(total, SPECS["vram_total"], SPECS["ram_total"], "GPU")

    def test_moe_provenance_discloses_active_weighting(self):
        scores = score_model(
            model_name="mixtral-8x7b", size_gb=28.0, params="8x7B", quant="Q4_K_M",
            use_case_key="general", specs=SPECS, mode="GPU",
        )
        speed = scores.provenance["speed"]
        assert speed["moe_active_weighting"] is True
        assert speed["active_weight_size_gb"] == pytest.approx(28.0 * 0.325)
        assert speed["moe_shared_weight_fraction"] == 0.10
        assert scores.provenance["kind"] == "heuristic"
        assert scores.provenance["measured"] is False
        assert "active-weight" in speed["limitation"]

    def test_qwen_moe_active_pattern(self):
        # qwen2-57b-a14b-moe parses to 8 total / 2 active experts.
        scores = score_model(
            model_name="qwen2-57b-a14b-moe", size_gb=34.0, params="57B", quant="Q4_K_M",
            use_case_key="general", specs=SPECS, mode="GPU",
        )
        assert scores.estimated_tok_s > estimate_tok_per_s(34.0, SPECS["gpu_name"], "GPU")
        assert scores.provenance["speed"]["moe_active_weighting"] is True
