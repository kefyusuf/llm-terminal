"""KV/context-aware search-result scoring (target-context config + facts) (#287).

With architecture facts, fit uses KV-inclusive memory and context uses declared
capacity; without facts the legacy size proxies stand. Facts come from Ollama
/api/show for installed models (graceful when unavailable).
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

from llm_model_explorer import cli, config
from llm_model_explorer.core import model_facts as mf
from llm_model_explorer.core.scoring import enrich_result_with_scores

FACTS = {
    "schema_version": 1,
    "kind": "model_facts",
    "model": "llama3:8b",
    "architecture": "llama",
    "declared_supported_context": 8192,
    "layers": 32,
    "kv_heads": 8,
    "key_head_dim": 128,
    "value_head_dim": 128,
    "disk_size_bytes": int(4.7 * 1024**3),
}
SPECS = {
    "vram_total": 24.0,
    "ram_total": 32.0,
    "gpu_bandwidth_gb_s": 500.0,
    "mem_bandwidth_gb_s": 30.0,
    "has_gpu": True,
    "gpu_name": "GPU",
    "backend": "cuda",
}


@contextmanager
def _session_ctx(session):
    yield session


class TestTargetContextConfig:
    def test_default(self):
        assert config.Settings().target_context == 4096

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("AIMODEL_TARGET_CONTEXT", "8192")
        assert config.Settings().target_context == 8192

    def test_bounded(self, monkeypatch):
        monkeypatch.setenv("AIMODEL_TARGET_CONTEXT", "0")
        with pytest.raises(ValueError):
            config.Settings()


class TestKvAwareFitScore:
    def test_required_includes_kv_above_weights(self):
        result = mf.kv_aware_fit_score(FACTS, SPECS, 4096, "GPU")
        assert result is not None
        score, required = result
        weights_only = FACTS["disk_size_bytes"] / 1024**3
        assert required > weights_only  # KV + overhead added
        assert 0 <= score <= 100

    def test_none_for_unsupported_architecture(self):
        facts = {**FACTS, "architecture": "qwen2"}
        assert mf.kv_aware_fit_score(facts, SPECS, 4096, "GPU") is None

    def test_none_when_context_exceeds_support(self):
        assert mf.kv_aware_fit_score(FACTS, SPECS, 16384, "GPU") is None


class TestContextCapacityScore:
    def test_full_support_with_headroom(self):
        result = mf.context_capacity_score(FACTS, 4096)
        assert result is not None
        score, declared = result
        assert declared == 8192
        assert score >= 80

    def test_penalized_when_target_exceeds_declared(self):
        result = mf.context_capacity_score(FACTS, 16384)
        assert result is not None
        score, _ = result
        assert score < 80

    def test_none_without_declared_context(self):
        facts = {**FACTS, "declared_supported_context": None}
        assert mf.context_capacity_score(facts, 4096) is None


class TestEnrichmentFactsGating:
    def _result(self, with_facts):
        r = {
            "name": "llama3-8b-q4_k_m",
            "params": "8B",
            "quant": "Q4_K_M",
            "use_case_key": "general",
            "mode": "GPU",
            "_size_gb": 4.7,
        }
        if with_facts:
            r["model_facts"] = FACTS
        return r

    def test_with_facts_uses_kv_fit_and_context_capacity(self, monkeypatch):
        monkeypatch.setattr(config.settings, "target_context", 4096)
        r = enrich_result_with_scores(self._result(True), SPECS)
        assert r["score_provenance"]["fit"]["basis"] == "kv_inclusive_memory"
        assert r["score_provenance"]["context"]["basis"] == "declared_context_capacity"
        assert r["score_provenance"]["fit"]["required_gb"] > 4.7

    def test_without_facts_unchanged(self, monkeypatch):
        monkeypatch.setattr(config.settings, "target_context", 4096)
        r = enrich_result_with_scores(self._result(False), SPECS)
        assert r["score_provenance"]["fit"]["basis"] != "kv_inclusive_memory"
        assert r["score_provenance"]["context"]["basis"] != "declared_context_capacity"


def _facts_session():
    session = MagicMock()

    def get(url, timeout=None):
        if "version" in url:
            return SimpleNamespace(status_code=200, json=lambda: {"version": "0.3.0"})
        return SimpleNamespace(
            status_code=200,
            json=lambda: {"models": [{"name": "llama3:8b", "digest": "a" * 64, "size": int(4.7 * 1024**3)}]},
        )

    session.get.side_effect = get
    session.post.return_value = SimpleNamespace(
        status_code=200,
        json=lambda: {
            "model_info": {
                "general.architecture": "llama",
                "llama.context_length": 8192,
                "llama.block_count": 32,
                "llama.attention.head_count": 32,
                "llama.attention.head_count_kv": 8,
                "llama.embedding_length": 4096,
            },
            "details": {},
            "capabilities": ["completion"],
        },
    )
    return session


class TestFetchOllamaFacts:
    def test_returns_facts_for_installed(self, monkeypatch):
        from llm_model_explorer.providers import ollama_provider as op

        session = _facts_session()
        monkeypatch.setattr(op, "create_session", lambda retry=False: _session_ctx(session))
        facts = op.fetch_ollama_model_facts("llama3:8b")
        assert facts is not None
        assert facts["architecture"] == "llama"
        assert facts["declared_supported_context"] == 8192

    def test_none_when_not_installed(self, monkeypatch):
        from llm_model_explorer.providers import ollama_provider as op

        session = _facts_session()
        session.get.side_effect = lambda url, timeout=None: SimpleNamespace(
            status_code=200,
            json=lambda: {"version": "0.3.0"} if "version" in url else {"models": []},
        )
        monkeypatch.setattr(op, "create_session", lambda retry=False: _session_ctx(session))
        assert op.fetch_ollama_model_facts("llama3:8b") is None

    def test_none_when_unavailable(self, monkeypatch):
        from requests.exceptions import ConnectionError

        from llm_model_explorer.providers import ollama_provider as op

        def boom(retry=False):
            raise ConnectionError("down")

        monkeypatch.setattr(op, "create_session", boom)
        assert op.fetch_ollama_model_facts("llama3:8b") is None


class TestCliScoresFacts:
    def _invoke(self, monkeypatch, facts):
        monkeypatch.setattr(
            "llm_model_explorer.cli.HardwareMonitor",
            lambda: SimpleNamespace(get_specs=lambda: SPECS),
        )
        monkeypatch.setattr(
            "llm_model_explorer.providers.ollama_provider.fetch_ollama_model_facts",
            lambda name: facts,
        )
        monkeypatch.setattr(config.settings, "target_context", 4096)
        return CliRunner().invoke(cli.cli, ["scores", "llama3-8b-q4_k_m"])

    def test_facts_show_kv_fit(self, monkeypatch):
        result = self._invoke(monkeypatch, FACTS)
        assert result.exit_code == 0, result.output
        assert "Fit includes KV cache" in result.output
        assert "declared capacity" in result.output

    def test_heuristic_without_facts(self, monkeypatch):
        result = self._invoke(monkeypatch, None)
        assert result.exit_code == 0, result.output
        assert "Fit includes KV cache" not in result.output
