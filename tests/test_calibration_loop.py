"""Measurement-first personal calibration loop: per-model measured speed (#278).

A calibration applies only to the exact model/backend/mode (marked measured);
other models stay heuristic. No extrapolation, no overclaiming.
"""

from __future__ import annotations

import json

import pytest

from llm_model_explorer.core import calibration
from llm_model_explorer.core.scoring import enrich_result_with_scores, score_model

REPORT = {
    "schema_version": 1,
    "kind": "runtime_calibration",
    "status": "measured",
    "hardware": {"backend": "cuda", "gpu_name": "NVIDIA GeForce RTX 4090"},
    "model_facts": {"model": "llama-3-8b", "disk_size_bytes": int(4.8 * 1024**3)},
    "prediction": {"mode": "GPU"},
    "workload": {"requested_context": 4096},
    "summary": {"generation_tok_s": {"median": 42.0}},
}
SPECS = {"gpu_name": "NVIDIA GeForce RTX 4090", "vram_total": 24, "ram_total": 64, "backend": "cuda"}


@pytest.fixture(autouse=True)
def _reset_cache():
    calibration._cache.update(path=None, mtime=None, data={})
    yield
    calibration._cache.update(path=None, mtime=None, data={})


class TestDerivation:
    def test_derives_entry_from_measured_report(self):
        entry = calibration.calibration_from_report(REPORT)
        assert entry["model"] == "llama-3-8b"
        assert entry["backend"] == "cuda"
        assert entry["mode"] == "GPU"
        assert entry["measured_tok_s"] == 42.0
        assert entry["size_gb"] == pytest.approx(4.8, abs=0.01)
        assert entry["workload_context"] == 4096
        assert entry["source"] == "ollama_calibration"
        assert entry["kind"] == "speed_calibration"

    def test_rejects_non_measured_report(self):
        with pytest.raises(ValueError):
            calibration.calibration_from_report({**REPORT, "status": "estimated"})
        with pytest.raises(ValueError):
            calibration.calibration_from_report({**REPORT, "kind": "model_facts"})

    def test_rejects_missing_median_or_identity(self):
        with pytest.raises(ValueError):
            calibration.calibration_from_report({**REPORT, "summary": {}})
        with pytest.raises(ValueError):
            calibration.calibration_from_report({**REPORT, "model_facts": {}})


class TestStore:
    def test_round_trip_and_replace(self, tmp_path):
        path = tmp_path / "cal.json"
        entry = calibration.calibration_from_report(REPORT)
        calibration.save_calibration(entry, path=path)
        loaded = calibration.load_calibration("llama-3-8b", "cuda", "GPU", path=path)
        assert loaded["measured_tok_s"] == 42.0
        # Replace same key.
        calibration.save_calibration({**entry, "measured_tok_s": 50.0}, path=path)
        loaded = calibration.load_calibration("llama-3-8b", "cuda", "GPU", path=path)
        assert loaded["measured_tok_s"] == 50.0
        assert len(json.loads(path.read_text())["entries"]) == 1

    def test_missing_store_returns_none(self, tmp_path):
        assert calibration.load_calibration("x", "cuda", "GPU", path=tmp_path / "absent.json") is None

    def test_key_mismatch_returns_none(self, tmp_path):
        path = tmp_path / "cal.json"
        calibration.save_calibration(calibration.calibration_from_report(REPORT), path=path)
        assert calibration.load_calibration("other-model", "cuda", "GPU", path=path) is None
        assert calibration.load_calibration("llama-3-8b", "rocm", "GPU", path=path) is None
        assert calibration.load_calibration("llama-3-8b", "cuda", "CPU", path=path) is None


class TestScoringOverride:
    def _score(self, calibration_entry=None, model="llama-3-8b", mode="GPU"):
        return score_model(
            model_name=model, size_gb=4.8, params="8B", quant="Q4_K_M",
            use_case_key="general", specs=SPECS, mode=mode, calibration=calibration_entry,
        )

    def test_matching_calibration_uses_measured_speed(self):
        entry = calibration.calibration_from_report(REPORT)
        result = self._score(entry)
        assert result.estimated_tok_s == 42.0
        speed = result.provenance["speed"]
        assert speed["measured"] is True
        assert speed["basis"] == "measured_calibration"
        assert speed["measured_tok_s"] == 42.0
        assert speed["calibration_source"] == "ollama_calibration"
        # Composite stays heuristic (other dimensions are not measured).
        assert result.provenance["kind"] == "heuristic"
        assert result.provenance["measured"] is False

    def test_no_calibration_is_heuristic(self):
        result = self._score(None)
        assert result.provenance["speed"].get("measured", False) is False
        assert result.provenance["speed"]["basis"] == "bandwidth_size_efficiency"
        assert result.estimated_tok_s != 42.0

    def test_mismatched_model_no_override(self):
        entry = calibration.calibration_from_report(REPORT)
        result = self._score(entry, model="mistral-7b")
        assert result.provenance["speed"].get("measured", False) is False

    def test_mismatched_mode_no_override(self):
        entry = calibration.calibration_from_report(REPORT)
        result = self._score(entry, mode="CPU")
        assert result.provenance["speed"].get("measured", False) is False


class TestEnrichment:
    def test_enrich_uses_store_when_present(self, tmp_path, monkeypatch):
        path = tmp_path / "cal.json"
        monkeypatch.setattr(calibration, "store_path", lambda: path)
        calibration.save_calibration(calibration.calibration_from_report(REPORT), path=path)
        result = {"name": "llama-3-8b", "params": "8B", "quant": "Q4_K_M",
                  "use_case_key": "general", "mode": "GPU", "_size_gb": 4.8}
        enrich_result_with_scores(result, SPECS)
        assert result["estimated_tok_s"] == 42.0
        assert result["score_provenance"]["speed"]["measured"] is True

    def test_enrich_without_store_unchanged(self, tmp_path, monkeypatch):
        monkeypatch.setattr(calibration, "store_path", lambda: tmp_path / "absent.json")
        result = {"name": "llama-3-8b", "params": "8B", "quant": "Q4_K_M",
                  "use_case_key": "general", "mode": "GPU", "_size_gb": 4.8}
        enrich_result_with_scores(result, SPECS)
        assert result["score_provenance"]["speed"].get("measured", False) is False


class TestCli:
    def test_calibration_add_and_scores(self, tmp_path, monkeypatch):
        from types import SimpleNamespace

        from click.testing import CliRunner

        from llm_model_explorer import cli

        path = tmp_path / "cal.json"
        monkeypatch.setattr(calibration, "store_path", lambda: path)
        monkeypatch.setattr(
            cli, "HardwareMonitor",
            lambda: SimpleNamespace(get_specs=lambda: {**SPECS, "has_gpu": True}),
        )
        report_file = tmp_path / "report.json"
        report_file.write_text(json.dumps(REPORT), encoding="utf-8")

        add = CliRunner().invoke(cli.cli, ["calibration", "add", "--report", str(report_file)])
        assert add.exit_code == 0, add.output
        assert "Saved calibration" in add.output

        scores = CliRunner().invoke(cli.cli, ["scores", "llama-3-8b"])
        assert scores.exit_code == 0, scores.output
        assert "measured from a local calibration" in scores.output
        assert "42.0 tok/s" in scores.output

    def test_calibration_add_rejects_non_measured(self, tmp_path):
        from click.testing import CliRunner

        from llm_model_explorer import cli

        report_file = tmp_path / "report.json"
        report_file.write_text(json.dumps({**REPORT, "status": "estimated"}), encoding="utf-8")
        result = CliRunner().invoke(cli.cli, ["calibration", "add", "--report", str(report_file)])
        assert result.exit_code != 0
