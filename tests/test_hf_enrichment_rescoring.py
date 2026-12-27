"""HF detail enrichment refreshes the size used for scoring (#189)."""

from llm_model_explorer.core import cache_db
from llm_model_explorer.core.scoring import enrich_result_with_scores
from llm_model_explorer.providers.hf_provider import enrich_hf_model_details

SPECS = {
    "has_gpu": True,
    "gpu_name": "NVIDIA GeForce RTX 4090",
    "vram_total": 24.0,
    "vram_free": 24.0,
    "ram_total": 32.0,
    "ram_free": 32.0,
}


def test_cached_exact_size_updates_size_gb_and_scores(tmp_path, monkeypatch):
    db_path = tmp_path / "cache.db"
    monkeypatch.setattr("llm_model_explorer.config.settings.cache_db_path", db_path)
    monkeypatch.setattr(cache_db, "_cache_db_path", db_path)
    cache_db._close_conn()
    try:
        cache_db.set_model_cache(
            "huggingface",
            "org/Big-Model-GGUF",
            {"size_gb": 40.0, "target_file": "Big-Model-70B-Q4_K_M.gguf"},
        )
        model = {
            "id": "org/Big-Model-GGUF",
            "name": "Big-Model-GGUF",
            "params": "70B",
            "quant": "GGUF",
            "size": "~4.0 GB",
            "_size_gb": 4.0,
            "mode": "[green]GPU[/green]",
            "fit": "[bold green]Perfect[/bold green]",
        }
        enrich_result_with_scores(model, SPECS)
        assert model["score_provenance"]["size_gb"] == 4.0

        enrich_hf_model_details(model, SPECS, None)

        assert model["metadata_fetch_status"] == "cached"
        assert model["_size_gb"] == 40.0
        assert model["size"] == "40.0 GB"
        assert model["quant"] == "Q4_K_M"
        assert "Perfect" not in model["fit"]
        # Scores were recomputed from the exact size, not left at the estimate.
        assert model["score_provenance"]["size_gb"] == 40.0
    finally:
        cache_db._close_conn()
