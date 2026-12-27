"""LM Studio results carry size and fit estimates so they are scored (#189)."""

from llm_model_explorer.providers.lmstudio_provider import LMStudioProvider


class _Response:
    status_code = 200

    def __init__(self):
        self.headers = {}

    def json(self):
        return {
            "data": [
                {"id": "lmstudio-community/Meta-Llama-3.1-8B-Instruct-Q4_K_M"},
                {"id": "qwen2.5-coder-7b-instruct"},
            ]
        }


class _Session:
    def get(self, *_args, **_kwargs):
        return _Response()


GPU_SPECS = {
    "has_gpu": True,
    "gpu_name": "NVIDIA GeForce RTX 4090",
    "vram_total": 24.0,
    "vram_free": 24.0,
    "ram_total": 64.0,
    "ram_free": 64.0,
}


def test_lmstudio_results_are_scored_from_name_estimates(monkeypatch):
    monkeypatch.setattr("llm_model_explorer.providers.lmstudio_provider.get_session", lambda: _Session())

    result = LMStudioProvider().search("", GPU_SPECS)

    assert len(result.results) == 2
    llama, qwen = result.results
    assert llama["name"] == "lmstudio-community/Meta-Llama-3.1-8B-Instruct-Q4_K_M"
    assert llama["params"] == "8B"
    assert llama["quant"] == "Q4_K_M"
    assert qwen["use_case_key"] == "coding"
    for model in result.results:
        assert model["_size_gb"] > 0
        assert "No Fit" not in model["fit"]
        assert model["size"].startswith("~")
        assert model["estimated_tok_s"] > 0
