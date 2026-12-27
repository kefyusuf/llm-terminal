"""Quantization labels parsed from Hugging Face GGUF file names (#189)."""

import pytest

from llm_model_explorer.providers.hf_provider import quant_from_gguf_filename


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("model.Q4_K_M.gguf", "Q4_K_M"),
        # Dots in the model name used to yield "1-8B-Instruct-Q4_K_M".
        ("Llama-3.1-8B-Instruct-Q4_K_M.gguf", "Q4_K_M"),
        ("mistral-7b-instruct-v0.2.Q5_K_S.gguf", "Q5_K_S"),
        ("Meta-Llama-3.1-70B-Instruct-Q3_K_L.gguf", "Q3_K_L"),
        ("Qwen2.5-7B-Instruct-IQ4_XS.gguf", "IQ4_XS"),
        ("Qwen2.5-7B-Instruct-IQ3_XXS.gguf", "IQ3_XXS"),
        ("gemma-2-9b-it-Q8_0-00001-of-00002.gguf", "Q8_0"),
        ("phi-3.5-mini-instruct.BF16.gguf", "BF16"),
        ("sub/dir/Model-f16.gguf", "FP16"),
        ("model-q4_k_m.gguf", "Q4_K_M"),
        ("Model-Q4_K_M_imatrix.gguf", "Q4_K_M"),
        ("model.gguf", "GGUF"),
        ("Qwen2-7B.gguf", "GGUF"),
    ],
)
def test_quant_from_gguf_filename(filename, expected):
    assert quant_from_gguf_filename(filename) == expected
