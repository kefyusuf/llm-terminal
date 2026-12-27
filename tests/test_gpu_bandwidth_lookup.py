"""GPU bandwidth lookup must not fall back to an unrelated card (#189)."""

import pytest

from llm_model_explorer.core.scoring import find_gpu_bandwidth


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("NVIDIA GeForce RTX 5090", 1792),
        ("NVIDIA GeForce RTX 5080", 960),
        ("NVIDIA GeForce RTX 5070 Ti", 896),
        ("NVIDIA GeForce RTX 5060", 448),
        ("NVIDIA GeForce RTX 4060 Ti", 288),
        ("NVIDIA GeForce RTX 4060", 272),
        ("NVIDIA GeForce RTX 3060 Laptop GPU", 360),
        ("NVIDIA A10", 600),
        ("NVIDIA A100 80GB PCIe", 2039),
        ("NVIDIA L40S", 864),
        ("NVIDIA L4", 300),
        ("Apple M2 Max", 400),
        ("Apple M2", 100),
        ("Intel(R) Arc(TM) A770 Graphics", 560),
    ],
)
def test_known_gpus_resolve_to_their_own_bandwidth(name, expected):
    assert find_gpu_bandwidth(name) == expected


def test_model_number_is_matched_as_a_whole_token():
    # "A10" used to match inside "A100", returning the A10's 600 GB/s.
    assert find_gpu_bandwidth("NVIDIA A100-SXM4-80GB") == 1555


@pytest.mark.parametrize(
    "name",
    [
        "NVIDIA RTX 6000 Ada Generation",
        "NVIDIA GeForce GTX 1650",
        "NVIDIA GeForce RTX Super Future Card",
        "Apple M9 Ultra",
    ],
)
def test_unknown_gpus_are_not_matched_on_brand_words(name):
    # Brand words such as "RTX", "Super" or "Ultra" used to map to whichever
    # table entry was listed last for that word (an unknown RTX got 336 GB/s).
    assert find_gpu_bandwidth(name) is None


def test_empty_name_has_no_bandwidth():
    assert find_gpu_bandwidth("") is None
