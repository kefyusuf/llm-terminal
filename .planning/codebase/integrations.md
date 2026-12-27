---
generated: true
generated_from: dd7e3bf914b210149e50c023fc48ade5b2ee2876
generated_at: 2026-12-15
generator: .agents/prompts/refresh-context.md@v1
sources: [pyproject.toml, config.py, core/endpoint_url.py, core/http_client.py, providers/capabilities.py]
---

# Integrations

All HTTP goes through shared pooled `requests` sessions
(`src/llm_model_explorer/core/http_client.py`: `get_session()` for ordinary traffic,
`create_session()` for owned per-operation sessions). Endpoint base
URLs are validated by `src/llm_model_explorer/core/endpoint_url.py` before use.

## Hugging Face (`src/llm_model_explorer/providers/hf_provider.py`)

- `HfApi.list_models` (`filter="gguf"`) for search; `model_info`
  (10s timeout) for detail enrichment. Auth token from
  `config.settings.hf_token` (`AIMODEL_HF_TOKEN`/`HF_TOKEN`).
- hf_hub 0.36.x exposes no timeout on `list_models` and its pagination
  issues `session.get` without one, so listing is materialized in a
  daemon thread bounded at 30s (`_list_models_bounded`); expiry is a
  retryable `RequestException`.
- Retries: bounded exponential backoff; a `Retry-After` delay over 30s
  is reported to the user instead of sleeping. GGUF filename/quant
  parsing handles hyphenated and split-shard names.

## Ollama (`src/llm_model_explorer/providers/ollama_provider.py`)

- Local API base `config.settings.ollama_api_base` (default
  `http://localhost:11434`): `/api/tags` for installed models,
  `/api/pull` streaming for downloads (`src/llm_model_explorer/downloads/backends.py`).
- Registry search/detail pages on ollama.com are scraped HTML
  (BeautifulSoup): query is `urlencode`d, candidate names are validated
  with `is_valid_ollama_model_name`, detail URLs are quoted, redirects
  are not followed, and bodies are capped at 2 MB
  (`_bounded_response_text`). Detail metadata is cached in SQLite (24h).
- Detail fetches after search are bounded to the returned page and run
  through a capped metadata batch (max 4 concurrent clients).

## LM Studio (`src/llm_model_explorer/providers/lmstudio_provider.py`)

- OpenAI-compatible local API at `LMSTUDIO_HOST`
  (default `http://localhost:1234`): `GET /v1/models`. Response parsing
  fills size/fit estimates for rows the API returns without metadata.

## Docker Model Runner (`src/llm_model_explorer/providers/docker_provider.py`)

- Local API at `DOCKER_MODEL_RUNNER_HOST`
  (default `http://localhost:12434`): `GET /models`. No page-offset
  contract exists, so results always report `has_more_pages=False`.

## MLX (`src/llm_model_explorer/providers/mlx_provider.py`)

- Scans local MLX cache roots; filesystem failures degrade to partial
  results with structured diagnostics, and a true global result limit
  is enforced across roots.

## Hardware probes (`src/llm_model_explorer/core/hardware.py`)

- psutil for CPU/RAM; NVML via `nvidia-ml-py` for NVIDIA GPUs
  (bandwidth/version lookups are map-based, not linear scans), with
  vendor fallbacks when probes partially fail.
- Platform probes (registry on Windows, `sysctl` on macOS) run as
  fixed-argv subprocesses with explicit timeouts; NVML is shut down on
  probe failure paths.
