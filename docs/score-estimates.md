# Score estimates and provenance

Quality, speed, fit, context and composite scores are **heuristic ranking aids**. They are not measured benchmark results, probabilities, accuracy percentages, verified runtime throughput or supported context lengths. This change preserves the existing formulas, numeric fields, ordering and use-case weights.

## What each estimate uses

| Dimension | Current basis | Limits |
| --- | --- | --- |
| Quality | Parameter-count logarithm plus quantization rank | Does not measure task performance, training quality or benchmark accuracy. Missing/unrecognized quantization uses the existing default contribution. |
| Speed / estimated tok/s | GPU bandwidth lookup or backend default (GPU/GPU+CPU modes), or a measured memory-copy bandwidth probe / conservative default (CPU mode), divided by the per-token read size, multiplied by a mode efficiency factor. For MoE models the per-token read size is an active-weight size (active experts plus an assumed always-read shared fraction); for dense models it is the total size | No runtime benchmark. Context length, batching, cache, offload and scheduling are unmeasured. CPU mode is bound by system memory bandwidth, not GPU bandwidth; the copy-bandwidth probe is a conservative read-bandwidth proxy. The MoE shared-weight fraction and CPU efficiency are heuristic approximations, not measured per-architecture values. |
| Fit score | Model-size utilization of total VRAM/RAM and supplied mode | Does not use current free memory or include KV cache/runtime overhead in this score. Separate fit classification may use different inputs. |
| Context | Model-size thresholds | A legacy size proxy, not a measured context window or verified token capacity. Model size does not establish supported context length. |
| Composite | Use-case-weighted heuristic dimensions | A relative ranking under those assumptions, not a universal benchmark. Unknown use cases retain the general weights. |

The bandwidth table is a static repository lookup with existing substring/token matching. A lookup hit is not proof of exact GPU identification or measured bandwidth. Unknown GPUs use a backend default; unknown backends retain the CUDA default. Unknown modes retain the legacy GPU efficiency fallback. `No Fit` or nonpositive size suppresses throughput computation.

For Mixture-of-Experts models, decode is bandwidth-bound on the weights read per token — the active experts plus the shared weights (attention, embeddings, norms, shared experts) that are always read — not on the full model. The speed estimate therefore uses an active-weight size `total_size * (shared + (1 - shared) * active_experts / total_experts)`, with a documented shared-weight fraction (`_MOE_SHARED_WEIGHT_FRACTION`, currently 0.10). This fraction varies by architecture and is a conservative heuristic (it slightly overestimates the active size, so MoE throughput is not overpromised); it is not a measured per-architecture value. Fit/VRAM scoring still uses the total size, because all expert weights must reside in memory. Dense models and MoE models with missing/invalid expert counts (or `active_experts >= total_experts`) use the total size unchanged. Real per-machine validation belongs to the calibration loop, not this heuristic.

For CPU mode, decode is bound by system memory (DDR) bandwidth, not GPU bandwidth. `HardwareMonitor.get_specs()` therefore reports `mem_bandwidth_gb_s`, measured once per monitor instance by a pure-stdlib probe (`ctypes.memmove` copying a buffer larger than L3 across up to 8 threads, best of 3). Memory *copy* bandwidth (read + write) is a conservative proxy for the read bandwidth decode uses; the CPU efficiency factor (`_MODE_EFFICIENCY["CPU"]`, currently 0.90) and the fallback default (`_DEFAULT_MEM_BANDWIDTH_GB_S`, 30 GB/s when the probe is unavailable) are documented heuristics, not measured coefficients. GPU and GPU+CPU modes still use the GPU bandwidth lookup; offload blending is future work. The probe fails soft (returns no value), in which case scoring uses the default and provenance records `memory_default`.

## Additive machine-readable contract

`score_model()` returns the same numeric `Scores` fields plus `provenance`. Enriched model dictionaries include `score_provenance`. REST model lists, REST `/api/v1/scores/{model}`, and CLI `recommend --json` expose `score_provenance` beside the existing `scores` object. The recommendation output remains a JSON array; public numeric field names are unchanged.

Metadata schema version `1` includes:

- `kind: heuristic`, `measured: false`, and the supplied `size_gb`.
- Per-dimension `basis` and limitations; quality parameter/quantization inputs, fit memory totals and mode, and composite weight selection.
- Speed `bandwidth_source` (`gpu_lookup`, `backend_default`, `cuda_default` for GPU/GPU+CPU modes; `memory_probe`, `memory_default` for CPU mode), bandwidth, efficiency, default-mode flag, and `computed` flag. For MoE active-weight sizing, additive `moe_active_weighting: true`, `active_weight_size_gb`, and `moe_shared_weight_fraction` (absent for dense models).
- `size_source`: `supplied_size_gb`, `display_size_parse`, or `model_name_estimate` for the dedicated REST scoring endpoint. These identify the scoring input route, not an independently verified model artifact size. Re-enrichment preserves the route while that size is unchanged.

Legacy/cached model rows without provenance are serialized with `score_provenance: null`. No metadata is invented for those rows and no rescoring is forced merely to populate it. Fresh enrichment adds metadata. TUI comparison shows `Unknown` for a missing bandwidth basis.

## Visible explanations

CLI `scores MODEL` shows the heuristic notice, each dimension's limitations and the actual bandwidth source. Recommendation tables are labeled as heuristic estimates. TUI comparison shows a persistent explanation of parameter/quantization proxies, unmeasured throughput, total-memory fit and the context-size proxy, plus each model's bandwidth basis. Existing popularity/gem scores are separate and keep their existing labels.

This addresses the estimate-explanation portion of roadmap R2 proposed in PR #118, following the diagnostic command in PR #122. It does not validate the accuracy of legacy formulas or replace them with benchmark data. Future formula changes need separate acceptance criteria and validation.

## Verification

Regression tests reproduce missing provenance at the core, REST and CLI boundaries and missing explanations in a mounted Textual comparison screen. They pin known numeric outputs, lookup/default/no-fit behavior, missing legacy metadata, weight fallback and size-source preservation across repeated enrichment. Tests run without remote model requests or inference.

Recommendation JSON is emitted directly through Click so terminal wrapping cannot insert newlines inside metadata strings. A narrow-terminal regression reproduced that failure before the fix.
