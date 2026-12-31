# DeepSeek-V4.1 vLLM decode GEMM2 and FP8 combine overlap

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `model:deepseek-v4-1-flash` `attention:csa2` `attention:swa` `moe:routed` `engine:vllm` `hardware:mi355x` `scope:di` `layout:pd-disaggregated` `goal:max-tput` `stage:d` `bottleneck:communication` `method:overlap` `main-kernel:moe`

**Primary evidence** [Selected source projection](content/README.md)

**Producing task** [Related Wiki Task](../../../tasks/serving-experiment/README.md)

## Purpose

Apply the validated #74895 column-combine overlap on the high-occupancy D critical path.

## Run and environment

Source 2026-12-13/17, vLLM 899943466 on MI355X 1P1D DP2 P/DP2 D, two GPUs per leg, 1152 concurrent AgentX sessions, 105-minute source benchmark. u15/u16 share fixed image and #72385 FP8 combine correction; u16 adds first overlap commit bb36068041, ported equivalent a7fbaaad98 (shipped as [u16-overlay-vllm-decode-moe-combine-overlap.diff](../dsv41-vllm-u16-recipe/content/items/code/u16-overlay-vllm-decode-moe-combine-overlap.diff)). Image tag recorded in source, no registry digest. Source scored AgentX used synthetic golden acceptance; accuracy gates use actual text.

[Recorded environment](content/items/env/environment.md).

## Results

The recorded original #74895 first-commit decode-only switch measured 828,498→854,302 tok/s/GPU (+3.1%) at C1152, and fitted D pure-decode step at 360 requests 68.8→66.9 ms. Both runs were non-first rounds on one allocation, about nine hours apart, one arm each. Other same-node controls 830,891 and 825,034; source repeat variation 0.2–0.7%. Both quality gates passed (candidate GSM8K 0.970 and needle 16k/64k/128k). The later native aggregate branch test also passed 50 unit tests and large-batch A/B/A +2.3% with −0.2% drift; low-occupancy/mixed work regressed.

[Selected measured data](content/items/result/summary.json).

## Reproduction

Use the source [vLLM #74895](https://github.com/vllm-project/vllm/pull/74895) first-commit implementation on the compatible #72385 FP8 combine and #72389 target-only speculative guard. Keep both arms identical except D `VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS=2`. Verify active overlap, run native needle/GSM8K, and compare repeated non-first DI runs and matched pure-decode bins. The retained PR source also documents aggregate A/B/A and unit-tests.

## Limitations

The source DI pair is one arm each, not interleaved; the scored acceptance was synthetic and the independent quality evidence is the documented gate. Later review guard changes are not the exact DI-tested code. Do not generalize high-occupancy gains to small or mixed decode steps.

## Evidence

- [Source manifest and artifact hashes](SOURCE.json)
- [Retained source artifact: source-pr74895.md](content/items/result/source-pr74895.md)
