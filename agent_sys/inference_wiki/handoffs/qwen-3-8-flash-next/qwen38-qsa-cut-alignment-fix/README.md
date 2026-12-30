# Qwen3.8-Flash-Next SGLang admission-192 GPU fault and the QSA continuation-cut alignment fix on MI455X

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `evidence:historical` `scope:aggregated` `layout:aggregated` `goal:max-tput` `workload:agentic` `engine:sglang` `model:qwen-3-8-flash-next` `hardware:mi455x` `moe:routed` `attention:gated-deltanet` `attention:qsa` `parallel:tp1` `deployment:single-node` `stage:p` `bottleneck:stability` `bottleneck:scheduling` `method:diagnosis` `method:scheduler` `method:littles-law` `main-kernel:indexer`

**Primary evidence** [Native evidence record](content/README.md)

**Producing task** [AgentX experiment review](../../../tasks/agentx_experiment_review/README.md).

## Purpose

Raising the SGLang admission cap from 128 to 192 at client concurrency 192 crashed the GPU at the KV-full edge for Qwen3.8-Flash-Next on one MI455X. This record keeps the assert-site probe that localized the failing device assert in the Qwen Sparse Attention (QSA) extend path, the chunked-prefill cut rule that fixed it (merged fork PR `xiaobochen-amd/sglang#63`), its stability evidence, a matched same-GPU throughput check of the merged rule and the real-acceptance gates.

## Run and environment

One aggregated SGLang TP1 instance on one MI455X (ROCm target gfx1250), SGLang fork branch `mi455_qwen38` at 5dbbffb024, model `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8`, image `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220`, NEXTN MTP with 3 steps, page 64, HiCache 298 GB, `--max-running-requests 192` at client concurrency 192 (128 in the admission-128 controls). InferenceX AgentX FAST (1,200 s window, one warmup per lane, fresh server per point) with simulated MTP acceptance 2.32 for timing; correctness from separate real-acceptance GSM8K gates. Runs on 2026-12-21 and 2026-12-22 on two nodes (node-a, node-c); details in the [recorded environment](content/items/env/environment.md).

## Results

- Diagnosis: on the unpatched tree, admission 192 faulted in 3 of 3 FAST windows at locked device KV usage 0.96-0.99. An assert-site probe named one failing site, `qwen_sparse_attn_backend.py:805` (`prefix_lens % 4 == 0` in the QSA extend write plan). With the assert skipped, the same batch faulted in `qsa_index_k_compress_kernel` with `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`.
- Cause (code read; the fix's log confirmed the budget class and the cut path, not a faulting cut): a memory-limited chunked-prefill continuation cut was not aligned, so the next extend prefix could fall off the 4-token QSA compress grid.
- Stability: 0 of 6 FAST windows faulted on the fixed trees. The four windows with the first local page-grid patch each reached device KV usage 1.00; the two windows with fork PR #63 heads logged 284 and 305 scheduler lines at KV usage >= 0.99.
- Matched same-GPU check of the merged rule (`pr63-head-vs-page-grid-same-gpu`): PR #63 head 2d26c7e962 354,837.40 vs the local page-grid patch 350,052.55 AgentX total tok/s/GPU (+1.37 %, single runs on node-c/gpu3, 57 minutes apart), inside the KV-edge spread: no measured throughput loss.
- Directional context (`adm128-to-adm192-fix1`): admission 192 with the page-grid patch 377,328.37 (n=3) vs admission 128 on the base tree 354,378.36 (n=2) tok/s/GPU on node-a (+6.48 %; admission and fix change together, different GPUs). The steady queue fell from about 68 to 3-6 requests and TTFT p50 from about 15 s to 0.9-1.7 s.
- Protocol boundary: InferenceX AgentX FAST (1,200 s, one warmup per lane), simulated MTP acceptance 2.32 for timing; not comparable with 3,600 s results.
- Correctness: real-acceptance InferenceX lm-eval GSM8K 5-shot chat at c192 / admission 192: 0.9788 ± 0.0040 on the page-grid patch stack (real accept length 2.83), 0.978 ± 0.004 on PR head acf2c71cf4 and 0.9795 ± 0.0039 on PR head 2d26c7e962 (floor 0.90).

## Reproduction

Validate the recorded evidence on CPU with `sh content/items/command` (needs `jsonschema`); it recomputes both comparisons from `content/items/result/summary.json`. For a GPU reproduction, apply `xiaobochen-amd/sglang#63` to the fork branch at 5dbbffb024 (or use a fork revision that contains it), disable GPU core dumps, launch the sanitized command in `content/items/result/raw/server-1.txt` on one MI455X, run InferenceX AgentX FAST at client concurrency 192 with simulated acceptance 2.32, and gate correctness separately under real acceptance. The assert-site probe procedure for localizing a device assert is described in the primary evidence.

## Limitations

- The fixed runs never captured a cut that would have faulted: both realigned cuts (7,992 and 92 tokens) were already multiples of 4. Stability rests on construction and on 3 of 3 faulting windows against 0 of 6.
- The GSM8K gates leave the device KV pool almost empty (peak usage 0.02 on the page-grid stack; not archived for the PR-head gates), so the realigned-cut path was not exercised under real acceptance (inferred for the PR-head gates).
- The admission-192 gain is directional: admission and the fix change together, n=2 vs n=3 on different GPUs, and admission-192 replicates spread 5.5 %. Absolute scores depend on the node (the same tree scored 350,053 on node-c and 369,296-390,904 on node-a).
- The first local page-grid patch is not the recommendation because its rule fails two existing CPU tests; the merged rule also covers shared Mamba checkpoints. QSA with `--disable-radix-cache` plus `--enable-mixed-chunk` remains uncovered.
- Withheld as results: a single run at an intermediate admission cap of 160 (below the KV edge, superseded by the fix), a cross-GPU check of the first PR head (different GPUs; the same-GPU check of the merged head replaces it) and a single same-GPU admission pair (one run per arm with two settings changed).

## Evidence

- [Native evidence record](content/README.md)
- [Structured result](content/items/result/summary.json)
- [Recorded environment](content/items/env/environment.md)
- [Candidate server command](content/items/result/raw/server-1.txt)
- [Assert-site probe and fault lines](content/items/artifacts/001-assert-probe-site.txt)
- [Realignment log lines](content/items/artifacts/002-fix-realignment-lines.txt)
- [Original source and publication inventory](SOURCE.json)
