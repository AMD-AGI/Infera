# Environment — KF campaign for the GLM-5.2 MXFP4 MoE

Placeholders: `${IMAGE_KF}` (campaign image), `${IMAGE}` (serving image), `${MODEL_DIR}`, `${KF_WORK}` (shared
workspace holding tasks/ and campaigns/), `${NODE_LOCAL}` (node-local writable dir), `<kf-node>` (and
`<kf-node-1>` / `<kf-node-2>` in the roofline report: KF campaign nodes), `<node-A>`, `<node-B>` (e2e nodes, same map
as every KF handoff: see handoff kf-overlay-integration).

## Campaign (2026-10-20 .. 10-23)

| item | value |
|---|---|
| GPU | AMD Instinct MI355X (gfx950), 256 CUs (8 XCDs x 32), 256 MB MALL, HBM3E ~8 TB/s spec; one GPU per campaign (`HIP_VISIBLE_DEVICES=<i>`) |
| nodes | 8-GPU MI355X nodes lent from a machine pool; preempted after 30 min .. ~3 h; campaign resumed on other nodes from shared storage |
| image | `${IMAGE_KF}`: upstream SGLang v0.5.21 ROCm 7.2 MI35x image; sglang 11bfd868, aiter e7d2453 (descendants of the measured profiling commits, checked with `git merge-base --is-ancestor`); torch 2.9.1+rocm7.2; triton 3.7.0 |
| production files (md5 prefixes) | `quark_w4a4_mxfp4_moe.py` dc08c0e3, `moe_runner/aiter.py` f8a239d0, `kernels/ops/moe/moe_sorting_small.py` dc8a07d7, `aiter/fused_moe.py` b948cc86 |
| KernelForge | commit f107746, `pip install` into the image venv (35-line pip-freeze diff logged); bootstrap ~10 s |
| agent model | `claude-opus-5` (KF default) until 2026-10-21 05:29Z; `claude-opus-5-5` afterwards (`--model`, allowed on `--resume`; verified in the KF log and the gateway response `model` field) |
| KF env | `GPU_TARGET=gfx950` (KF default gfx942), clean `CLAUDE_CONFIG_DIR`, gateway variables read at run time from the user's settings (nothing secret on disk), `KA_EVENTS_STDOUT=1`, `SGLANG_JIT_CACHE_DIR=${NODE_LOCAL}/sgl-jit` |
| driver env | `SGLANG_USE_AITER=1`, `AITER_USE_FLYDSL_MOE_SORTING=1`, `AITER_CONFIG_FMOE=/tmp/aiter_configs/tuned_fmoe.csv` (image's pre-merged copy; 2870 rows, row-set identical to a fresh merge), `FLYDSL_RUNTIME_CACHE_DIR=${NODE_LOCAL}/flydsl-cache` |
| campaign config | campaign_id ed2b3055ef40443b81e64d144e1cf0fc, base commit a88280ad, fellow flydsl-fellow, snr_threshold 30.0, target functions `glm52_moe_mxfp4`, `prepare_weights`, driver sha256 204b5fb5..., bench_repeat 1, 3 measurements per candidate |
| budget | `--max-hours 6` per launch, `--deadline-unix` aligned with the node lend; iterations in this campaign 18 min (iter 2) to 5.2 h (iter 18); iter 14 = 4.5 h / 295 agent turns (events.jsonl) |

## Serving-image re-check and e2e (2026-10-23)

| item | value |
|---|---|
| nodes | two 8-GPU MI355X nodes (<node-A>, <node-B>); prefill GPU 0-3, decode GPU 4-7 on the same node (P4D4) |
| image | `${IMAGE}`: SGLang v0.5.22-based ROCm image + local patches; sglang overlay 93034eba91 (server 0.5.22.dev20261020) mounted on both legs; aiter 2bb549102 (amd-aiter 0.1.25.dev178); flydsl 0.3.4 (patch level 1); torch 2.9.1+rocm7.2.0; triton 3.7.0 |
| model | `${MODEL_DIR}` = GLM-5.2-MXFP4, read-only |
| decode config | pure DPA (TP4 / DP4 attention, EP1 MoE), EAGLE MTP, simulated acceptance 3.61 |
| KF overlay | `PYTHONPATH=<overlay>` + `INFERA_KERNEL_SPARSE=1 INFERA_KERNEL_INDEXER=1 INFERA_KERNEL_MOE=1` on the decode leg only; MoE candidate = campaign commit 9cd51e60 (iter 14), byte-identical copy |
| bench | AgentX (InferenceX 918524ff, aiperf), C56, 3600 s, crossed over the two nodes |
| kernel A/B | `kbench` in `${IMAGE}`, CUDA-graph replay, overlay `FORCE_ORIG` toggle in one process, task driver cases |

## Hardware facts used in the roofline

| quantity | value | source |
|---|---|---|
| FP4 MFMA peak | 10 PF (used by the report) | KF report [A] |
| HBM spec | 8 TB/s | program.md / report |
| measured stream ceiling, w13 pattern | 6.70-6.74 TB/s (non-temporal dwordx4, 4 rotating 1.29 GB sets) | KF iter 12 microbenchmark |
| measured stream ceiling, w2 pattern | 6.44-6.48 TB/s | same |
| rocprof-compute empirical HBM roof | 6.258 TB/s (not a ceiling for this pattern) | analysis bundle |
| one XCD alone | 1.21-1.22 TB/s | KF iter 12 |
| bf16 atomics (memory-side) | ~0.95 TB/s payload | KF iter 12 |
