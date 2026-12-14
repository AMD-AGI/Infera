# Environment (placeholder form)

## Hardware
- One `<node>` with 8 x AMD MI355X (gfx950); the server runs TP4/EP4 on GPUs 0-3 (`HIP_VISIBLE_DEVICES=0,1,2,3`);
  the diagnostic run used GPUs 4-7. Colocated engine (prefill and decode on the same ranks), no RDMA, no second node.
- Crashes were observed on one node (4/6 TP4 runs); a run on another node without the env passed (1/1). Driver /
  firmware snapshots were not captured.

## Software
- `${IMAGE}` = `lmsysorg/sglang-rocm:muse-spark-open-mi355-1106@sha256:d231181df079a5b271a0459d024492c84a36caf8cb26ee019abad29e17eea4d2`
  (the 1020 Muse image plus 14 overlay layers). ROCm / ROCr version inside the image: not recorded.
- ROCr sources read: master-branch copies of `runtime/hsa-runtime/core/runtime/amd_aql_queue.cpp` and
  `core/util/flag.h` (may differ from the image's ROCr).
- Server env common to all runs: `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`,
  `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1`, `SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_UNIFIED_ATTN=1`,
  `MUSE_MOE_BACKEND=flydsl`, simulated DFlash acceptance (`SGLANG_SIMULATE_ACC_LEN=4.05`,
  `SGLANG_SIMULATE_ACC_METHOD=match-expected`, `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`).
- Lever under test: `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` (treatment) vs unset (control).
- Host-side VRAM sampler: `vram_sampler.py` (sysfs `mem_info_vram_used` / `mem_info_vram_total` per card, 1 s;
  sha256 `17ffbc444b57282a92a9cd8a88d47285d4d0e98f5bf7b53eea2742fd83512e3c`).

## Model
- `${MODEL_DIR}` = Muse Spark Open 816B-A42B, Quark MXFP4 (HF revision `c7bc74fd64371315a091bc15f9723882eead0dc1`);
  `${DRAFT_DIR}` = DFlash draft (revision `46c90f412549c472941a68382d91a99e5e6372a0`); FP8 E4M3 KV; hybrid SWA attention.

## Serving recipe (InferenceX PR #4881 TP4 recipe)
- `--tensor-parallel-size 4 --expert-parallel-size 4 --page-size 128 --enable-hierarchical-cache --hicache-size 310
  --swa-full-tokens-ratio 0.2 --schedule-policy shortest-prefill-first --max-running-requests 80
  --cuda-graph-max-bs-decode 80 --chunked-prefill-size 16384 --max-prefill-tokens 16384 --prefill-decode-interval 24
  --stream-interval 20 --mem-fraction-static 0.86`, DFlash 8 draft tokens, attention backend aiter.

## Benchmark
- InferenceX AgentX closed-loop replay, concurrency 40, official mode: 3600 s scoring window, 10 warmups per lane.
- Metric: per-GPU total tok/s with 4 GPUs counted. Healthy window at C40 without FOOWW: ~4,550 profiled requests,
  ~3,620 qps samples; fewer qps samples means the server died during the window.
