# Environment (placeholder form)

## Hardware
- One node with 8x AMD MI355X (`<node>`); colocated serving, no prefill/decode split, no RDMA, no Mooncake.
- Phase 3: one server on GPUs 0-3 (`HIP_VISIBLE_DEVICES=0,1,2,3`), TP4 / EP4. Phase 2: TP8 / EP8 on all 8 GPUs.
- Phase-3 pairs ran on three different nodes of one cluster (nodes A, B, C); two more FOOWW runs on nodes D, E.
  Driver / firmware snapshots were not captured.

## Software
- `${IMAGE}` (phase 3): `lmsysorg/sglang-rocm:muse-spark-open-mi355-1106@sha256:d231181df079a5b271a0459d024492c84a36caf8cb26ee019abad29e17eea4d2`
  (= the 1020 image + 14 overlay layers; same image as InferenceX #4881).
- Phase 2 image: `lmsysorg/sglang-rocm@sha256:7343002d0dc2c1e525c0563f0c5c0377b471f966b3d604343b93a6366c2f7935` (1020).
- Client: `python@sha256:e70237b264442328526ff29d6b3c43bd8abcf6cbab78a949322fb69b7d91d6b6` running agentx-harness 1.0.12
  (InferenceX AgentX replay, aiperf `profile`), dataset `semianalysis_cc_traces_weka_062126`.
- Base env always set by the harness: `SGLANG_USE_AITER=1 SGLANG_USE_AITER_UNIFIED_ATTN=1 MUSE_MOE_BACKEND=flydsl
  HF_HUB_OFFLINE=1`, simulated acceptance `SGLANG_SIMULATE_ACC_LEN=4.05 SGLANG_SIMULATE_ACC_METHOD=match-expected
  SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`.
- Phase-3 config env: `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1 SGLANG_WARMUP_TIMEOUT=1800 HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0`
  (+ `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1` in arm B). `HSA_ENABLE_SDMA` unset (default on).

## Serving flags (phase 3, both arms)
`--tensor-parallel-size 4 --expert-parallel-size 4 --attention-backend aiter --page-size 128 --kv-cache-dtype fp8_e4m3
--mem-fraction-static 0.86 --max-running-requests 80 --cuda-graph-max-bs-decode 80 --chunked-prefill-size 16384
--max-prefill-tokens 16384 --prefill-decode-interval 24 --stream-interval 20 --scheduler-recv-interval 20
--schedule-policy shortest-prefill-first --swa-full-tokens-ratio 0.2 --enable-hierarchical-cache --hicache-size 310
--hicache-write-policy write_through --hicache-io-backend kernel --hicache-mem-layout page_first
--speculative-algorithm DFLASH --speculative-draft-model-path ${DRAFT_DIR} --speculative-draft-attention-backend triton
--speculative-num-draft-tokens 8 --speculative-draft-window-size 2048 --tokenizer-worker-num 4 --reasoning-parser muse
--tool-call-parser muse --watchdog-timeout 1800 --enable-metrics --random-seed 42`

## Phase-2 flags (differences)
TP8/EP8, page 16, mem 0.85, HiCache 205 GB, pdi 0, `--max-total-tokens 16000000`, `HSA_ENABLE_SDMA=0`, several kernel
overlays (v2wl, pvtopk, a4g, extend-h2d, radix-offset, swa-verify, shard-verify, hicoal D2H coalescing), stats overlays
kf2-swahost-r0 / kf2-swamid-r0 (`SGLANG_YIHOU_KF2_SWA_MID=count`, `MATCH_STATS=50`) in both arms; client C96, 2 warmups/lane.

## Model
- `${MODEL_DIR}`: Muse Spark Open 816B-A42B, Quark MXFP4 (HF revision `c7bc74fd64371315a091bc15f9723882eead0dc1`), ~484 GB
  together with the draft. 62 layers, 46 sliding-window (window 2048) + 16 full (NoPE); MoE.
- `${DRAFT_DIR}`: DFlash draft (revision `46c90f412549c472941a68382d91a99e5e6372a0`).

## Benchmark
Official mode: `--benchmark-duration 3600 --warmup-requests-per-lane 10 --random-seed 42`, concurrency 40 (phase 3) /
96 (phase 2, warmup 2), score = `total_tput` per GPU from `inferencex_result.json`; healthy run = ~4,700 profiled
requests and ~3,620 qps samples (full window).

## Upstream references
- sgl-project/sglang PR #27402 (feature), PR #44666 (Muse hook default False), issue #36131 (decode cost report);
  upstream Muse Spark Open AgentX recipes set the env to "1" (per teammate-agent code read, not re-checked here).
