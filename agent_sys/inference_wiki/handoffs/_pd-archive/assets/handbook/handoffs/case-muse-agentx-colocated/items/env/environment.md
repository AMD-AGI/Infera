# Environment (placeholder form) for the Muse Spark AgentX phase 3 (2026-11-10 .. 2026-11-12, UTC)

| item | value |
|---|---|
| deployment | one colocated SGLang instance per run (no PD split, no router, no Mooncake / RDMA); TP4/EP4 on GPUs 0-3 (`HIP_VISIBLE_DEVICES=0,1,2,3`) of one node; GPUs 4-7 idle or used by unrelated micros |
| nodes | `<node>` = one MI355X x8 node per run; six nodes used over the phase (A..F in the README; F on a second cluster); node-to-node spread of the new base 0.7 % |
| GPU | AMD MI355X (gfx950, 288 GiB HBM); score denominator = 4 GPUs (TP4) or 8 (TP8 comparison runs) |
| image | `${IMAGE}` = `lmsysorg/sglang-rocm:muse-spark-open-mi355-1106@sha256:d231181df079a5b271a0459d024492c84a36caf8cb26ee019abad29e17eea4d2` (InferenceX PR #4881 image; = the 1020 image + 14 overlay layers). Comparison image 1020: `lmsysorg/sglang-rocm@sha256:7343002d0dc2c1e525c0563f0c5c0377b471f966b3d604343b93a6366c2f7935` |
| model | `${MODEL_DIR}` = `amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4` (HF main `c7bc74fd64371315a091bc15f9723882eead0dc1`); `${DRAFT_DIR}` = DFlash draft (`46c90f412549c472941a68382d91a99e5e6372a0`); 484 GB, node-local copy |
| speculative decoding | DFLASH, 8 draft tokens, draft attention backend triton, draft window 2048; **simulated acceptance** `SGLANG_SIMULATE_ACC_LEN=4.05`, `SGLANG_SIMULATE_ACC_METHOD=match-expected`, `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token` on every run |
| KV / cache | FP8 E4M3 KV, page 128, `swa-full-tokens-ratio 0.2`; HiCache 310 GB/rank (write_through, kernel io, page_first); ~7.10 M device KV tokens per TP4 instance (R1 log) |
| engine env | `SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_UNIFIED_ATTN=1`, `MUSE_MOE_BACKEND=flydsl`, `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1`, `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`; new base adds `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` and `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1`; `HSA_ENABLE_SDMA` unset (default on) |
| overlays | best config only: `kf2-epperm-ep4-r1` `model.py` (sha256 23761765...) mounted over `sglang/srt/rocm_muse_spark/model.py`, `perm_ep4.json` (0b024c86...) via `SGLANG_YIHOU_KF2_EP_PERM`; engagement line `[kf2-ep-perm] loaded ...: 60 permuted layers` on 4 ranks. Mechanism runs: `kf2-swamid-r0` (match stats, behaviour-neutral), `kf2-a4hist-1106` (expert-hit histograms) |
| benchmark | InferenceX AgentX replay through AIPerf 1.0.12 (`aiperf profile`, dataset `semianalysis_cc_traces_weka_062126`, random seed 42, server metrics scraped); official mode = 3600 s + 10 warm-up requests per lane; client image `python@sha256:e70237b264442328526ff29d6b3c43bd8abcf6cbab78a949322fb69b7d91d6b6`; score = `request_metrics.throughput.per_gpu.total_tput_tps` |
| health checks per run | `request_metrics.qps.samples` ~3,620 for a full window; `request_accounting.records_profiled` ~4,700 healthy at C40 |
| containers | server and client in Docker with `--ulimit core=0` (added after a root disk filled with core files on one node); one fresh server per run; `${WORK}` holds configs, overlays and results |
| run cost | bring-up 5-30 min (weights 484 GB download on a fresh node), then ~2.4 h per official run including startup, warm-up and drain |
