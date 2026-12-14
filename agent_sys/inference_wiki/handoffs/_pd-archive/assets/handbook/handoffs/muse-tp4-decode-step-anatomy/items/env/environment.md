# Environment (placeholder form)

## Hardware
- Nodes of 8 x AMD Instinct MI355X (gfx950). Single-node, colocated serving: no PD split, no RDMA, no Mooncake.
- Serving: TP4/EP4 on GPUs 0-3 (`HIP_VISIBLE_DEVICES=0,1,2,3`). The TP4 container saw all render nodes, so ~2.6 GB of
  foreign VRAM appeared on GPUs 4-7 during micros (noted per run, 0 % use before each micro).
- Profiles: p1 on `<node-A>` (2026-11-11 06:40Z), p3 prefill-inclusive on `<node-B>` (2026-11-11 09:09Z), EP4-perm
  profile on `<node-C>` (2026-11-12 13:18Z). Single-GPU micros on a spare GPU of `<node-A>` / `<node-C>`; 4-GPU AR micros
  on GPUs 4-7 of `<node-D>` while a TP4 server started on GPUs 0-3; RS micro on GPUs 0-3 of `<node-C>`.
- Hardware / driver snapshots were not captured in the source pack.

## Software
- `${IMAGE}` = `lmsysorg/sglang-rocm:muse-spark-open-mi355-1106@sha256:d231181df079a5b271a0459d024492c84a36caf8cb26ee019abad29e17eea4d2`
  (= the 1020 image `lmsysorg/sglang-rocm@sha256:7343002d0dc2c1e525c0563f0c5c0377b471f966b3d604343b93a6366c2f7935`
  + 14 overlay layers: new sglang tree, FlyDSL / Gluon verify and extend kernels, compact A4 MoE, FP8 joint
  router/pooler, fused finalize + AR). aiter commit 4ad99832.
- Client: AgentX replay from the InferenceX harness (client image `python@sha256:e70237b264442328526ff29d6b3c43bd8abcf6cbab78a949322fb69b7d91d6b6`).
- Micros ran in their own containers on the same image (`--cpus=8 --memory=64g --shm-size=8g`, one GPU pinned by
  unique id; 4 GPUs for AR / RS). The aiter CK tuner build was OOM-killed at the 64 GB cap.

## Model
- Muse Spark 816B-A42B MXFP4 at `${MODEL_DIR}` (HF main `c7bc74fd64371315a091bc15f9723882eead0dc1`); DFlash draft at
  `${DRAFT_DIR}` (`46c90f412549c472941a68382d91a99e5e6372a0`); 484 GB node-local.
- 62 decoder layers, all sparse MoE: 256 experts top-8, expert hidden 4096 (gate/up 4096 x 8192, down 4096 x 4096);
  experts of layers 0 and 61 BF16 (quant exclude list), 60 layers MXFP4. Hidden 8192, 128 Q / 16 KV heads x 64
  (per TP4 rank 32 Q / 4 KV), O-gate. 16 full-attention (NoPE) + 46 SWA (window 2048) layers. Replicated pre/post
  expert projections (pooler [4096, 8192], unpooler [8192, 4096]) and FP32 router [256, 8192]. Weights 146.83 GB/rank,
  experts 115.6 GB of it.
- Speculative: DFlash, 8 draft tokens per request (verify rows = 8 x bs), simulated acceptance AL 4.05.

## Serving config (new base; template config `infx1106-tp4-nb-c40-v117a1`)
`--tensor-parallel-size 4 --expert-parallel-size 4 --page-size 128 --hicache-size 310 --swa-full-tokens-ratio 0.2
--schedule-policy shortest-prefill-first --max-running-requests 80 --cuda-graph-max-bs-decode 80
--chunked-prefill-size 16384 --max-prefill-tokens 16384 --prefill-decode-interval 24 --stream-interval 20
--mem-fraction-static 0.86`; env `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1`, `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0`,
`SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1`, `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`.
C40/C48/C56 runs (Table G) used the same config without FOOWW.

## Benchmark
AgentX closed-loop replay, official mode: 3600 s scored window, 10 warmups per lane; metric per-GPU total tok/s
(InferenceX `total_tput` / 4 GPUs). Diagnostic loads under a profile: 900 s screen, warmup 2 (not scores).

## Artefacts (not copied; `${MUSE_NFS}` = `${SHARED_ARCHIVE}/muse_agentx_opt_20261027` in the source campaign)
| artefact | location | sha256 (TP0 file) |
|---|---|---|
| profile p1, VERIFY/DRAFT bs 26 | `${MUSE_NFS}/profiles/infx1106-tp4-prof-f-v3006p1-traces/bounded-muse-20261111T064009Z-TP-{0..3}-EP-{0..3}.trace.json.gz` (~1 MB each) | `fde8b5dece48cc31abfc93c123704086bd591d6a981089bc0428cabe120ae547` |
| profile p3, prefill-inclusive | `${MUSE_NFS}/profiles/infx1106-tp4-prof-f-v3139p3-traces/` | `b9b4d615624dc8451be976ab61c91842f4e5d797876a5d471c01261647bf06da` |
| profile EP4 perm | `${MUSE_NFS}/profiles/infx1106-tp4-prof-ep4-v026p1-traces/` | `7443934228445a8a690a2bb774ebc02099e47f86d97fbeb0ee4da156eddb340b` |
| micros M3/M4/M2b/HBM | `${MUSE_NFS}/kf2/phase3/{m4,m3chk,m3,m2b,hbm}-20261111T04*` | |
| dense M5 | `${MUSE_NFS}/kf2/phase3/m5-20261111T065825Z` (local copy m5.jsonl) | `70edd71b4fb3b2dae9f48a0481b2b39a7eafd2ca2d5f8cf100a492578b383a16` |
| AR / fused finalize-AR micros | `${MUSE_NFS}/kf2/phase3/{ar1,far1}-20261112T05*` (local ar1.jsonl / far1.jsonl) | `aa72d9fca9e515eddfe21b0e0da6ae878a676e0eb75a8ae31320f29f15b1973b` / `0c74b7260925af8b206ecb9c0c1b6e5dfd4a18d1b0dbef6a18b4a60e34c6114c` |
| RS micro | `${MUSE_NFS}/kf2/phase3/rs1-20261112T135214Z` | |
| Step 0 / D1 / overlap runs | GEMM work dir `gemm/tasks/step0/runs/{s0a-split,s0b2-pmc,s0c3-flybench}`, `gemm/tasks/d1qkv/runs/{d1-p1,d1-p2,d1-diag,ov-1,ov-2}` | |
| server logs | `${MUSE_NFS}/iterations/<tag>/server.log` (3-20 MB) | |
The trace sha256 values are of the local copies, which the source analysis records as equal to the NFS TP0 files (p1).
