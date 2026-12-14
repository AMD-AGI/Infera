# Environment (placeholder form)

## Hardware
- One bare-metal node `<tuning-node>` with 8x AMD Instinct MI355X (gfx950); all 8 GPUs used (`HIP_VISIBLE_DEVICES=0..7`).
- No scheduler involvement in the run itself (local Docker daemon). Host idle and exclusive during profiling
  (contention changed profiler event counts in an early probe).

## Software
- `${IMAGE}`: ROCm 7.2 SGLang image (local, never pulled), SGLang `402df1e1e453e1e85ec0f5ac4052d36598cc691a`,
  AITER `2c71811b32c8ce2e1266aedaec199df7d90f597d`, torch `2.9.1+rocm7.2.0` (Kineto via roctracer),
  rocprofv3 1.1.0 present (no `--hip-graph-trace`).
- In-process decode bench (team repo, published as `sglang_decode_internal_bench_and_profiling`), profiling feature at
  commit `23f472d2`; drives `TpModelWorker` + `EAGLEWorkerV2` directly, synthetic prefix KV, simulated acceptance.
- Container: repo mounted rw, `${MODEL_DIR}` ro, `/dev/kfd` + `/dev/dri`; run as host uid/gid; host-owned copy of the
  AITER config dir bind-mounted; explicit `PATH`. `HF_HUB_OFFLINE=1`. No secrets used.
- Stock runtime settings: no `DEBUG_*` overrides (`DEBUG_HIP_FORCE_GRAPH_QUEUES` default 4,
  `DEBUG_CLR_GRAPH_PACKET_CAPTURE` default true/unset).

## Model and operating point
- GLM-5.2-MXFP4 at `${MODEL_DIR}` (~408 GB): 78 decoder layers, 1 NextN/MTP layer, MoE (MXFP4 experts), MLA + DSA sparse attention.
- TP8 / EP8 / DP-attention (dp 8, local batch 32), `moe_a2a_backend none`, C=256, ISL 70000, OSL 10000, accept length 3.61,
  EAGLE draft (5 steps), warmup 10, `--mem-fraction-static 0.85`, `--enable-aiter-allreduce-fusion`, `--enable-fused-qk-norm-rope`.
- Profile window: measured iterations 1384-1394 (context ~75,000), rank 0.

## Timing
- Warm run wall: 357 s graph ON, 487 s graph OFF, 470 s with_stack. A cold first run is far slower (AITER JIT compile,
  weights off network storage). Graph capture is silent; do not kill a silent run.
