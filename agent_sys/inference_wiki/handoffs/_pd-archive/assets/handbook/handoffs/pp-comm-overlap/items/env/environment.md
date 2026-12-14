# Environment (placeholder form)

## Hardware
- 2 nodes, each 8 x AMD Instinct MI355X (288 GB HBM per GPU); this lever used 4 GPUs per node (GPU4-7).
- `<prefill-node>`: PP4 x TP1 prefill (one GPU per pipeline stage).
- `<decode-node>`: TP4 / DP4 DP-attention decode.
- KV transfer: Mooncake RDMA, cross-node `<prefill-node> -> <decode-node>`, 8 RDMA NICs registered on each node
  (`--disaggregation-ib-device` = all eight), GID index 1.

## Software
- `${IMAGE}`: SGLang v0.5.22-based ROCm image + local patches (the same image for both legs), Mooncake transfer
  engine, aiter kernels. Line numbers quoted in the README refer to this image's SGLang tree.
- Model: GLM-5.2 MXFP4 (`${MODEL_DIR}`), KV cache fp8_e4m3, DSA prefill/decode backend triton.
- Launcher: a teammate's 4+4 kit (`${KIT_DIR}`) plus local hooks: `PREFILL_ENV_EXTRA` (prefill-only env, added for
  this lever), `DECODE_ENV_EXTRA`, `DECODE_MOUNT_EXTRA`, `DECODE_CUSTOM_AR`; the teammate later added
  `PREFILL_MOUNT_EXTRA` to mount the v3 patch.

## Prefill (as in the adoption runs, C80)
- `--tp-size 1 --pp-size 4 --disable-overlap-schedule` (overlap schedule is forced off for pp > 1 anyway),
  `SGLANG_PP_LAYER_PARTITION=20,20,20,18`.
- `--chunked-prefill-size 8192 --max-prefill-tokens 8192 --schedule-policy shortest-prefill-first`,
  `--mem-fraction-static 0.88`, `--pp-async-batch-depth 1`, eager prefill (no CUDA graph).
- HiCache: `--enable-hierarchical-cache --hicache-size 250 --hicache-ratio 1.5 --hicache-write-policy write_back
  --hicache-io-backend kernel --hicache-mem-layout page_first`.
- EAGLE flags on the prefill too (needed so the transfer carries draft KV): K5 = 5/1/6 at C80, K3 = 3/1/4 at C104.
- `--json-model-override-args {"index_share_for_mtp_iteration":true}`.
- The lever: env `SGLANG_PP_COMM_OVERLAP=1`.

## Decode
- `--tp-size 4 --dp-size 4 --enable-dp-attention`, decode custom all-reduce on, a kernel overlay (sparse MLA /
  indexer / MoE), `SGLANG_OPT_USE_TOPK_V2=false`, `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8`, `--stream-interval 30`,
  `--mem-fraction-static` 0.93 (C80 series) / 0.95 (C104 series).

## Workload and measurement
- AgentX closed-loop agentic mix, 3600 s scored window, warm-up 10 per lane; score = total tok/s per GPU over 8 GPUs.
- Perf runs used simulated acceptance (`SGLANG_SIMULATE_ACC_LEN` 3.61 at K5, 2.99 at K3): no correctness claim.
- Correctness runs (teammate) used real acceptance: smoke, GSM8K probe (200 / 1319 prompts at concurrency 64),
  long-context needle + long-prefix GSM8K at 16k x 32/128, ~26k x 8, 100k x 32.
- Upstream reference cited in the teammate notes: sglang PR #15545 (PP output with pp_async_batch_depth > 1; closed
  unmerged) motivated the disproved v1/v2 proxy-lifetime patches.
