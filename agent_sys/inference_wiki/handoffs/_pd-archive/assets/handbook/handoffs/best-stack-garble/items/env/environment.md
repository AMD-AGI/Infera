# Environment (placeholder form)

## Hardware
- 2 nodes, each with 8 x AMD Instinct MI355X (288 GB HBM per GPU). The stack used 4 GPUs per node (GPU4-7):
  a "4+4" deployment.
- `<prefill-node>`: PP4 x TP1 prefill (one GPU per pipeline stage).
- `<decode-node>`: TP4 / DP4 DP-attention decode.
- KV transfer: Mooncake RDMA, cross-node `<prefill-node> -> <decode-node>`, 8 RDMA NICs registered on each node, GID
  index 1.
- The teammate's correctness bisect and v3 runs used the same kit and image on another node pair
  (`<node-C> -> <node-D>`).
- The fused-flag observation came from a single TP4/DP4 server on a separate `<tuning-node>`.

## Software
- `${IMAGE}`: an SGLang v0.5.22-based ROCm image + local patches, with the Mooncake transfer engine and aiter kernels.
  The same image ran on both legs.
- Model: GLM-5.2 MXFP4 (`${MODEL_DIR}`), KV cache fp8_e4m3, DSA attention (sparse top-k past 2048 tokens).
- Launcher: a teammate's 4+4 kit (`${KIT_DIR}`) plus local hooks:
  - `PREFILL_ENV_EXTRA`: prefill-only env; carries `SGLANG_PP_COMM_OVERLAP=1`.
  - `DECODE_CUSTOM_AR`: `1` removes `--disable-custom-all-reduce` on the decode.
  - `DECODE_ENV_EXTRA` and `DECODE_MOUNT_EXTRA`: the kernel overlay and the aiter GEMM csvs.
  - `PREFILL_MOUNT_EXTRA`: added by the teammate to mount patch v3 over `disaggregation/prefill.py`.
- The kit always passes `--enable-fused-qk-norm-rope --enable-aiter-allreduce-fusion` to both legs.
- Upstream reference: sglang PR #15545 ("incorrect output in pp mode when pp_async_batch_depth > 1", closed unmerged).
  It motivated the rejected v1/v2 patches. Per the teammate, it is not fixed in upstream main or in this image.

## The stack in question (llr35 / llr37 = llr35 at C104)
- Prefill:
  - PP4 x TP1, chunk 8192 (`PP4_CHUNK=8192`), `--pp-async-batch-depth 1`, env `SGLANG_PP_COMM_OVERLAP=1`;
  - HiCache on (write_back);
  - EAGLE 3/1/4 flags;
  - `{"index_share_for_mtp_iteration":true}`.
- Decode:
  - TP4/DP4 DPA, custom all-reduce on;
  - kernel overlay (sparse MLA / indexer / MoE), `SGLANG_OPT_USE_TOPK_V2=false`;
  - draft MoE FP8 (`SGLANG_GLM_NEXTN_MOE_PTPC=1`);
  - 2 aiter BF16 tuned GEMM csvs;
  - `--mem-fraction-static 0.95`, `--stream-interval 30`, `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8`;
  - EAGLE 3/1/4.
- Garble-free settings (llr44-llr48): the same stack with `PREFILL_ENV_EXTRA=""` (overlap off). From llr45 on, also
  `DECODE_CUSTOM_AR=0`. Async depth 1 is still on.

## Workload and measurement
- Throughput:
  - AgentX closed-loop agentic mix, 3600 s scored window, warm-up 10 per lane;
  - score = total tok/s per GPU over all 8 GPUs;
  - simulated acceptance `SGLANG_SIMULATE_ACC_LEN=2.99` (K3). These numbers are timing-only.
- Correctness (teammate, real acceptance, fresh deployment per variant):
  - smoke (6 checks incl. cold / repeated long prefix);
  - GSM8K garble probe, 200 or 1319 prompts at concurrency 64;
  - long-context needle + long-prefix GSM8K: 16k x 32 / x 128 and 100k x 32 at concurrency 32, ~26k x 8, and 16k x 8
    at concurrency 1;
  - a "bad start" detector;
  - lm-eval GSM8K (did not detect the fault).
