# Environment (placeholder form) — best stack llr37

## Hardware
- 2 nodes, each with 8 x AMD Instinct MI355X (gfx950, 288 GB HBM per GPU). The stack used GPUs 4-7 on each node:
  a "4+4" deployment. The score denominator is 8 GPUs.
- `<prefill-node>`: one prefill instance, PP4 x TP1 (one GPU per pipeline stage), EP1.
- `<decode-node>`: one decode instance, TP4 / DP4 attention-DP, EP1, DCP1.
- KV transfer: Mooncake RDMA cross-node `<prefill-node> -> <decode-node>`.
  - All 8 RDMA NICs (ionic) registered on each node, GID index 1, dma-buf on.
  - Host libionic is mounted into the containers to match the host NIC ABI.
- Host DRAM: the prefill pins 250 GB of HiCache per PP rank (about 1 TB in total). The AgentX JSON records 2751 GB of
  allocated CPU DRAM.

## Software
- `${IMAGE}`: an SGLang v0.5.22-based ROCm image + local patches, the same on both legs.
  - Reported SGLang version `0.5.22.dev20261018+g8dee3f6bdb`; base `sglang-rocm v0.5.22-rocm720-mi35x-20261018`
    (ROCm 7.2) with its aiter build.
  - Built from Infera source commit `fdbafb60` (its `deploy/docker/Dockerfile.sglang`).
  - Mooncake transfer engine source `faae8dd4` plus two RDMA diffs, both inherited from the teammate's kit:
    destination-local rail selection, and a configurable RC ACK timeout (`MC_IB_TIMEOUT`).
  - Baked image patches include:
    - DSA indexer padded rows (sglang #33059 family);
    - DSA DP sync (sglang #33973 / #46830);
    - DSA page-table rows;
    - the prefill non-final-chunk wait event (producer side; consumer fix sglang #41395);
    - a staged HiCache write_back fix for ROCm;
    - MLA absorb bmm default config (sglang issue #46829);
    - KV metrics send non-blocking (sglang #46820).
- Mounted at launch (not in the image):
  - prefill: a patched `deepseek_v2.py` that reads `config.hidden_size` on middle PP stages;
  - decode: the KF kernel overlay (`PYTHONPATH`, import hook);
  - decode: two aiter BF16 tuned GEMM csvs in `aiter/configs/model_configs/`, which aiter merges at start. One has
    75 rows (DPA / K3 decode shapes); the other has 49 rows (shapes that only appear with the FP8 draft).
- Router: the Infera Rust router (kv-aware), plus etcd `v3.5.14` for discovery.
- Model: GLM-5.2-MXFP4 (`${MODEL_DIR}`). MoE + DSA sparse attention + MLA, with a NextN MTP draft layer.
  KV cache fp8_e4m3; triton DSA prefill and decode backends.
- Launcher: the teammate's 4+4 kit (`${KIT_DIR}`: `engine/up.sh`, `engine/worker.sh`, `engine/agentx/agentx.sh`) with
  local hooks:
  - `PREFILL_EXTRA_ARGS` / `DECODE_EXTRA_ARGS`: last-wins extra flags;
  - `PREFILL_ENV_EXTRA` / `DECODE_ENV_EXTRA`: per-role env;
  - `DECODE_MOUNT_EXTRA`: decode mounts;
  - `DECODE_CUSTOM_AR=1`: drops `--disable-custom-all-reduce` on the decode.
- Run outputs go to node-local disk (`${WORK}`); compact results are copied afterwards.

## Workload and measurement
- InferenceX `918524ff` AgentX replay of the `cc-traces-weka-062126` trace (agentic coding, long multi-turn contexts).
  ISL mean about 120 k tokens, p90 up to about 316 k.
- C104, 3600 s scored window, 10 warm-up requests per lane, one run per point (A1).
- Score = total tok/s per GPU over all 8 GPUs, as reported in the JSON. It counts replayed input tokens, including
  cache hits.
- Decode uses simulated acceptance `SGLANG_SIMULATE_ACC_LEN=2.99` (K3), with `match-expected` and
  `real-draft-token`. Scores are timing-only; there is no correctness claim.
- Stage counters come from the engine logs: decode per-rank running, token usage, prealloc / transfer queues and step
  ms; prefill PP0 batches/s, new / cached tok/s and queue. A bottleneck script summarizes them per run (`bneck`).
