# Environment (placeholder form) — KF campaign for the DCP4 split indexer, 2026-10-23 .. 10-25

## Hardware
- AMD Instinct MI355X (gfx950), 256 CUs, 256 MB MALL, HBM ~8 TB/s, 8 GPUs per node.
- KF campaign: one GPU of a lent `<tuning-node>` (three campaigns ran in parallel on GPUs 0-2 of that node; this one
  shared the node with the DCP sparse campaign).
- Kernel-level checks and e2e: `<node-A>` .. `<node-D>`, one 8-GPU node per round, prefill on GPUs 0-3, decode on
  GPUs 4-7 (same-node PD, KV transfer over HIP IPC). `<node-B>` ran kda1 / kdc1 / kde1 and the serving-image driver
  run; `<node-A>` kdb1; `<node-C>` kdg1; `<node-D>` kdf1 (capture) and the real-input replay (one node map for all
  KF handoffs, see handoff kf-overlay-integration).

## Software
| component | campaign (KF) | serving / e2e |
|---|---|---|
| image | `${KF_IMAGE}` = public SGLang v0.5.21 ROCm 7.2 MI35x image (torch 2.9.1+rocm7.2, triton 3.7.0) + KernelForge pip-installed into its venv | `${IMAGE}` = SGLang v0.5.22-based ROCm image + local patches, with the SGLang tree replaced by overlay commit 93034eba91 (DCP support) |
| KernelForge | f107746, `kernel-agents forge-loop`, triton-fellow, `--gpu-target gfx950 --gpu-type mi355x` | n/a |
| kernel under test | pristine = production pipeline of 93034eba91 (aiter gluon paged-MQA logits + sgl-kernel `fast_topk_v2` + triton pack/merge from `dsa_dcp_split_indexer_triton.py`) | KF iter 4 09f754e5 via overlay (`INFERA_KERNEL_DCP_INDEXER=1`) |
| model | GLM-5.2-MXFP4 (`${MODEL_DIR}`) | same |

Campaign identity (from `campaign_config.json`): campaign 6da76f62..., base commit c0b12509 (pristine), driver sha256
d6580f46..., program.md sha256 f939b2a1..., snr_threshold 60.0, branch `forge-optimize`, bench_repeat 1.

## e2e stack (ppdc1 = PP4 prefill + DCP4 decode, same node)
- Prefill: 4 GPUs, `--pp-size 4 --tp-size 1`, chunked prefill 8192, HiCache (write_back, 260 GB), shortest-prefill-first,
  mem 0.88, no OffloaderV2.
- Decode: `--tp-size 4 --ep-size 4 --dcp-size 4` (DP1, no DP attention), `--dsa-decode-backend triton`,
  `--kv-cache-dtype fp8_e4m3`, `--mem-fraction-static 0.88`, `--max-running-requests 96`,
  `--cuda-graph-max-bs-decode 96 --cuda-graph-bs-decode 1 2 4 8 12 16 24 32 40 48 64 80 96`,
  EAGLE 5 / 1 / 6, `index_share_for_mtp_iteration=true`, tokenizer / detokenizer workers 4 / 4.
  Env: `SGLANG_DSA_DCP_KEEP_KV_B_BF16=1 SGLANG_DSA_DCP_SPLIT_DECODE_INDEXER=1 SGLANG_DSA_DCP_SPLIT_INDEXER_TRITON=1
  SGLANG_OPT_USE_TOPK_V2=false SGLANG_USE_AITER=1`, `SGLANG_SIMULATE_ACC_LEN=3.61` (simulated acceptance).
- KV transfer: Mooncake (same-node HIP IPC rail).
- Benchmark: AgentX closed loop, concurrency 56, 3600 s, two benches per round (A1, A2).
- Overlay hook-in (decode leg only): mount the overlay dir, `PYTHONPATH=<overlay dir>`, `INFERA_KERNEL_DCP_INDEXER=1`
  (+ `INFERA_KERNEL_DCP_SPARSE=1` for kdc1); the dryrun token diff vs the reference round is exactly these tokens.

## Reproducibility gaps (as recorded by the kernel catalog import)
Full package inventory at benchmark time, host driver / OS / Python capture, timestamp time zone, and a content digest
plus durable location for the real-input capture (~1.6 GB) were not recorded. The KF score is the minimum over three
repeated measurements of the mean case ratio; aggregate case times do not reproduce it exactly.
