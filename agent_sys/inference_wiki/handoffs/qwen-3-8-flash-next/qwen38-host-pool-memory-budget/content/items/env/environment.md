# Recorded environment

Evidence window (UTC): run starts from 2026-12-24 17:28 to 2026-12-25 03:09. Every run used GPU 3 of node-b.

## Platform

- Accelerator: AMD Instinct MI455X (CDNA 5, ROCm target gfx1250); GPU 3 of a four-GPU node (node-b) with MemTotal 1,051,866,584 kB (1003.14 GiB). Jobs of other users ran on the other GPUs.
- Image: `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220@sha256:1bb01d4c8e492104dd9ae0625de16c5fac5722861ebbe029c020da5fa09efaf1`; run metadata records torch 2.12.0+rocm10.1.0 and triton 3.9.0.
- Model: `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8` at revision bd6e49d9 (MXFP4 routed experts, FP8 attention, FP8 PLE embedding table offloaded to host memory), served from a local mirror of the same files (`$MODEL_DIR`).
- Shape: one aggregated SGLang TP1 instance (`--tp-size 1 --dp-size 1 --ep-size 1`).

## Per-GPU host-memory budget

- (floor(MemTotal_kB / 1024) - 16,384) // GPUs per node = (floor(1,051,866,584 / 1024) - 16,384) // 4 = 252,707 MiB = 264.98 GB.
- The budget covers everything the server process tree holds in host memory: the HiCache pools, the host-resident PLE embedding table, the tokenizer and detokenizer workers and the runtime.
- No run set a cgroup `memory.max`. The check is the peak of the summed RSS of the server process tree, sampled every 5 s ([sampler excerpt](../artifacts/008-server-tree-sampler.txt)).

## Engine

- Team fork `xiaobochen-amd/sglang`, branch `mi455_qwen38` at fd490bb5 (fork PRs #79 and #80 merged).
- aiter: a plain checkout of `xiaobochen-amd/aiter` branch `mi455_qwen38` at 7c7a32bb (fork PRs #23-#28 merged) placed first on the server's `PYTHONPATH` (`<local knob>=$AITER_SRC`).
- Arms marked "+ scheduler options" add the shortest-prefill-first ranking options (a)+(b), published later as fork PR #83 and enabled there with `SGLANG_OPT_SPF_RANK_REUSE=1`; these runs used the pre-PR tree with the same switch under a local name.

## Serving settings

- All runs: `--page-size 64 --kv-cache-dtype fp8_e4m3 --speculative-draft-kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.88 --chunked-prefill-size 16384 --max-running-requests 192 --cuda-graph-max-bs-decode 192 --max-mamba-cache-size 480 --mamba-max-states-per-path 2 --tokenizer-worker-num 6 --ple-offload-embedding --enable-hierarchical-cache --hicache-io-backend kernel --hicache-mem-layout page_first --hicache-write-policy write_back --strip-thinking-cache --hybrid-cache-checkpoints-level 3 --schedule-policy shortest-prefill-first --prefill-decode-interval 10 --prefill-decode-interval-min-bs 44 --scheduler-recv-interval 1 --qsa-indexer-dtype fp8_e4m3`; MTP NEXTN 3 steps, top-k 1, 4 draft tokens; host-only Mamba checkpoints (`SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1`, `SGLANG_OPT_MAMBA_SLOT_STATE_TRANSFER_KERNEL=1`, `SGLANG_OPT_MAMBA_HOST_LRU_REFRESH=1`) and `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512`.
- Varied per run: `--hicache-size` 450, 170 or 140 (decimal GB per rank) and the host Mamba share carved out of it, `SGLANG_HICACHE_MAMBA_SIZE_GB` 110, 150, 42, 34 or 70; client concurrency 192-384. The host KV part (total minus the Mamba share) also holds the QSA indexer share. Within each matched split move the server command is byte-identical and only the `SGLANG_HICACHE_MAMBA_SIZE_GB` line of the environment differs.
- The client declared `KV_OFFLOADING=dram` with `KV_OFFLOAD_DRAM_SIZE` equal to `--hicache-size` (recorded `kv_offload_dram_gb` 450, 170 or 140).

## Workload and protocol

- Trace `semianalysisai/cc-traces-weka-062126-256k@8fecd2fc`; InferenceX 125c038b with agentx-harness 1.0.14.
- InferenceX AgentX FAST: 1,200 s scored window, one warmup request per lane, a fresh server per run, simulated acceptance length 2.32 for timing. FAST results are not comparable with official 3,600 s results.
- No real-acceptance gate ran at HiCache 170 GB, at 140 GB (Mamba share 34 or 70 GB) or with a 150 GB Mamba share. Of the runs published here, only the 450 / 110 runs with the scheduler options have a real-acceptance gate on their exact tree and server command (without the simulated-acceptance variables): InferenceX lm-eval GSM8K chat 5-shot 0.9788 strict and flexible and a multi-needle test 50/50, at client concurrency 192.

Exact historical site, allocation and credentials omitted. Source evidence and pinned settings identify the examined environment.
