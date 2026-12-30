# Recorded environment

Evidence window in UTC: 2026-12-23 to 2026-12-25. The c288 reproduction check and its gate ran on 2026-12-23. The c384 pair, the in-process A/B and the gate of the adopted code ran on 2026-12-24. The later superset gate ran on 2026-12-25.

- **Model:** `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8@bd6e49d9` (Quark MXFP4 MoE, FP8 attention and PLE). The server read a local mirror of the checkpoint (`$MODEL_DIR`).
- **Hardware:** one AMD Instinct MI455X GPU (CDNA 5, ROCm target gfx1250) per server. The c384 pair and both of its gates used GPU 3 of node-b; the in-process A/B used GPU 1 of node-b; the c288 reproduction check and its gate used GPU 1 of node-c. Both hosts were shared with other users.
- **Shape:** SGLang, one aggregated TP1 instance; prefill and decode share the GPU. NEXTN MTP with 3 steps and 4 draft tokens, linear ReplaySSM speculation, page size 64, FP8 KV cache.
- **Image:** `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220@sha256:1bb01d4c8e492104dd9ae0625de16c5fac5722861ebbe029c020da5fa09efaf1` (torch 2.12.0+rocm10.1.0, triton 3.9.0+gitb7ddcf86, aiter e279372e3). Each run mounted its own SGLang `python/` tree first on the path and loaded an aiter fork overlay ahead of the image's aiter.
- **Code of the arms** (SGLang fork `xiaobochen-amd/sglang` and aiter fork `xiaobochen-amd/aiter`, branch `mi455_qwen38` in both):
  - control s7mgx4b (r52, r55_final): SGLang fork commit 7a7f5ca1cd (#77 and #78 merged) plus 48 GEMM table rows in two CSV files and five campaign-private kernel switches (GDN chunk tables passed from the host, strided QSA decode scoring, a coalesced HC epilogue, a Forge QSA indexer scorer and a Forge HC EXTEND kernel); aiter overlay f0324c5c (through aiter #27).
  - candidate s8ng (r57, r58): SGLang fork commit 8f7332a62f (xiaobochen-amd/sglang#79, by the fork owner) plus the same two GEMM-row CSV files; aiter overlay 7c7a32bb (xiaobochen-amd/aiter#28, by the fork owner); no campaign-private switch. Their 27 a8w8 rows and the 6 bf16 rows whose keys #79 had not already taken were later added to the in-tree tables as xiaobochen-amd/sglang#80 (fork head fd490bb5).
  - reproduction check: s7k (r26n) = the content of fork commit 8fcc2229a5 (#76 plus #71 to #75) with gated ports of the GDN row commit and the QSA sparse decode; s7prq (r28n, r33n) = the same base with the exact PR heads of #77 and #78 and no gates; aiter overlay f0324c5c in all three runs.
- **Workload and client:** trace `semianalysisai/cc-traces-weka-062126-256k@8fecd2fc`; InferenceX 125c038b with agentx-harness 1.0.14. The candidate's client command is in `items/result/raw/server-1.txt`.
- **Protocol:** InferenceX AgentX FAST (`AIPERF_EXPERIMENTAL_FAST`): 1,200 s window, one warmup per lane. MTP acceptance simulated at the golden AL 2.32 (`SGLANG_SIMULATE_ACC_LEN=2.32`, method `match-expected`) for timing. Not comparable with official 3,600 s results.
- **Serving configuration (all runs):**
  - `--max-running-requests 192`, `--cuda-graph-max-bs-decode 192`, `--mem-fraction-static 0.88`, chunked prefill 16384;
  - `--max-mamba-cache-size 480` with host-only Mamba checkpoints (`SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1`) and a 110 GB host Mamba share;
  - HiCache 450 GB with `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512`;
  - `--hybrid-cache-checkpoints-level 3`, `--mamba-max-states-per-path 2`;
  - `--schedule-policy shortest-prefill-first`, `--prefill-decode-interval-min-bs 44`, `--scheduler-recv-interval 1`, `--qsa-indexer-dtype fp8_e4m3`.

  Per arm: `--prefill-decode-interval 10` and client concurrency 384 for the c384 pair (server command byte-identical in all four runs); `--prefill-decode-interval 8` and client concurrency 288 for the reproduction check (server command identical in all three runs).
- **In-process A/B:** fixed-batch decode scenarios at batch 136 and 160 (context 98k to 108k) whose batch is filled by 16k EXTEND chunks; arms A, B, A', B' on one card; HiCache reduced for the tool, simulated acceptance 2.32, profiler off.
- **Correctness gates:** InferenceX lm-eval GSM8K chat, 5-shot, 1,319 questions, client concurrency 192, plus multi-needle prompts (10 each at 16k, 48k, 96k and 160k tokens, and at 200k for the 50-prompt gates). Each gate used a scored configuration's server command and environment without the `SGLANG_SIMULATE_ACC_*` lines, that is with real MTP acceptance.

Exact historical site, allocation and credentials omitted. Source evidence and pinned settings identify the examined environment.
