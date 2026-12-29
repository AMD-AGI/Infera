# Recorded environment

Evidence window in UTC: 2026-12-22 to 2026-12-24. The operator-level campaign records are from 2026-12-22 and 2026-12-23. The four end-to-end runs and their real-acceptance gates ran on 2026-12-23. The fork state after xiaobochen-amd/sglang#79 is from 2026-12-24.

- **Model:** `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8@bd6e49d9` (Quark MXFP4 MoE, FP8 attention and PLE). The server read a local mirror of the checkpoint (`$MODEL_DIR`).
- **Hardware:** one AMD Instinct MI455X GPU (CDNA 5, ROCm target gfx1250) per server. All four runs used GPU 1 of node-c, a host shared with other users.
- **Shape:** SGLang, one aggregated TP1 instance; prefill and decode share the GPU. NEXTN MTP with 3 steps and 4 draft tokens, linear ReplaySSM speculation, page size 64, FP8 KV cache.
- **Image:** `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220@sha256:1bb01d4c8e492104dd9ae0625de16c5fac5722861ebbe029c020da5fa09efaf1` (torch 2.12.0+rocm10.1.0, triton 3.9.0+gitb7ddcf86, aiter e279372e3). Each run mounted its own SGLang `python/` tree first on the path and loaded an aiter overlay ahead of the image's aiter.
- **Code of the arms** (SGLang fork `xiaobochen-amd/sglang`, branch `mi455_qwen38`):
  - control s6 (r18): fork commit 0c57aa3e62 (#67, #69 and #70 merged) plus the host-only Mamba checkpoint and FP8 QSA indexer patches; aiter fork overlay 52d40d10 (`xiaobochen-amd/aiter` #23 to #26).
  - control s6pr (r21): 0c57aa3e62 plus fork PRs #71 to #75, the same two features in PR form with public switch names; same aiter overlay.
  - candidate s6k (r19, r22): s6 plus three gated Forge decode kernels: the GDN ReplaySSM row commit (reviewed form: xiaobochen-amd/sglang#78), the QSA sparse decode iteration 4 for token rows of 256 and more (reviewed form: xiaobochen-amd/sglang#77) and the HC decode mix for rows 640 to 768 (never proposed as a PR). The gates are local switches, written as `<local knob: ...>` in the run records.
- **Workload and client:** trace `semianalysisai/cc-traces-weka-062126-256k@8fecd2fc`; InferenceX 125c038b with agentx-harness 1.0.14.
- **Protocol:** InferenceX AgentX FAST (`AIPERF_EXPERIMENTAL_FAST`): 1,200 s window, one warmup per lane, client concurrency 288. MTP acceptance simulated at the golden AL 2.32 (`SGLANG_SIMULATE_ACC_LEN=2.32`, method `match-expected`) for timing. Not comparable with official 3,600 s results.
- **Serving configuration (all four runs):**
  - `--max-running-requests 192`, `--cuda-graph-max-bs-decode 192`, `--mem-fraction-static 0.88`, chunked prefill 16384;
  - `--max-mamba-cache-size 480` with host-only Mamba checkpoints and a 110 GB host Mamba share (`SGLANG_HICACHE_MAMBA_SIZE_GB=110`);
  - HiCache 450 GB with `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512`;
  - `--hybrid-cache-checkpoints-level 3`, `--mamba-max-states-per-path 2`;
  - `--schedule-policy shortest-prefill-first`, `--prefill-decode-interval 8`, `--prefill-decode-interval-min-bs 44`, `--scheduler-recv-interval 1`;
  - `--qsa-indexer-dtype fp8_e4m3`.

  The candidate's full server command and environment are in `items/result/raw/server-1.txt`.
- **Correctness gates:** InferenceX lm-eval GSM8K chat, 5-shot, 1,319 questions, client concurrency 192, plus 40 multi-needle prompts (10 each at 16k, 48k, 96k and 160k tokens). Each gate used the scored run's server command and environment without the `SGLANG_SIMULATE_ACC_*` lines, that is with real MTP acceptance.

Exact historical site, allocation and credentials omitted. Source evidence and pinned settings identify the examined environment.
