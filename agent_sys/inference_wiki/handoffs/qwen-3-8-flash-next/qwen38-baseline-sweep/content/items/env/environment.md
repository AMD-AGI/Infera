# Recorded environment

Evidence window in UTC: 2026-12-21. Scored windows: c192 / admission 128, 13:52:45-14:13:25 (GPU 3); c128 / admission 128, 13:57:24-14:17:54 (GPU 2); c192 / admission 160, 15:36:48-15:57:28 (GPU 3); c192 / admission 128 replicate, 16:09:07-16:29:47 (GPU 0).

- Model: `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8` at revision `bd6e49d9` (MXFP4 experts, FP8 attention and projections, FP8 PLE table).
- Shape: one aggregated SGLang TP1 instance per AMD Instinct MI455X GPU (CDNA 5, ROCm target gfx1250); TP 1, DP 1, EP 1; every point a fresh server on one GPU; no fabric.
- Node: node-a, a four-GPU host shared with other users' jobs on the other GPUs. Up to two of these points ran at a time; the c128 and c192 windows overlapped by about 16 min.
- Image: `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220@sha256:1bb01d4c8e492104dd9ae0625de16c5fac5722861ebbe029c020da5fa09efaf1` (amd-aiter 0.1.31.dev467+ge279372e3, flydsl 0.5.5, torch 2.12.0+rocm10.1.0, triton 3.9.0+gitb7ddcf86, Python 3.12.3).
- SGLang: branch `mi455_qwen38` of the public fork `xiaobochen-amd/sglang` at `5dbbffb024` (fork PR #61), `python/` mounted over the image's SGLang, no local patch; aiter from the image (`e279372e3`).
- Trace: `semianalysisai/cc-traces-weka-062126-256k@8fecd2fc56694469f758f0afbbb6335ad3043740`.
- Harness: InferenceX `125c038b` (`inferencex-e2e`), agentx-harness 1.0.14, with `pyarrow==26.0.1` pinned in the client environment.
- Protocol: InferenceX AgentX FAST (`AIPERF_EXPERIMENTAL_FAST=1`: a 1,200 s window with one warmup per lane). Steady readouts use minutes 6-19 of the scored window, from the server's per-second metrics and its log lines.
- Acceptance: simulated MTP acceptance 2.32 (`SGLANG_SIMULATE_ACC_LEN=2.32`, `SGLANG_SIMULATE_ACC_METHOD=match-expected`, `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`) with NEXTN 3 steps, top-k 1, 4 draft tokens and linear ReplaySSM. No real-acceptance gate covers this stack.
- Config hc: quark quantization, aiter attention backend, page size 64, FP8 KV and FP8 draft KV, BF16 Mamba SSM state, PLE offload with an FP8 PLE table, `--mem-fraction-static 0.88`, `--chunked-prefill-size 16384`, `--max-running-requests 128 --cuda-graph-max-bs-decode 128`, `--max-mamba-cache-size 960`, Mamba radix strategy `extra_buffer_lazy`, HiCache 298 GB (kernel IO, `page_first`, `write_back`), `--strip-thinking-cache`, `--mamba-max-states-per-path 2`, `--scheduler-recv-interval 10`, 6 tokenizer workers and the default first-come-first-served schedule policy. The admission-160 point sets `--max-running-requests 160 --cuda-graph-max-bs-decode 160` and is otherwise identical; the replicate differs only in the port. The full command is in `items/artifacts/007-config-hc-server-command.txt`.
- Common server environment: `SGLANG_ENABLE_SPEC_V2=1`, `SGLANG_USE_AITER=1`, `SGLANG_USE_AITER_UNIFIED_ATTN=1`, `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1`, `SGLANG_AITER_K3_OPT=1`, `AITER_GDR_FLYDSL=1`, `ROCM_QUICK_REDUCE_QUANTIZATION=NONE`, `SGLANG_TIMEOUT_KEEP_ALIVE=1800`. The admission-160 point and the replicate also set `HSA_DISABLE_COREDUMP_ON_EXCEPTION=1`, which acts only on a GPU exception; neither run faulted.

Exact historical site, allocation and credentials omitted. Source evidence and pinned settings identify the examined environment.
