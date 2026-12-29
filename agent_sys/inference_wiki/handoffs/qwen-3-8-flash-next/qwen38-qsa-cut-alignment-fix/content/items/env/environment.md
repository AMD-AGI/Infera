# Recorded environment

Evidence window in UTC: 2026-12-21 (first control run 13:41) through 2026-12-22 (last PR-tree run ended 10:50; fork PR #63 merged 11:09).

- Model: `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8@bd6e49d9`.
- Hardware and shape: one aggregated SGLang TP1 instance on one AMD Instinct MI455X (CDNA 5, ROCm target gfx1250, 432 GB HBM4); every run used one GPU of a 4-GPU node.
- Image: `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220@sha256:1bb01d4c8e492104dd9ae0625de16c5fac5722861ebbe029c020da5fa09efaf1` (torch 2.12.0+rocm10.1.0, triton 3.9.0, amd-aiter 0.1.31.dev467 from the image; no aiter overlay in these runs).
- Engine arms on the SGLang fork branch `mi455_qwen38` of `xiaobochen-amd/sglang`. The python tree was mounted over the image's copy and selected per run:
  - base: commit 5dbbffb024 (fork PR #61);
  - fix1: base plus the first local page-grid patch (not published; the merged PR rule replaces it);
  - PR #63 heads: acf2c71cf4 (backport of upstream `sgl-project/sglang#60307` plus a regression test) and 2d26c7e962 (review follow-up), each applied as the PR's python diff on base.
- Server flags common to every arm: `--tp-size 1 --quantization quark --attention-backend aiter --page-size 64 --kv-cache-dtype fp8_e4m3 --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 --enable-linear-replayssm-spec --mem-fraction-static 0.88 --chunked-prefill-size 16384 --max-mamba-cache-size 960 --mamba-radix-cache-strategy extra_buffer_lazy --enable-hierarchical-cache --hicache-size 298 --hicache-io-backend kernel --hicache-mem-layout page_first --hicache-write-policy write_back --strip-thinking-cache --mamba-max-states-per-path 2`. The admission cap is `--max-running-requests N --cuda-graph-max-bs-decode N` with N = 128 or 192 per run. The sanitized full command of the candidate arm is `items/result/raw/server-1.txt`.
- Device memory at admission 192 (startup log of the unpatched tree):
  - weights: 67.8 GB target + 4.0 GB MTP;
  - Mamba cache: 960 slots, 53.5 GB;
  - ReplaySSM rings: 193 slots, about 3.4 GB;
  - target KV: 19,080,768 tokens in fp8, 218.4 GB;
  - draft KV: 18.2 GB;
  - free after graph capture: 33.1 GB.
- Trace: `semianalysisai/cc-traces-weka-062126-256k@8fecd2fc`.
- Harness: InferenceX 125c038b `inferencex-e2e` with the pyarrow 26.0.1 pin and agentx-harness 1.0.14. The score is `request_metrics.throughput.per_gpu.total_tput_tps`. Validity requires a request error rate of at most 10 % and AIPerf TTFT/ITL coverage of at least 95 %.
- Protocol: InferenceX AgentX FAST (`AIPERF_EXPERIMENTAL_FAST=1`: 1,200 s window, one warmup per lane), a fresh server per point, client concurrency 192. Throughput runs used simulated MTP acceptance 2.32 (`SGLANG_SIMULATE_ACC_LEN=2.32`).
- Gates: real MTP acceptance (no simulated-acceptance variables), InferenceX lm-eval `local-chat-completions` GSM8K 5-shot at temperature 0 and concurrency 192, run from an evaluation environment separate from the server's.
- Nodes (aliases):
  - node-a: 4 x MI455X. It ran the admission-128 controls, the faulting runs, the probe run and the three fix1 replicates.
  - node-c: an MI455X node. It ran the fix1 control arm of the same-GPU PR check and the PR trees; the server read the model from a local mirror with symlinked weights, so the model bytes were unchanged.
  - GPU indices per run are recorded in the structured result (`items/result/summary.json`).

Exact historical site, allocation and credentials omitted. Source evidence and pinned settings identify the examined environment.
