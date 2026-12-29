# Recorded environment

Evidence window (UTC): 2026-12-21 (fix1 points) to 2026-12-24 (s7mgx4b points).

## Platform

- Accelerator: AMD Instinct MI455X (CDNA 5, ROCm target gfx1250). Each point used one GPU of a shared four-GPU node; jobs of other users could run on the other GPUs. Node aliases: node-a ran the fix1 points; node-c ran one S2 c256 point and the S3 points; node-b ran one S2 c256 point, the S2 c288 point and the s7mgx4b points. GPU indices are recorded in [observations.json](../result/observations.json).
- Image: `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220@sha256:1bb01d4c8e492104dd9ae0625de16c5fac5722861ebbe029c020da5fa09efaf1`; run metadata records torch 2.12.0+rocm10.1.0, amd-aiter 0.1.31.dev467+ge279372e3 and triton 3.9.0. The SGLang `python/` tree of each stack was mounted over the image's copy.
- Model: `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8` at revision bd6e49d9 (MXFP4 routed experts, FP8 attention, FP8 PLE embedding table offloaded to host memory), served from the shared model directory for the fix1 points and from a local mirror of the same files for the S2, S3 and s7mgx4b points (`$MODEL_DIR`).
- Shape: one aggregated SGLang TP1 instance per GPU (`--tp-size 1 --dp-size 1 --ep-size 1`); prefill and decode share the GPU.

## Workload and protocol

- Trace `semianalysisai/cc-traces-weka-062126-256k@8fecd2fc`; InferenceX 125c038b with agentx-harness 1.0.14. Client concurrency is the number of closed-loop lanes.
- InferenceX AgentX FAST: 1,200 s scored window, one warmup request per lane, a fresh server per point. MTP NEXTN 3 steps, top-k 1, 4 draft tokens, with simulated acceptance length 2.32 for timing. FAST results are not comparable with official 3,600 s results.
- Correctness gates use real acceptance: InferenceX lm-eval GSM8K chat 5-shot (1,319 questions) at client concurrency 192, plus a multi-needle test where listed.

## Common server settings

`--page-size 64 --kv-cache-dtype fp8_e4m3 --speculative-draft-kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.88 --chunked-prefill-size 16384 --mamba-max-states-per-path 2 --tokenizer-worker-num 6 --ple-offload-embedding --enable-hierarchical-cache --hicache-io-backend kernel --hicache-mem-layout page_first --hicache-write-policy write_back --strip-thinking-cache`.

## Stacks (team fork `xiaobochen-amd/sglang`, branch `mi455_qwen38`)

- fix1: 5dbbffb024 plus the QSA continuation-cut page-alignment fix (merged later as fork PR #63); default first-come-first-served scheduling and the default checkpoint level; `--max-mamba-cache-size 960`; `--hicache-size 298`; the image's aiter. `--max-running-requests` and `--cuda-graph-max-bs-decode` were set equal to the client concurrency (192 or 224); the c192 and c224 commands differ only in these two values and the port.
- S2: fix1 plus a log-only admission diagnostic and the hyper-connection (HC) mix row threshold at 256 rows (`<local knob>=256`); `--hybrid-cache-checkpoints-level 3 --schedule-policy shortest-prefill-first --prefill-decode-interval 6 --prefill-decode-interval-min-bs 44 --scheduler-recv-interval 1 --max-running-requests 192`; `--max-mamba-cache-size 960` (device KV 19,086,400 tokens on node-b, 19,080,384 on node-c); `--hicache-size 450` with `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512`; the image's aiter.
- S3: S2 with `--max-mamba-cache-size 768` (device KV 19,881,664 tokens).
- s7mgx4b: fork head 7a7f5ca1cd (fork PRs #71-#78 merged) plus 48 tuned aiter GEMM-row CSV entries and five local kernel switches (GDN chunk tables passed as host integers, strided QSA scoring, HC coalesced epilogue, a QSA indexer kernel and an HC EXTEND kernel); python tree manifest d76f5572; aiter overlay from `xiaobochen-amd/aiter` branch `mi455_qwen38` at f0324c5c. Server flags: `--schedule-policy shortest-prefill-first --prefill-decode-interval 10 --prefill-decode-interval-min-bs 44 --scheduler-recv-interval 1 --max-running-requests 192 --cuda-graph-max-bs-decode 192 --max-mamba-cache-size 480 --hybrid-cache-checkpoints-level 3 --qsa-indexer-dtype fp8_e4m3 --hicache-size 450`; host-only Mamba checkpoints with a 110 GB host Mamba share (`SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1`, `SGLANG_OPT_MAMBA_SLOT_STATE_TRANSFER_KERNEL=1`, `SGLANG_OPT_MAMBA_HOST_LRU_REFRESH=1`, `SGLANG_HICACHE_MAMBA_SIZE_GB=110`) and `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512`; a debug admission-stop log (`<local knob>=10`, 10 s windows) was on. The c352, c368 and c384 points used byte-identical server commands and environments.

Exact historical site, allocation and credentials omitted. Source evidence and pinned settings identify the examined environment.
