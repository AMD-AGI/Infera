# Recorded environment

Evidence window in UTC: 2026-12-21 (crash run 17:02-17:17, clean retry 17:20-17:52) and 2026-12-22 (superset correctness gate, about 08:21-08:29).

- Model: `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8@bd6e49d9`.
- Hardware and shape: one aggregated SGLang TP1 instance on one AMD Instinct MI455X (CDNA 5, ROCm target gfx1250, 432 GB HBM4) of a 4-GPU node (node-a). The crash run and the retry ran back to back on different GPUs of that node.
- Image: `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220@sha256:1bb01d4c8e492104dd9ae0625de16c5fac5722861ebbe029c020da5fa09efaf1` (torch 2.12.0+rocm10.1.0, triton 3.9.0, amd-aiter 0.1.31.dev467 from the image; no aiter overlay).
- Engine: SGLang fork branch `mi455_qwen38` at 5dbbffb024 plus a local continuation-cut alignment patch (the tested predecessor of the merged fork rule; see the Handoff `pdx-qwen38-qsa-cut-alignment-fix`), python tree mounted over the image's copy.
- Server flags, identical in the crash run and the retry: `--page-size 64 --kv-cache-dtype fp8_e4m3`, NEXTN MTP with 3 steps, `--mem-fraction-static 0.88 --chunked-prefill-size 16384 --max-running-requests 192 --cuda-graph-max-bs-decode 192 --max-mamba-cache-size 960 --mamba-radix-cache-strategy extra_buffer_lazy --strip-thinking-cache --mamba-max-states-per-path 2` and the HiCache flags `--enable-hierarchical-cache --hicache-size 450 --hicache-io-backend kernel --hicache-mem-layout page_first --hicache-write-policy write_back`. The full sanitized command is `items/artifacts/004-retry-server-command.txt`.
- Server environment: identical except `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB`, unset in the crash run (default 256 GiB) and 512 in the retry; the retry's environment is `items/artifacts/005-retry-server-environment.txt`.
- Host pools at `--hicache-size 450`: KV 333.42 GB (25,046,336 tokens; 310.5 GiB), QSA indexer 20.84 GB, hierarchical Mamba 94.02 GB (1,593 slots). At `--hicache-size 298` the KV host pool is 220.8 GB. The device KV pool holds about 19.1M tokens.
- Trace: `semianalysisai/cc-traces-weka-062126-256k@8fecd2fc`.
- Harness: InferenceX 125c038b `inferencex-e2e` with the pyarrow 26.0.1 pin and agentx-harness 1.0.14. Validity requires a request error rate of at most 10 % and AIPerf coverage of at least 95 %.
- Protocol: InferenceX AgentX FAST (1,200 s window, one warmup per lane), a fresh server per point, client concurrency 192, simulated MTP acceptance 2.32 (`SGLANG_SIMULATE_ACC_LEN=2.32`).
- Correctness gate: InferenceX lm-eval GSM8K 5-shot chat at c192 under real acceptance, on node-c, on a later superset stack: the same flags with HiCache 450 and this setting, plus a log-only admission diagnostic, `--hybrid-cache-checkpoints-level 3` and a hyper-connection mix row threshold set through a <local knob>.

Exact historical site, allocation and credentials omitted. Source evidence and pinned settings identify the examined environment.
