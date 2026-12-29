# Recorded environment

Evidence window (UTC): 2026-12-21 (stock host-only stall) to 2026-12-23 (later-stack gates).

## Platform

- Accelerator: AMD Instinct MI455X (CDNA 5, ROCm target gfx1250). Each run or gate used one GPU of a four-GPU node. Node aliases: node-a ran the stock-mode stall; node-b ran the readout runs, the standalone repro, the smoke, the lm-eval and prefix-reuse gates and the kernel-stack gate; node-c ran the later-stack gate. The GPU index is recorded in the excerpts.
- Image: `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220@sha256:1bb01d4c8e492104dd9ae0625de16c5fac5722861ebbe029c020da5fa09efaf1`; run metadata records torch 2.12.0+rocm10.1.0, amd-aiter 0.1.31.dev467+ge279372e3 and triton 3.9.0. The SGLang `python/` tree of each arm was mounted over the image's copy.
- Model: `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8` at revision bd6e49d9, served from a local mirror of the same files (`$MODEL_DIR`).
- Shape: SGLang, one aggregated TP1 instance per GPU (`--tp-size 1 --dp-size 1 --ep-size 1`).

## Trees (team fork `xiaobochen-amd/sglang`, branch `mi455_qwen38`)

- Reference: 5dbbffb024 plus the QSA continuation-cut page-alignment fix (merged later as fork PR #63), a log-only admission diagnostic and the hyper-connection (HC) mix row-threshold patch served at 256 rows (`<local-knob:hc-mix-prefill-row-threshold>=256`).
- Candidate: the reference tree plus the host-only checkpoint patch (6 files: parking with a producer fence, Mamba side-state transfer kernel on ROCm, explicit host Mamba share, host LRU refresh, statistics). The merged form is fork PR #74 (merge commit f667ddc66f, 2026-12-23), which renamed the local flags, made parking unconditional and skips the fence only when the write-after-read barrier is on.
- Later stacks used by two gates: fork head 318e07c8 with the HC threshold patch, the same host-only patch, three KernelForge decode-kernel ports (GDN, QSA, HC) and four kernel switches of that head; one of them also carries the FP8 QSA indexer patch (merged later as fork PR #75).
- Stock-mode stall: the page-alignment-fix tree with only the upstream flag `SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1`, device Mamba pool 576, HiCache 298, client concurrency 192.

## Workload and protocol

- Trace `semianalysisai/cc-traces-weka-062126-256k@8fecd2fc`; InferenceX 125c038b with agentx-harness 1.0.14.
- Readout runs: InferenceX AgentX FAST (1,200 s window, one warmup per lane), client concurrency 256, admission 192, MTP NEXTN 3 steps / top-k 1 / 4 draft tokens with simulated acceptance 2.32. FAST readouts are not comparable with official 3,600 s results.
- Correctness gates use real acceptance: InferenceX lm-eval GSM8K chat 5-shot (1,319 questions); a prefix-reuse GSM8K client (400 questions x 2 turns sharing a 25,082-token preamble, greedy, `max_tokens` 8192, concurrency 16); a multi-needle test (8 facts per prompt, 16k-200k tokens, 5 depths, 2 seeds).

## Server settings of the readout runs

- Common: page 64, `--kv-cache-dtype fp8_e4m3`, `--speculative-draft-kv-cache-dtype fp8_e4m3`, `--mem-fraction-static 0.88`, `--chunked-prefill-size 16384`, `--max-running-requests 192`, `--mamba-radix-cache-strategy extra_buffer_lazy`, `--enable-hierarchical-cache --hicache-size 450` with `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512`, `--hybrid-cache-checkpoints-level 3 --mamba-max-states-per-path 2`, `--schedule-policy shortest-prefill-first --prefill-decode-interval 6 --prefill-decode-interval-min-bs 44 --scheduler-recv-interval 1` ([candidate command](../artifacts/015-candidate-server-command.txt)).
- Reference: `--max-mamba-cache-size 960`; the archived reference command differs from the candidate command only in this value and the port.
- Candidate: `--max-mamba-cache-size 480`; environment `SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1`, `SGLANG_OPT_MAMBA_SLOT_STATE_TRANSFER_KERNEL=1`, `SGLANG_OPT_MAMBA_HOST_LRU_REFRESH=1`, `SGLANG_HICACHE_MAMBA_SIZE_GB=110`, `SGLANG_LOG_MAMBA_HOST_ONLY_STATS=1` and the pre-merge parking switch (`<local-knob:host-only-parking>=1`) ([knob line](../artifacts/004-readout-hostonly.txt)).

Exact historical site, allocation and credentials omitted. Source evidence and pinned settings identify the examined environment.
