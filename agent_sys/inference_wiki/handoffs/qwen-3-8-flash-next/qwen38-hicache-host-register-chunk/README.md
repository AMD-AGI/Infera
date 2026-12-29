# Qwen3.8-Flash-Next HiCache 450 GB crash at a host-registration chunk boundary and the single-registration setting

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `evidence:historical` `scope:aggregated` `layout:aggregated` `goal:max-tput` `workload:agentic` `engine:sglang` `model:qwen-3-8-flash-next` `hardware:mi455x` `moe:routed` `attention:gated-deltanet` `attention:qsa` `parallel:tp1` `deployment:single-node` `stage:kv` `bottleneck:stability` `method:hicache` `method:host-memory`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-experiment/README.md).

## Purpose

A 450 GB SGLang HiCache host pool crashed the server for Qwen3.8-Flash-Next on one MI455X. This record keeps the crash signature, its cause at the host-registration chunk boundary, the one-variable setting `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` that ran the full window clean, and the correctness and applicability limits of that workaround. It makes no throughput claim.

## Run and environment

One aggregated SGLang TP1 instance on one MI455X (ROCm target gfx1250), SGLang fork branch `mi455_qwen38` at 5dbbffb024 with a continuation-cut alignment patch, model `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8`, image `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220`, NEXTN MTP with 3 steps, client concurrency 192 with admission 192, and `--enable-hierarchical-cache --hicache-size 450 --hicache-io-backend kernel --hicache-mem-layout page_first --hicache-write-policy write_back`. InferenceX AgentX FAST (1,200 s window, one warmup per lane, fresh server per point) with simulated MTP acceptance 2.32 for timing. The crash run and the retry ran back to back on node-a on 2026-12-21; details in the [recorded environment](content/items/env/environment.md).

## Results

- Host pools at `--hicache-size 450`: KV 333.42 GB (25,046,336 tokens; 310.5 GiB), QSA indexer 20.84 GB, hierarchical Mamba 94.02 GB. The KV pool exceeds the default 256 GiB registration chunk, so it is registered in two ranges, and the staged write-back merges host-contiguous pages into one batch copy regardless of that boundary (code read).
- Crash (setting unset): about 11 minutes after ready, at device KV usage 0.27 with the host KV pool about 63 % used, a device-eviction write-back failed with `staged_write_back.cuh:181: hipMemcpyBatchAsync failed ... error=invalid argument`, followed by `a device-eviction walk ended with queued write-back victims not demoted`. The window failed InferenceX's error-rate check (75 of 747 requests, 10.04 %) and is not scored.
- One-variable retry with `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` (the KV pool in one registration): ready after 176 s, full FAST window clean and valid (5,763 successful of 6,140 requests, 377 warmup, 3 error-dropped), no batch-copy error and no fault; the 450 GB host pool filled to 99.9 % and no write-back was dropped. Later reference stacks of the campaign kept the setting with HiCache 450.
- Protocol boundary: InferenceX AgentX FAST (1,200 s, one warmup per lane), simulated MTP acceptance 2.32 for timing; stability only, no score is claimed.
- Correctness: no real-acceptance gate ran on the exact retry stack. The first gate whose stack carries HiCache 450 with this setting scored GSM8K 5-shot chat 0.9818 ± 0.0037 under real acceptance (floor 0.90), on a later superset stack that adds a log-only diagnostic, hybrid checkpoint level 3 and a hyper-connection mix row threshold.

## Reproduction

Use the flags and environment in `content/items/artifacts/004-retry-server-command.txt` and `content/items/artifacts/005-retry-server-environment.txt`, with the setting above the KV host pool size in GiB. Check free host RAM first (about 152 GB more per server than `--hicache-size 298`), lock the GPU on a shared node, and run the whole FAST window, because the crash came about 11 minutes after the server became ready rather than at startup. Gate correctness separately under real acceptance.

## Limitations

- The cause rests on one crash and one clean one-variable retry, plus later reference runs that carried the setting. The code fix (split merged page runs at registration boundaries) was not written.
- The setting is a workaround that must exceed the KV host pool size in GiB; with this model's pool split the default chunk is exceeded above a total `--hicache-size` of about 371 GB (derived).
- Withheld: the score and prefix-retention comparisons between 298 GB and 450 GB pools, because they rest on one candidate run inside the 5.5 % spread of admission-192 replicates or are confounded across GPUs and server state.
- Correctness comes from a superset stack, and a GSM8K gate leaves the KV pool almost empty, so host write-back and load-back were not exercised under real acceptance (inferred).
- A 450 GB pool needs more host memory than the per-GPU host-memory budget derived for another node of the campaign (see [per-GPU host-memory budget](../qwen38-host-pool-memory-budget/README.md)); a host pool whose KV part stays below 256 GiB avoids this crash class without the setting.

## Evidence

- [Historical evidence projection](content/README.md)
- [Structured observations](content/items/result/observations.json)
- [Recorded environment](content/items/env/environment.md)
- [Host pools and crash excerpt](content/items/artifacts/001-host-pools-and-crash.txt)
- [Crash-run validity](content/items/artifacts/002-crash-run-validity.txt)
- [Retry-run validity](content/items/artifacts/003-retry-run-validity.txt)
- [Retry server command](content/items/artifacts/004-retry-server-command.txt)
- [Retry server environment](content/items/artifacts/005-retry-server-environment.txt)
- [Superset correctness gate](content/items/artifacts/006-superset-gate.txt)
- [Later stack setting](content/items/artifacts/007-later-stack-setting.txt)
- [Source provenance and digests](SOURCE.json)
