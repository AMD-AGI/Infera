# Qwen3.8-Flash-Next HiCache 450 GB crash at a host-registration chunk boundary and the single-registration setting

Recorded historical evidence; no additional experiments were run during publication.

## Result

Crash. With `--hicache-size 450` the KV host pool was 333.42 GB (25,046,336 tokens; 310.5 GiB), next to a 20.84 GB QSA indexer pool and a 94.02 GB hierarchical Mamba pool. The KV pool is larger than `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB` (default 256 GiB), so the pinned tree registers it with two `hipHostRegister` calls. The staged write-back merges pages that are contiguous on the host into one batch copy and does not look at registration boundaries (code read). About 11 minutes after the server became ready, with device KV usage 0.27 and the host KV pool about 63 % used, a device-eviction write-back failed with `staged_write_back.cuh:181: hipMemcpyBatchAsync failed ... error=invalid argument`. Its cleanup then raised `a device-eviction walk ended with queued write-back victims not demoted`. The window failed InferenceX's error-rate check (75 of 747 requests, 10.04 % > 10 %) and is not scored.

Cause test. Three explanations were open: host memory exhaustion at 450 GB, a bookkeeping defect in eviction and demotion (the code path that raised the final assertion), or one batch copy whose host range spans two separately registered ranges. Against exhaustion: all three host pools had been allocated at startup, and the crash came with the host KV pool about 63 % used. Against a bookkeeping root cause: the assertion was raised while handling the failed copy. For the boundary: at `--hicache-size 298` the 220.8 GB KV pool is a single registration and never failed. The retry changed one variable, `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512`, so the whole KV pool became one registration with no internal boundary. Its stability falsifiers were recorded before it ran: a registration failure at startup or a recurrence of the batch-copy error.

Retry. The server became ready after 176 s, so registering the 333.42 GB KV pool in one call succeeded. The full InferenceX AgentX FAST window (1,200 s, one warmup per lane, simulated MTP acceptance 2.32 for timing) ran clean and valid: 5,763 successful of 6,140 requests (377 warmup, 3 error-dropped), no batch-copy error and no fault. The 450 GB host pool filled to 99.9 % and no write-back was dropped under host pressure, so the whole registered range was in use (inferred). The registration-boundary explanation held. The campaign's later reference stacks kept HiCache 450 with this setting, from 2026-12-22 through its final reproduction kit of 2026-12-24.

Correctness. No real-acceptance gate ran on the exact retry stack. The first gate whose stack carries HiCache 450 with this setting is an InferenceX lm-eval GSM8K 5-shot chat gate under real acceptance at c192: 0.9818 ± 0.0037 under strict and flexible extraction (floor 0.90). That stack adds a log-only admission diagnostic, hybrid checkpoint level 3 and a hyper-connection mix row threshold.

[Structured observations](items/result/observations.json)

## Environment

One aggregated SGLang TP1 instance on one MI455X, SGLang fork branch `mi455_qwen38` at 5dbbffb024 with a continuation-cut alignment patch, client concurrency 192 with admission 192, HiCache with the kernel IO backend, `page_first` layout and `write_back` policy. The crash run and the retry ran back to back on one node, on two of its GPUs, with identical flags; the only configuration difference is the registration-chunk variable. Details: [recorded environment](items/env/environment.md).

## Reproduce

Historical reproduction procedure (requires the model files, the fork tree and authorized MI455X hardware). Start a fresh server with the flags in `items/artifacts/004-retry-server-command.txt` and the environment in `items/artifacts/005-retry-server-environment.txt`; the setting must exceed the KV host pool size in GiB, which 512 does for the 310.5 GiB pool. Check free host RAM before starting a 450 GB server (about 152 GB more host RAM per server than `--hicache-size 298`), lock the GPU on a shared node, and run the whole FAST window: the crash came about 11 minutes after the server became ready, not at startup, so a short smoke test does not cover it (inferred). Gate correctness separately under real acceptance.

## Limitations

- One crash and one clean one-variable retry, plus later reference runs that carried the setting, support the cause. The code fix (split merged page runs at registration boundaries) was not written, and per the campaign notes the fallback copy path would meet the same boundary.
- The setting is a workaround: it must exceed the KV host pool size in GiB. With this model's pool split the default chunk is exceeded above a total `--hicache-size` of about 371 GB (derived; the campaign recorded more than about 370 GB). Re-check the chunked registration and the page-run merge on the engine version you deploy.
- No throughput claim. The score and prefix-retention comparisons between 298 GB and 450 GB pools rest on one candidate run inside the 5.5 % spread of admission-192 replicates, or are confounded across GPUs and server state, and are not published.
- The correctness gate ran on a superset stack, and a GSM8K gate leaves the KV pool almost empty (peak device KV usage 0.02 on the predecessor stack), so host write-back and load-back were not exercised under real acceptance (inferred). The setting changes how the pinned host range is registered, not which bytes are copied (inferred from the code path).
- A 450 GB pool needs more host memory than the per-GPU host-memory budget derived for another node of the campaign (see [per-GPU host-memory budget](../../pdx-qwen38-host-pool-split-dram-cap/README.md)); a host pool whose KV part stays below 256 GiB avoids this crash class without the setting.

## Evidence

- [001-host-pools-and-crash.txt](items/artifacts/001-host-pools-and-crash.txt)
- [002-crash-run-validity.txt](items/artifacts/002-crash-run-validity.txt)
- [003-retry-run-validity.txt](items/artifacts/003-retry-run-validity.txt)
- [004-retry-server-command.txt](items/artifacts/004-retry-server-command.txt)
- [005-retry-server-environment.txt](items/artifacts/005-retry-server-environment.txt)
- [006-superset-gate.txt](items/artifacts/006-superset-gate.txt)
- [007-later-stack-setting.txt](items/artifacts/007-later-stack-setting.txt)

[Source manifest](../SOURCE.json)
