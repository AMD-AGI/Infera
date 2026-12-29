# Qwen3.8-Flash-Next SGLang HiCache sizing on MI455X: per-GPU host-memory budget and the host pool that binds

Recorded historical evidence; no additional experiments were run during publication.

## Result

A HiCache sizing procedure for one aggregated SGLang TP1 server with host-only Mamba checkpoints on a host-memory-limited node. It has three parts: derive a per-GPU host-memory budget, check a pool setting against the peak memory of the whole server process tree, and find which host pool (Mamba states or KV) limits host prefix hits with a matched move of the split, read through the end-of-run pool gauges. Every value is transcribed from the archived originals in [observations.json](items/result/observations.json); derived values are marked there.

### Per-GPU host-memory budget

(floor(MemTotal_kB / 1024) - 16,384) // GPUs per node = (floor(1,051,866,584 / 1024) - 16,384) // 4 = 252,707 MiB (264.98 GB) per GPU of node-b. The budget has to hold the whole server process tree: the HiCache pools (`--hicache-size`, decimal GB per rank, with the Mamba share carved out of it), the host-resident PLE embedding table, the tokenizer and detokenizer workers and the runtime.

### Whole-tree peak memory

Peak of the summed RSS (VmRSS, RssAnon, RssFile and RssShmem from `/proc/<pid>/status` over the server's process group, every 5 s) against the budget, all on node-b/gpu3:

| HiCache / Mamba share (GB) | Client concurrency | Runs | Peak RSS sum (MiB) | Share of the budget | Peak above the declared pools (GiB, derived) |
|---|---|---:|---:|---:|---:|
| 170 / 42 | 384 | 1 | 271,102 | 107.3 % (18,395 MiB over) | 106.4 |
| 140 / 34 | 384 | 1 | 242,581 | 96.0 % | 106.5 |
| 140 / 34 | 192-320 | 7 | 238,390-241,535 | 94.3-95.6 % | 102.4-105.5 |
| 140 / 70 | 256-288 | 3 | 239,901-240,330 | 94.9-95.1 % | 103.9-104.3 |

At the peak sample of the 170 GB run, the scheduler held 227.7 GiB of VmRSS, 69.4 GiB above the 158.3 GiB of declared pools. The six tokenizer workers held 2.90-3.85 GiB each (21.0 GiB in total), the detokenizer 1.45 GiB, and 38 further Python processes 14.6 GiB. The processes other than the scheduler held 37.0 GiB (sums of the per-process values; derived). The 170 / 42 setting had been sized for about 68.7 GiB of scheduler memory outside the pools (measured at 450 GB), about 10 GiB for the other server processes (an assumption) and a fixed 10 GiB engine host reserve. The other processes held about 27 GiB more than assumed (derived), and the tree peaked 18,395 MiB over the budget. At 140 / 34 the peaks stayed at 94.3-96.0 %.

### Which host pool binds

End-of-run `/metrics` gauges and counters (cumulative since server start, warmup included); host-hit share = host-sourced cached prompt tokens / streaming prompt tokens:

| HiCache / Mamba (GB) | Tree | Client concurrency | Host Mamba states used / total | Host KV tokens used / total | Host hits, % of prompt tokens | Uncached, % of prompt tokens |
|---|---|---:|---:|---:|---:|---:|
| 140 / 34 | fork head | 224 | 576 / 577 | 7,695,680 / 7,702,016 | 0.83 | 13.46 |
| 140 / 34 | + scheduler options | 256 | 577 / 577 | 7,691,008 / 7,702,016 | 0.97 | 13.70 |
| 140 / 34 | fork head | 320 | 577 / 577 | 7,693,632 / 7,702,016 | 0.98 | 16.04 |
| 140 / 70 | fork head | 256 | 809 / 1,187 | 5,068,608 / 5,086,272 | 2.76 | 12.20 |
| 140 / 70 | + scheduler options | 256 | 788 / 1,187 | 5,085,696 / 5,086,272 | 2.88 | 12.35 |
| 140 / 70 | + scheduler options | 288 | 775 / 1,187 | 5,085,952 / 5,086,272 | 3.29 | 13.08 |
| 450 / 110 | + scheduler options | 384 | 1,818 / 1,864 | 24,703,488 / 24,704,576 | 10.42 | 10.07 |
| 450 / 110 | + scheduler options | 384 | 1,789 / 1,864 | 24,695,616 / 24,704,576 | 10.87 | 9.97 |
| 450 / 150 | + scheduler options | 384 | 1,644 / 2,542 | 21,796,800 / 21,798,144 | 9.35 | 10.47 |

- Before each move both host pools were full or nearly full, so the gauges alone did not identify the binding pool. A code read at fork fd490bb5, recorded in the campaign README, gives the mechanism by which the state pool can bind ([excerpt](items/artifacts/007-host-only-checkpoint-code-read.txt)): with host-only Mamba checkpoints every radix Mamba checkpoint lives in the host Mamba pool, also for device-resident KV, and a full pool evicts host states.
- At 140 GB, Mamba states bound. The matched move from Mamba 34 to 70 GB used the same tree, client concurrency 256 and GPU, with a byte-identical server command and one environment line changed. The state pool went from 577 of 577 to 788 of 1,187 used while the smaller KV pool stayed full. Host hits rose from 0.97 % to 2.88 % of prompt tokens and the uncached share fell from 13.70 % to 12.35 %. The same move on the fork-head tree read 809 of 1,187 states and 2.76 % host hits, against 0.96 % and 576 of 577 states quoted for its control in the campaign README.
- At 450 GB, host KV bound. The converse matched move from Mamba 110 to 150 GB at client concurrency 384 left the state pool 65 % used (1,644 of 2,542, derived) with the KV pool full. Host hits fell from 10.42 % and 10.87 % to 9.35 %.
- Unit sizes (derived from the nominal split and the pool totals): about 59 MB of host memory per Mamba state slot (58.93-59.01 MB) and about 13.76 kB per host KV token (the KV part also holds the QSA indexer share).

No real-acceptance gate ran at 170 or 140 GB or with a 150 GB Mamba share. Of the runs published here, only the 450 / 110 runs with the scheduler options have a real-acceptance gate on their exact tree and server command (without the simulated-acceptance variables): InferenceX lm-eval GSM8K chat 5-shot 0.9788 strict and flexible and a multi-needle test 50/50, at client concurrency 192. These runs are InferenceX AgentX FAST timing runs (1,200 s scored window, one warmup request per lane, simulated MTP acceptance 2.32), and the published values are memory, pool and cache counters, not throughput or quality results.

## Environment

[Recorded environment](items/env/environment.md): node, model, image, the budget arithmetic, the engine trees and every serving flag; the runs differ only in `--hicache-size`, `SGLANG_HICACHE_MAMBA_SIZE_GB`, the client concurrency and, where marked, the scheduler options.

## Reproduce

1. Compute the per-GPU budget from the node's MemTotal: (floor(MemTotal_kB / 1024) - 16,384) // GPUs per node, in MiB.
2. Budget the whole server tree, not only the pools. Here the tree peaked 102.4-106.5 GiB above the declared pools (PLE table, workers and runtime included). Size the pools so that the pools plus this overhead stay below the budget, and verify with a measured run.
3. Serve the configuration of the [recorded environment](items/env/environment.md), changing only `--hicache-size` and `SGLANG_HICACHE_MAMBA_SIZE_GB`, with the client's `KV_OFFLOAD_DRAM_SIZE` equal to `--hicache-size`. Use a fresh server per point.
4. Run a sampler beside the server ([excerpt](items/artifacts/008-server-tree-sampler.txt)). Every 5 s, sum VmRSS, RssAnon, RssFile and RssShmem over the server's process group plus the descendants of its main process; record cgroup `memory.current` and MemAvailable; report the peak, its margin to the budget and the per-process breakdown at the peak sample. To check the budget by cgroup charge instead, run once with `memory.max` set to the budget on a server-only cgroup.
5. At the end of each run read `/metrics`: `sglang:hicache_host_mamba_used_states`, `sglang:hicache_host_mamba_total_states`, `sglang:hicache_host_used_tokens`, `sglang:hicache_host_total_tokens`, `sglang:cached_tokens_total{cache_source="host"}`, `sglang:prompt_tokens_total{is_streaming="true"}` and `sglang:uncached_prompt_tokens_histogram_sum`.
6. If both host pools end full, move the split in a matched pair: the same total, tree, concurrency and GPU, with only the Mamba share changed. The pool that stays full while host hits rise after it grows is the binding pool. Repeat the move at every total size; a split ratio from one total did not carry to another here.

## Limitations

- Throughput effects are withheld: the split moves, the reductions from 450 to 170 or 140 GB, the concurrency sweep at 140 GB and the scheduler options at 140 GB. The split and option rows are ungated single candidate runs, the size reductions lost throughput, one c288 row was confounded by KFD queue evictions of the scheduler process (cause not established), and no real-acceptance gate covers 170 or 140 GB or the 150 GB Mamba share.
- The budget check is an RSS measure on one node, not an enforced cap. RSS sums count a shared page once per process, 5 s sampling can miss a short peak, and no run set `memory.max`. Whether pinned or host-registered memory is charged to a cgroup on ROCm was not measured.
- Only Mamba shares of 34 and 70 GB at 140 GB, and 110 and 150 GB at 450 GB, were tried; the best split at either total is unknown.
- The counters are cumulative from server start, warmup included. The counter files of the fork-head 140 / 34 control at c256 were not archived; its values are quoted from the campaign README.

## Evidence

- [Observations with units, scope and source digests](items/result/observations.json)
- [Recorded environment](items/env/environment.md)
- [001-server-tree-memory-170-42-c384.txt](items/artifacts/001-server-tree-memory-170-42-c384.txt)
- [002-server-tree-memory-140-34-c384.txt](items/artifacts/002-server-tree-memory-140-34-c384.txt)
- [003-pool-gauges-140-34-c256.txt](items/artifacts/003-pool-gauges-140-34-c256.txt)
- [004-pool-gauges-140-70-c256.txt](items/artifacts/004-pool-gauges-140-70-c256.txt)
- [005-pool-gauges-450-110-c384.txt](items/artifacts/005-pool-gauges-450-110-c384.txt)
- [006-pool-gauges-450-150-c384.txt](items/artifacts/006-pool-gauges-450-150-c384.txt)
- [007-host-only-checkpoint-code-read.txt](items/artifacts/007-host-only-checkpoint-code-read.txt)
- [008-server-tree-sampler.txt](items/artifacts/008-server-tree-sampler.txt)

[Source manifest](../SOURCE.json)
