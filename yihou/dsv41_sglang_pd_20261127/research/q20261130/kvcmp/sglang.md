# KV cache in SGLang PD (DSv4.1-Flash, MI355X): bytes, memory config, GPU/CPU capacity, KV metrics by phase

Date 2026-11-30. Scope: PD disaggregation only, prefill (P) and decode (D) engines treated separately.
Tags: [FH] = I read the line (path:line or log line); [2H] = arithmetic/inference, formula shown.

Abbreviations
- SG = `yihou/dsv41_sglang_pd_20261127/debug/sgl6be/python/sglang/srt` (image source, commit 6be0d75; same tree q6/q1 used).
- RUNS = crusoe `/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs`.
- r22 = `RUNS/s12-v3120r22-p3log-c768f` (P4D4 c768, `--log-requests`), r20 = `RUNS/s12-v3037r20-p3-c768f` (P4D4 c768, same flags
  without request logging), r23 = `RUNS/s14-v3228r23-base-p2d2` (TP2 DP2 engines, c640; still in warmup when read, startup lines only).
- P = `--disaggregation-mode prefill`, D = decode. Each P4/D4 engine = TP4 DP4 EP4 with DP attention, i.e. 4 DP ranks, each rank has
  its own KV pools, radix tree and host pool.
- Helper scripts (read-only, run on the crusoe login node): `kvcmp/scratch/smx.py` (per-phase stats from aiperf
  `server_metrics_export.json`), `gphase.py` (gauges.txt + server.log batch lines per phase), `fmt.py`; raw outputs
  `kvcmp/scratch/smx_*.json`, `gph_r2*.json`, `fmt_*.txt`.

## TL;DR

| item | P (prefill engine) | D (decode engine) |
|---|---|---|
| bytes / long-context token (target, outside the 128-token window) | 1,632.5 B, budgeted as 1,673.31 B incl. draft reserve | same |
| extra bytes / token inside the sliding window | +25,155 B (40 target + 3 draft SWA layers x 585 B) | same |
| `--mem-fraction-static` (last value on cmd) | 0.85 | 0.85 |
| KV budget per GPU (`available_bytes`) | 150.23 GiB | 150.23 GiB |
| SWA pool (cap mode) | 968,448 slots = 21.63 GiB (prefix_tails 2048) | 297,984 slots = 6.66 GiB (prefix_tails 0) |
| GPU token capacity (`max_total_num_tokens`) per DP rank / per engine | 82,510,336 / 330.0M | 92,113,152 / 368.5M |
| max running requests per DP rank | 128 | 256 |
| host (HiCache) per DP rank | 238.6 GB pinned, 123,765,504 full tokens + 1,452,544 SWA slots | none |
| host per engine | 954.3 GB, 495.1M full tokens | 0 |
| P device evictable (radix cache) profiling mean per rank | r22 65.5M / r20 72.7M tokens | 0 (radix disabled) |
| P host used profiling mean (max) per rank | r22 65.9M (79.6M) = 53 % (64 %); r20 75.0M (94.1M) = 61 % (76 %) | - |
| D full usage profiling mean (max) | - | r22 0.31 (0.47); r20 0.28 (0.41) |
| token-level prefix hit on P, aiperf profiling window | r22 0.855 (device 0.846 + host 0.009); r20 0.909 (0.901 + 0.009) | - |

Key observations (each backed below; no mechanism claimed):
- On P the device full pool never runs out: `kv_available_tokens` profiling mean 16.6M (r22) / 9.1M (r20) per rank; tokens evicted from
  the device in the 1,240 s profiling window: 0.30M (r22) and 43.5M (r20) summed over 4 ranks, vs 1,153M / 2,071M prompt tokens.
- With `write_through`, the host tier holds nearly the same content as the device cache: host used ~= device evictable
  (65.9M vs 65.5M r22; 75.0M vs 72.7M r20, per rank means). Host-only content is therefore ~0.5-2.3M tokens per rank [2H, difference].
- P SWA pool is ~99 % held by cached prefix tails: `swa_available_tokens` mean 11.4k of 968k per rank, `swa_evictable_tokens` 939k.
- On D, nothing in the KV / slot accounting blocked admission: `num_decode_prealloc_queue_reqs` was 0 at every scrape in warmup and
  profiling (both runs); full usage max 0.47, SWA usage max 0.53, running max 140 of 256 per rank. Requests wait in the D transfer
  queue (mean ~95 per rank) for the KV from P.

---

## 1. Theoretical KV bytes per token (SGLang, DSv4.1-Flash)

### 1.1 Model facts used
- Config (`codex.dsv41.research/evidence/dsv41-checkpoint-config.json`, read with python [FH]): `head_dim 512`, `qk_rope_head_dim 64`
  (so nope = 448), `num_hidden_layers 40`, plus 3 DSpark draft layers. Layer kinds per `research/model_structure_impl.md:117-118` [FH,
  previous first-hand read of `/perf_apps/chaox/models/DeepSeek-V4.1-Flash/config.json`]: compress ratio 0 (SWA only) for layers 0, 1
  and draft 40-42; ratio 2 for 2-19 with kv_source layers 2, 8, 14; ratio 1 for 20-39 with kv_source layer 20. **No c4 / c128 layers.**
- Sliding window 128 (log `window_128 token usage` [FH: r22 d0/server.log "Decode batch" lines]); page size 256
  ("setting page_size to 256", r22 p0/server.log:9 [FH]); `kv_cache_dtype fp8_e4m3` (server_args [FH]).

### 1.2 Per pool (from code + host-pool log lines, which print the exact per-page bytes)
Host-pool lines (r22 p0/server.log:363-437, DP0 [FH]) give per-page item bytes for each device pool (host pools mirror the device row layout):

| pool | layers | item_bytes / page | tokens / page | bytes / token / layer | source |
|---|---|---|---|---|---|
| `swa` (SWA KV, target 40 + draft 3) | 43 | 149,760 | 256 | 585 | [FH] log :363 |
| `deepseek_v4_c1` (ratio-1 compressed KV) | 1 (layer 20) | 149,760 | 256 | 585 | [FH] :371 |
| `deepseek_v4_c1_indexer` (fp4 keys) | 1 | 16,384 | 256 | 64 | [FH] :375 |
| `deepseek_v4_c1_indexer_scale` | 1 | 1,024 | 256 | 4 | [FH] :383 |
| `deepseek_v4_c2` (ratio-2 compressed KV) | 3 (2, 8, 14) | 74,880 | 128 slots per 256 tokens | 585 per slot = 292.5 per token | [FH] :397 |
| `deepseek_v4_c2_indexer` | 3 | 8,192 | 128 slots | 64 per slot | [FH] :435 |
| `deepseek_v4_c2_indexer_scale` | 3 | 512 | 128 slots | 4 per slot | [FH] :437 |

- 585 B per latent slot: the configurator's FlashMLA-layout estimate is `qk_nope + 2*qk_rope + 8` = 448 + 128 + 8 = 584
  (SG `model_executor/pool_configurator.py:1236-1238` [FH]); the sizing actually uses `layout.page_bytes(page)/page`
  (`pool_configurator.py:1522-1540` [FH]) = 149,760/256 = 585 [2H]. Where the extra 1 B/slot comes from is not established.
- Indexer bytes: fp4 = `index_head_dim//2 + index_head_dim//32` = 64 + 4 = 68 B (SG `mem_cache/deepseek_v4_memory_pool.py:64-68` [FH];
  low-ratio indexer pools forced fp4, `pool_configurator.py:1297-1301` [FH]).
- No c4 / c128 pools exist: the log prints `c4=20627584, c128=644612` in "DSV4 pool sizes" (r22 p0:295 [FH]) but those are configurator
  values for absent ratios (no host pool and no `c4_state`; see model_structure_impl.md:119-121). `c4_state=0, c128_state=0` [FH].
- Ratio-2 open-pair state: request-scoped fp32 ring, `c2_state_fixed=0.01 GB` P / 0.02 GB D (log [FH]); formula
  `pool_configurator.py:1703-1717` [FH].
- DSpark draft: a second `DeepSeekV4TokenToKVPool` with `c4_size=0 ... swa_size=968448` (r22 p0:319-331 [FH]): the draft owns only SWA
  (3 layers), sized at the same slot count as the target SWA pool. Measured: "Memory pool end" 44.25 -> 42.67 GB = 1.58 GiB
  (p0:318/324 [FH]) = 968,448 x 3 x 585 B = 1.70e9 B = 1.58 GiB [2H].

### 1.3 bytes_per_full_token reconciliation (log: `bytes_per_full_token=1673.31`, P and D [FH r22 p0:294, d0:297])
Code: `_get_bytes_per_full_token` (`pool_configurator.py:1610-1619`) = `swa_ratio*bytes_per_swa_token` (0 in cap mode) +
sum over owner layers of `_compressed_bytes_per_full_token(ratio)` (`:1563-1578`): ratio 1 and 2 -> `(kv_bytes_per_token(ratio) +
low_ratio_index_bytes)/ratio`; then `*= (target_layers + 1)/target_layers` for a speculative draft (`:1415-1426`, line 1424) [FH].
- ratio 2: 3 layers x (585 + 68)/2 = 979.5 B [2H]
- ratio 1: 1 layer x (585 + 68)/1 = 653.0 B [2H]
- sum 1,632.5 B; x 41/40 = **1,673.31 B** = log value exactly [2H].
- So a long-context token (outside the 128-token window, cached or running) costs **1,632.5 B of target KV per GPU** (DP attention: each
  rank holds whole tokens; no TP split of KV) and is budgeted at 1,673.31 B (2.5 % draft reserve; the draft owns no compressed KV).

### 1.4 SWA bytes and reconciliation (log: `swa_fixed=21.63 GB` P, `6.66 GB` D [FH])
`_get_bytes_per_swa_token` = `kv_bytes_per_token * num_swa_layers` (+ c4 state, 0 here) (`pool_configurator.py:1545-1561`), num_swa_layers =
40 target layers (`:1541-1543`), then x 41/40 (`:1425`) [FH].
- 585 x 40 x 1.025 = 23,985 B per SWA slot (budget) [2H]; P 968,448 x 23,985 = 23.23e9 B = 21.63 GiB = log; D 297,984 x 23,985 =
  7.15e9 B = 6.66 GiB = log [2H]. (The "GB" in the "DSV4 memory calculation" line is GiB: `/ (1 << 30)`, `:1862-1872` [FH].)
- Physical SWA per in-window token = 40 x 585 (target) + 3 x 585 (draft pool) = **25,155 B** [2H].
- Therefore: token outside the window 1,632.5 B; token inside the window 1,632.5 + 25,155 = **26,787.5 B** (16.4x) [2H].
- SWA is paged (256 tokens) and sized per request by cap mode (section 2.3): 1,164 slots per running request [2H from log, below].

### 1.5 Check against KV transfer size (P -> D)
`kv_transfer_total_mb` = `transfer_total_bytes / 2^20` per request (SG `observability/req_time_stats.py:1040-1043` [FH]).
Profiling mean per transfer: r22 186.3 MiB = 195.3e6 B; r20 196.9 MiB = 206.5e6 B [FH smx]. Mean prompt per request:
r22 1,153.48M prompt tokens / 10.28k requests (P queue_time count) = 112.2k; 112.2k x 1,632.5 = 183.2e6 B, leaving ~12e6 B
~= 2 SWA pages x 43 layers x 149,760 B (12.9e6) [2H]. Consistent with "all prompt pages + 1-2 SWA pages" but not verified field by field.

---

## 2. Memory configuration (`--mem-fraction-static` and SWA sizing)

### 2.1 What `--mem-fraction-static` fractions (code)
SG `mem_cache/kv_cache_configurator.py:3002-3071` `_profile_available_bytes` [FH]:
```
available_gpu_memory = get_available_gpu_memory(...)            # free now, after target+draft weights loaded (min over ranks)
slack_gb = pre_model_load_memory * (1 - mem_fraction_static)    # pre_model_load_memory = free memory before weight load
rest_memory = available_gpu_memory - slack_gb - mm_reservation_gb
return rest_memory * 2^30   # = KV budget (available_bytes)
```
So mfs is a fraction of the **free memory measured before weight loading** (not of total HBM): weights + KV pools together may use
`mfs x pre_load_free`; the rest (`(1-mfs) x pre_load_free`) is left for activations, CUDA graphs, NCCL/RCCL buffers etc.
Post-capture headroom uses the same slack (`model_executor/model_runner_components/kv_pool_runtime.py:73-77` [FH]); in these runs
`max_total_num_tokens` after capture equals the pool size (no resize visible in logs; P/D "max_total_num_tokens=" lines [FH]).

Reconciliation P (r22 p0 [FH]): pre-load free 278.19 GB (line 181, min 278.15), after target 194.24-194.37 (246-252), after draft
192.06-192.18 (277-287), mm reservation 0.10 GB (289). 192.06 - 278.15 x 0.15 - 0.10 = 150.24 ~= `available_bytes=150.23 GB` [2H].
Same 150.23 on D (d0:297 [FH]).

| | P r22 | D r22 | P r23 (TP2 DP2) | D r23 |
|---|---|---|---|---|
| mfs | 0.85 (cmd has 0.85 twice) | 0.85 | 0.85 | 0.85 |
| target weights per GPU | 83.91 GB | 83.91 GB | 151.71 GB | 151.71 GB |
| draft weights per GPU | 2.18 GB | 2.18 GB | 3.52 GB | 3.52 GB |
| available_bytes (KV budget) | 150.23 GiB | 150.23 GiB | 81.76 GiB | 81.76 GiB |
| swa_fixed | 21.63 GiB | 6.66 GiB | 25.69 GiB | 8.32 GiB |
| free after pools ("Memory pool end", draft) | 42.67 GB | 43.21 GB | 40.70 GB | 41.68 GB |
| free at serve start (`available_gpu_mem`) | 36.27 GB (no graphs on P) | 24.09 GB (after ~19 GB of decode graphs) | 37.77 GB | 19.50 GB |
All [FH] from the "Load weight end", "DSV4 memory calculation", "Memory pool end", "max_total_num_tokens=" lines of each server.log.

### 2.2 Flags in effect (argparse: last value wins; server_args dump confirms [FH r22 p0/d0 `server_args=`])
P: `--mem-fraction-static 0.85 --chunked-prefill-size 65536` (server_args shows 16384 = per DP rank), `--swa-prefix-tails 2048`
(cmd also has 12288 earlier; log `prefix_tails=2048`), `--max-running-requests 512` (128 per rank), `--enable-hierarchical-cache
--hicache-ratio 1.5`, `hicache_write_policy write_through`, `hicache_mem_layout page_first`, `hicache_io_backend kernel`,
`hicache_storage_backend None`, `radix_eviction_policy lru`.
D: `--max-running-requests 1024` (256 per rank), `--swa-prefix-tails 0`, `disable_radix_cache True`, `enable_hierarchical_cache False`,
`disaggregation_decode_enable_offload_kvcache False`, `disaggregation_decode_extra_slots 0`, chunked 4096.

### 2.3 SWA sizing mode "cap" (both engines)
Log: P `DSV4 SWA sizing: mode=cap, swa_tokens=968448, request_cap+headroom=968448, prefix_tails=2048`; D `swa_tokens=297984 ... prefix_tails=0` [FH].
Code `_resolve_swa_cap_tokens` (`pool_configurator.py:1497-1520`) = `ceil_align(compute_swa_request_cap(...) + prefix_tails*(window+page))`;
`compute_swa_request_cap` (`:1055-1096`): per_request = window + eviction_interval*draft_tokens + page + decode_alloc;
D: `per_request * reqs_per_rank + (window+page)*extra_slots`; P: `per_request * reqs_per_rank + chunks_in_flight(2)*chunked_prefill + page` [FH].
- D: 297,984 = per_request x 256 + 0 -> per_request = **1,164 slots** [2H].
- P: 968,448 - 2048 x (128+256) = 182,016 = 1,164 x 128 + 2 x 16,384 + 256 [2H, closes exactly].
- r23 P: 1,164 x 256 + 2 x 32,768 + 256 + 786,432 = 1,150,208 = log [2H].
- `--swa-prefix-tails` (`_resolve_swa_prefix_tails`, `:1478-1495`): number of cached prefix tails the SWA pool keeps addressable; a cached
  prefix is reusable only while its last `sliding_window` tokens still hold SWA slots (code docstring) [FH]. P reserves 2048 tails x 384
  slots = 786,432 slots = 81 % of its SWA pool [2H]; D reserves none.
- The SWA pool bytes are subtracted as fixed bytes before full tokens are computed (`calculate_pool_sizes`, `:1811-1874`) [FH], which is
  why P (21.63 GiB SWA) has fewer full tokens than D (6.66 GiB).

---

## 3. GPU token capacity

| | P r22/r20 | D r22/r20 | P r23 | D r23 |
|---|---|---|---|---|
| full tokens per DP rank (`max_total_num_tokens`) | 82,510,336 | 92,113,152 | 35,958,528 | 47,102,720 |
| DP ranks per engine | 4 | 4 | 2 | 2 |
| full tokens per engine | 330.0M | 368.5M | 71.9M | 94.2M |
| SWA slots per rank | 968,448 | 297,984 | 1,150,208 | 372,480 |
| draft SWA slots per rank | 968,448 | 297,984 | - | - |
| `num_pages` gauge (full/256) | 322.3k | 359.8k | | |
| max_running_requests per rank | 128 | 256 | 256 | 320 |
| req slots per rank (`_get_num_req_slots`) | 129 | 257 | | |
All [FH] logs / aiperf gauge `sglang:num_pages`; per-engine = x DP ranks [2H]; req slots = max_running + extra_slots(0) + 1
(`pool_configurator.py:1677-1680` [FH]).

Derivation of 82,510,336: (150.23 - 21.63 - 0.01) GiB x 2^30 / 1,673.31 = 82.51M, page-aligned (`:1840-1857`) [2H]. Bytes actually in the
target pool at that size: 82.51M x 1,632.5 + 968,448 x 40 x 585 = 157.4e9 B = 146.6 GiB; measured "Memory pool end" drop
192.09 -> 44.25 = 147.8 GB (padding pages and c2 state not itemised) [2H].

What the "full token" unit means: one logical prompt/output position. Its physical cost is 1,632.5 B (compressed c2/c1 + indexers).
The c2/c1 pools are sized `full/2` and `full` internally (`c4_max = full//4` etc. are computed but unused for this model).

### 3.1 What limits admission on D (r22, r20)
Code: the decode prealloc queue (`disaggregation/decode.py:1637-1840`) admits a request from the prealloc queue into the transfer
queue only if a req slot is free (`req_to_token_pool.available_size() <= 0 -> break`, `:1778`), and the full and window (SWA) token
budgets cover it (`_window_aware_allocatable_token_budgets` / `_allocatable_token_budgets`, `:1669-1686`, `:2750-2790`), reserving
`retractable_tokens` for running requests (`:1662-1667`) [FH]. A request that cannot be admitted stays in the prealloc queue, so
`sglang:num_decode_prealloc_queue_reqs > 0` is the observable signal [2H from the same code].
Observed (aiperf scrapes every ~0.35 s, 4 DP ranks; gauges.txt every 5 s) [FH smx/gph]:
- `num_decode_prealloc_queue_reqs`: max 0 in warmup and profiling, both runs; `#prealloc-req` in every "Decode batch" log line: max 0.
- `#retracted-req` max 0; `num_retracted_reqs` 0.
- full usage max 0.47 (r22) / 0.41 (r20); SWA usage max 0.53 / 0.38; running max 140 / 82 per rank (cap 256).
- transfer queue (`num_decode_transfer_queue_reqs`) mean 98.6 / 91.8 per rank, max 241 / 149.
- D `kv_transfer_alloc_ms` (D side = time from bootstrap done to entering the transfer queue, i.e. waiting for the D allocation,
  `req_time_stats.py:1129-1140` [FH]): profiling mean 9.8 ms (r22) / 1.1 ms (r20); r22 warmup mean 26.1 s with p50 71 ms (a tail; not
  explained: the prealloc gauge was 0 at all scrapes - not established).
=> In these runs, D KV capacity, SWA slots and max-running did not limit admission (observed); what keeps D running at a mean
60 (r22) / 38 (r20) requests per rank is outside this KV accounting.

---

## 4. CPU (HiCache host) capacity

### 4.1 Sizing code and `--hicache-ratio`
SG `mem_cache/hybrid_cache/hybrid_pool_assembler.py:537-563` `_deepseek_v4_num_host_pages` [FH]:
```
device_full_pages = ceil(token_to_kv_pool_allocator.size_full / page_size)
device_swa_pages  = ceil(kvcache.swa_size / swa_page_size)
if hicache_size > 0: raise "DeepSeek V4 HiCache currently does not support --hicache-size; use --hicache-ratio"
full_host_pages = int(device_full_pages * hicache_ratio);  swa_host_pages = int(device_swa_pages * hicache_ratio)
```
i.e. host capacity = ratio x device capacity, per DP rank, separately for the full (c1/c2/indexer) pools and the SWA pool.
The SWA host pool includes the draft's SWA buffers (`device_buffers=[*swa_info.buffers, *mtp_swa_device_buffers]`, `:866-882` [FH]),
hence 43 layers. Logical host pool for the radix tree: `LogicalHostPool(num_host_pages*page_size, ...)` (`:857-859`) [FH].

### 4.2 Per pool (r22/r20 P, per DP rank; identical on the 4 ranks) [FH r22 p0:363-437]

| host pool | layers | pages | item_bytes | GB (1e9) |
|---|---|---|---|---|
| swa | 43 | 5,674 | 149,760 | 36.54 |
| deepseek_v4_c1 | 1 | 483,459 | 149,760 | 72.40 |
| deepseek_v4_c1_indexer | 1 | 483,459 | 16,384 | 7.92 |
| deepseek_v4_c1_indexer_scale | 1 | 483,459 | 1,024 | 0.50 |
| deepseek_v4_c2 | 3 | 483,459 | 74,880 | 108.60 |
| deepseek_v4_c2_indexer | 3 | 483,459 | 8,192 | 11.88 |
| deepseek_v4_c2_indexer_scale | 3 | 483,459 | 512 | 0.74 |
| **total per rank** | | | | **238.58** |

- Pages check: 82,510,336/256 = 322,306 x 1.5 = 483,459; SWA 968,448/256 = 3,783 x 1.5 = 5,674 [2H].
- Host full tokens per rank = 483,459 x 256 = **123,765,504** = gauge `sglang:hicache_host_total_tokens` [FH aiperf export] ; per engine
  495.1M [2H]. Host SWA slots per rank 5,674 x 256 = 1,452,544 [2H].
- Host bytes per full token = 585 + 68 (c1) + 3 x (585 + 68)/2 (c2) = 1,632.5 B (no draft reserve); per SWA slot 43 x 585 = 25,155 B [2H].
- Host bytes per P engine: 4 x 238.58 = 954.3 GB pinned + mlocked ("Host buffer mlock ... locked", e.g. p0:362 34.03 GiB for swa) [FH/2H].
- r23 P (TP2 DP2) per rank: swa 43.40 + c1 31.55 + 3.45 + 0.22 + c2 47.33 + 5.18 + 0.32 = 131.45 GB; 210,694 pages = 53.94M host full
  tokens per rank (1.5 x 35.96M) [FH r23 p0 log, 2H sums].
- The `hicache_host_*_tokens` gauges read the full pool only: `host_pool = tree_cache.token_to_kv_pool_host or full_kv_pool_host`,
  `used = logical_size - available_size()` (`managers/scheduler_components/metrics_reporter.py:1206-1221` [FH]). Host SWA occupancy has
  no gauge.

### 4.3 Write policy
`hicache_write_policy=write_through` [FH server_args]. Code: `write_through_threshold = 1 if write_through else 2`
(`mem_cache/unified_radix_cache.py:627-629`), and a node is backed up when `hit_count >= write_through_threshold` and not yet backed up
(`mem_cache/unified_cache/unified_tree_core.py:1259-1277`) [FH] => every inserted prefix node is copied D->H on its first count.
Storage tier (L3): `hicache_storage_backend None` (no UMBP/Mooncake store; also q1_umbp.md).

### 4.4 D has no host tier
D: `enable_hierarchical_cache False`, `disable_radix_cache True`, `disaggregation_decode_enable_offload_kvcache False`,
`disaggregation_decode_retraction_backup None` [FH d0 server_args]; 0 "host memory for V4" lines in d0/server.log [FH grep -c].
(`hicache_host_memory_fraction 0.8` appears in D server_args but no host pool is allocated.)

---

## 5. KV metrics over time

### 5.1 Windows (aiperf `server_metrics_export.json` `summary.phase_time_ranges` [FH])
| run | warmup | profiling | drain (to last gauges.txt scrape) |
|---|---|---|---|
| r22 | 03:28:24.73Z - 04:09:10.19Z (2,445 s) | 04:09:10.25Z - 04:29:50.25Z (1,240 s) | 04:29:50Z - 04:35:17Z |
| r20 | 01:02:50.99Z - 01:34:03.00Z (1,872 s) | 01:34:03.02Z - 01:54:43.02Z (1,240 s) | 01:54:43Z - 02:00:06Z |
- Profiling and warmup stats below are aiperf's own per-phase stats (scrape ~0.35 s; gauges: avg/p50/max per DP-rank series, I report
  mean over the 4 ranks of avg and p50, and max over ranks of max; counters: delta over the phase summed over ranks; histograms:
  count/sum delta). Code: aiperf `server_metrics/accumulator.py:156-245` (profiling window = ctx.start_ns..end_ns, warmup separately) [FH].
- Drain: every gauge in gauges.txt (P and D) is 0 at all 50 / 65 scrapes after profiling end (r22) and 49 / 64 (r20) [FH gph], and
  all histogram counts have zero delta. Nothing runs in drain; it is not tabulated further.
- r22 runs with `--log-requests` and processed about half the prompt tokens of r20 in the same window (1,153M vs 2,071M) [FH]; its
  numbers are not a like-for-like copy of r20.
- r23 had not reached profiling when read (no server_metrics_export.json; s3.log ends at the smoke test 04:57Z [FH]).

### 5.2 Metric definitions (code)
Gauges are updated on P once per prefill batch (`report_prefill_stats` -> `pool_stats.update_scheduler_stats`, `metrics_reporter.py:722, 871`)
and on D every `decode_log_interval`=40 decode steps (`:927`, `:1080`; value 40 from d0 server_args), plus an idle refresh if stale for
30 s (`:1500-1546`) [FH]. Usage gauges come from `pool_stats_observer.py` (SG `managers/scheduler_components/`) [FH]:

| metric | definition (code) |
|---|---|
| `sglang:full_token_usage` (metrics_collector.py:427) | `(capacity - available - evictable)/capacity` of the full pool (`pool_stats_observer.py:377, 385-386`). **Excludes radix-cached (evictable) tokens**: it is the share held by live requests, not cache fill. |
| `sglang:token_usage` (:421) | `round(max(full_token_usage, each window usage), 2)` (`pool_stats_observer.py:115-120, 176`). On P it is the SWA value (0.02), on D the max of full and SWA. |
| `sglang:swa_token_usage` / `window_token_usage{window_128}` (:439/:433) | same formula on the SWA sub-pool, evictable = window-evictable of the tree (`:395-401`). |
| `sglang:kv_used_tokens` = `num_used_tokens` (:473/:455) | `capacity - available - evictable` of the full pool (`:195`, `:107-113` takes the max over full and windows; here full dominates). |
| `sglang:kv_available_tokens` (:461) | free slots of the full pool (`full.available`). |
| `sglang:kv_evictable_tokens` (:467) | `tree_cache.full_evictable_size()` = radix-cached, unlocked tokens (device prefix cache). |
| `sglang:swa_{used,available,evictable}_tokens` (:509/:497/:503) | same three for the target SWA pool. |
| `sglang:hicache_host_used_tokens` / `_total_tokens` (:822/:828) | full host pool `logical_size - available_size()` / `logical_size` (`metrics_reporter.py:1218-1221`). |
| `sglang:num_running_reqs` / `num_queue_reqs` (:381/:387) | running batch size / WAITING list (`metrics_reporter.py:1444-1446`). On P, prefill requests are counted in the batch report. |
| `sglang:num_prefill_bootstrap_queue_reqs` / `num_prefill_inflight_queue_reqs` (:623/:629) | P: requests in PD bootstrap (waiting for D handshake) / PD_SENDING (KV being sent) (`:1448-1454`). |
| `sglang:num_decode_prealloc_queue_reqs` / `num_decode_transfer_queue_reqs` (:640/:646) | D: waiting for D allocation / allocated and waiting for KV transfer (`:1456-1463`). |
| `sglang:prealloc_full_token_usage` / `prealloc_swa_token_usage` (:701 ...) | share of the D full / SWA pool held by requests whose transfer is pending (`:1476-1498`, doc :701-717). |
| `sglang:cache_hit_rate` (:405) | last prefill batch's token hit ratio, chunk continuations count 0 hits (q6 §1.1). Not a token-level hit rate. |
| `sglang:cached_tokens_total{cache_source}` / `prompt_tokens_total` (:2017/:1938) | per finished request (q6 §1.2). Ratio = token-level hit incl. host. |
| `sglang:prefill_effective_tokens_total{mode}` (:1092) | per-batch input / device_hit / host_hit tokens, retraction-corrected (q6 §1.2). |
| `sglang:evicted_tokens_total` (:2632) | device KV token slots freed by eviction, backed up or not (doc :2632-2637; inc `mem_cache/base_prefix_cache.py:504-507`). Whether SWA slots are included: not established. |
| `sglang:hicache_backup_tokens_total{pool}` (:2693) | tokens copied D->H per host pool (kv, swa), counted at write ack (`unified_radix_cache.py:4218-4231`). |
| `sglang:load_back_tokens_total{pool}` (:2650) | tokens copied H->D, counted at load ack (`unified_radix_cache.py:4280-4291`). |
| `sglang:hicache_dropped_tokens_total{reason}` (:2704) | device tokens destroyed without a host copy. |
| `sglang:kv_transfer_latency_ms`, `_total_mb`, `_speed_gb_s` (P) (:689/:746/:683) | P: transfer latency (backend value, else completion - transfer-queue entry, "only the last chunk"), bytes/2^20, MiB/1024/s (`req_time_stats.py:1015-1060`). |
| `sglang:kv_transfer_bootstrap_ms` / `_alloc_ms` (:734/:740) | P: bootstrap_done - bootstrap-queue entry / wait-queue entry - bootstrap_done (`req_time_stats.py:1061-1085`). D: bootstrap_done - prealloc entry / transfer-queue entry - bootstrap_done (`:1129-1140`). Same names, different intervals on P and D. |
| `sglang:queue_time_seconds` (:889) | histogram of queueing time (doc only; exact interval not traced). |
| `sglang:kv_cache_memory_usage_gb` (:1365) | always 0 in these runs (gauge not populated) [FH]. |

### 5.3 Prefill engine (port 6100), per DP rank unless "sum"
[FH] aiperf export via `scratch/smx_*.json` / `fmt_*.txt`; log columns from `gph_*.json` (P "Prefill batch" lines).

| metric | r22 warmup mean / p50 / max | r22 profiling mean / p50 / max | r20 warmup | r20 profiling |
|---|---|---|---|---|
| full_token_usage | 0.003 / 0.002 / 0.138 | 0.006 / 0.003 / 0.073 | 0.003 / 0.002 / 0.137 | 0.008 / 0.007 / 0.062 |
| swa_token_usage | 0.015 / 0.018 / 0.041 | 0.018 / 0.019 / 0.042 | 0.017 / 0.018 / 0.040 | 0.020 / 0.020 / 0.031 |
| token_usage | 0.017 / 0.020 / 0.14 | 0.019 / 0.020 / 0.07 | 0.019 / 0.020 / 0.14 | 0.020 / 0.020 / 0.06 |
| kv_used_tokens | 0.23M / 0.13M / 11.4M | 0.47M / 0.26M / 6.05M | 0.24M / 0.16M / 11.3M | 0.67M / 0.61M / 5.09M |
| kv_evictable_tokens (device cache) | 24.1M / 25.2M / 56.1M | **65.5M / 66.5M / 79.5M** | 28.0M / 28.6M / 56.6M | **72.7M / 74.5M / 82.5M** |
| kv_available_tokens (free) | 58.2M / 57.1M / 82.5M | 16.6M / 15.9M / 29.5M | 54.3M / 53.7M / 82.5M | 9.1M / 7.3M / 27.4M |
| device cache fill (used+evictable)/82.51M [2H] | 0.30 | 0.80 | 0.34 | 0.89 |
| swa_evictable_tokens | 432k / 450k / 952k | 939k / 939k / 952k | 500k / 503k / 952k | 939k / 939k / 952k |
| swa_available_tokens | 523k / 502k / 968k | **11.4k / 11.2k / 29.7k** | 452k / 449k / 968k | **10.5k / 10.6k / 30.5k** |
| hicache_host_used_tokens (of 123.77M) | 24.3M / 25.4M / 56.2M | **65.9M / 66.6M / 79.6M** | 28.2M / 28.8M / 56.6M | **75.0M / 75.2M / 94.1M** |
| host used fraction [2H] | 0.20 | 0.53 (max 0.64) | 0.23 | 0.61 (max 0.76) |
| num_queue_reqs | 51.8 / 27.2 / 197 | 79.5 / 73.5 / 212 | 50.0 / 35.2 / 206 | 85.9 / 108.8 / 130 |
| num_prefill_bootstrap_queue_reqs | 9.0 / 0 / 185 | 10.5 / 0.75 / 149 | 0.002 / 0 / 2 | 0.20 / 0 / 13 |
| num_prefill_inflight_queue_reqs | 0.38 / 0 / 34 | 1.90 / 1.0 / 39 | 0.28 / 0 / 35 | 2.61 / 2.5 / 18 |
| num_running_reqs | 1.08 / 1 / 33 | 2.23 / 1.5 / 28 | 1.10 / 1 / 15 | 2.81 / 3 / 11 |
| log `#pending-token` (per batch line) | 15.9M / 13.6M / 40.1M | 19.3M / 23.6M / 40.3M | 16.2M / 14.1M / 40.4M | 19.7M / 24.1M / 31.3M |
| log `#new-token` per batch | 16.4k | 16.2k | 16.4k | 16.2k |
| cache_hit_rate gauge (per-batch, see q6) | 0.019 / 0 / 0.998 | 0.426 / 0.144 / 0.996 | 0.010 / 0 / 0.997 | 0.688 / 0.890 / 0.993 |

Counters, phase deltas summed over 4 ranks:

| counter | r22 warmup | r22 profiling | r20 warmup | r20 profiling |
|---|---|---|---|---|
| prompt_tokens_total (streaming) | 302.2M | 1,153.5M | 302.2M | 2,071M |
| cached_tokens_total{device} | 80.8M | 975.7M | 77.5M | 1,865M |
| cached_tokens_total{host} | 0 | 10.74M | 0 | 18.06M |
| **token-level hit (device+host)/prompt** [2H] | 0.267 | **0.855** (0.846 + 0.009) | 0.256 | **0.909** (0.901 + 0.009) |
| prefill_effective_tokens{input} (computed) | 221.5M | 96.8M | 224.9M | 161.1M |
| prefill_effective_tokens{device_hit / host_hit} | 80.8M / 0 | 975.7M / 10.82M | 77.5M / 0 | 1,865M / 18.11M |
| evicted_tokens_total | 30.0k | **0.30M** | 33.5k | **43.5M** |
| hicache_backup_tokens_total{kv} | 220.3M | 92.4M | 223.8M | 148.8M |
| hicache_backup_tokens_total{swa} | 3.92M | 4.22M | 3.97M | 7.32M |
| load_back_tokens_total{kv / swa} | 0 / 0 | 17.2k / 26.4k | 0 / 0 | 27.6k / 36.6k |
| hicache_dropped_tokens_total (both reasons) | 0 | 0 | 0 | 0 |
| eviction_duration_seconds count / sum | 69 / 0.04 s | 630 / 0.98 s | 47 / 0.04 s | 3.5k / 5.15 s |
| hicache_backup_duration_seconds count / sum | 13.6k / 53.6 s | 6.1k / 24.9 s | 13.8k / 50.6 s | 10.3k / 37.9 s |
| load_back_duration_seconds count / sum | 0 | 93 / 1.18 s | 0 | 132 / 1.66 s |

Notes on the P counters (observations, not explanations):
- Host hits vs load-back: `prefill_effective_tokens{host_hit}` 10.82M (r22) / 18.11M (r20) but `load_back_tokens_total{kv}` 17.2k /
  27.6k in the same window (~630x apart). Which code path materialises the host-hit tokens, and whether `load_back_tokens_total`
  counts the same unit, is **not established** (next: trace `materialized_host_hit_len` from `schedule_policy.py:1053-1063` to the
  H->D copy and its counter).
- `hicache_backup_bytes_total` profiling = 23,807 GB (r22) / 38,399 GB (r20) summed over ranks, i.e. ~256 kB per backed-up kv token and
  ~950 GB/s against the backup-duration histogram sum (24.9 s / 37.9 s); `load_back_bytes_total` = 8.31 GB / 12.42 GB (~480 kB per
  load-back kv token). Neither matches 1,632.5 B/token + SWA pages, and the implied backup bandwidth is not physical for a host link.
  These byte counters are reported raw; their accounting is **not established**.
- Host used ~= device evictable in each window (65.9M vs 65.5M; 75.0M vs 72.7M profiling means; 24.3M vs 24.1M, 28.2M vs 28.0M warmup).
  This matches write_through copying every cached node (section 4.3); host-only content = difference, 0.2-2.3M tokens per rank [2H].
- Device cache fill rose from 0.30-0.34 (warmup mean) to 0.80-0.89 (profiling mean) and the free pool stayed > 7M tokens per rank at
  p50 in both runs: the device full pool was not full at p50. Whether it was ever exhausted at finer time scale: min of
  kv_available not extracted (aiperf stats have it; not read).
- P SWA pool: available ~1 % and evictable ~97 % of 968k slots in profiling. Whether SWA-tail eviction removes reusable prefixes
  (and so causes device misses while full tokens are free) is **not established**; measurement: per-request match length vs. the
  device-resident full prefix (q6 open item 1) plus a counter of SWA-tail evictions (no such gauge in this build).

### 5.4 Decode engine (port 6200), per DP rank unless "sum"

| metric | r22 warmup mean / p50 / max | r22 profiling | r20 warmup | r20 profiling |
|---|---|---|---|---|
| full_token_usage | 0.244 / 0.412 / 0.426 | **0.312 / 0.378 / 0.474** | 0.274 / 0.412 / 0.434 | **0.281 / 0.341 / 0.411** |
| swa_token_usage | 0.140 / 0.234 / 0.277 | 0.302 / 0.310 / 0.527 | 0.156 / 0.235 / 0.277 | 0.229 / 0.262 / 0.381 |
| token_usage | 0.245 / 0.412 / 0.43 | 0.333 / 0.380 / 0.53 | 0.274 / 0.412 / 0.43 | 0.287 / 0.343 / 0.41 |
| kv_used_tokens | 22.5M / 37.9M / 39.3M | 28.8M / 34.8M / 43.7M | 25.2M / 38.0M / 40.0M | 25.9M / 31.4M / 37.8M |
| kv_evictable_tokens | 0 | 0 | 0 | 0 |
| swa_used_tokens | 41.7k / 69.8k / 82.4k | 89.9k / 92.5k / 157k | 46.6k / 70.1k / 82.7k | 68.1k / 78.1k / 114k |
| prealloc_full_token_usage | 0.244 / 0.412 / 0.426 | 0.219 / 0.233 / 0.466 | 0.274 / 0.412 / 0.434 | 0.220 / 0.279 / 0.331 |
| prealloc_swa_token_usage | 0.138 / 0.232 / 0.264 | 0.125 / 0.121 / 0.306 | 0.154 / 0.232 / 0.265 | 0.115 / 0.145 / 0.186 |
| num_running_reqs | 0.65 / 1 / 6 | **60.1 / 43.5 / 140** | 0.84 / 1.25 / 4 | **38.4 / 38.8 / 82** |
| num_decode_transfer_queue_reqs | 106.6 / 178.5 / 205 | 98.6 / 93.8 / 241 | 119.0 / 179 / 205 | 91.8 / 115.2 / 149 |
| num_decode_prealloc_queue_reqs | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| num_queue_reqs, retracted, paused | 0 | 0 | 0 | 0 |
| decode_sum_seq_lens | ~1k | 8.53M / 5.87M / 21.4M | ~1.2k | 5.56M / 5.44M / 15.0M |
| log accept len (DSpark) | 3.50 | 3.51 | 3.53 | 3.51 |

- Warmup on D: running ~1-2 per rank while ~180-190 per rank sit in the transfer queue holding preallocated KV (full usage 0.41 =
  prealloc usage 0.41, ~38.4M tokens per rank for ~189 requests => ~203k tokens per request [2H]). The warmup requests are admitted on D
  immediately and wait for P.
- D cached_tokens_total reports the same device/host numbers as P (975.67M / 10.79M r22 profiling) [FH]; the D engine has no radix cache,
  so these are the P-side values carried with the request (mechanism not traced). Do not add D to P.

### 5.5 KV transfer (P <-> D), phase totals over 4 ranks [FH smx]

| metric | r22 warmup | r22 profiling | r20 warmup | r20 profiling |
|---|---|---|---|---|
| P transfers (count) | 1.78k | 10.25k | 1.78k | 18.17k |
| P latency_ms avg / p50 (mean of ranks) / p99 (max) | 737 / 466 / 21.7k | 333 / 227 / 1.6k | 455 / 469 / 2.1k | 231 / 225 / 823 |
| P total_mb avg (MiB) | 286.0 | 186.3 | 286.0 | 196.9 |
| P speed_gb_s avg / p50 | 7.9 / 0.62 | 8.4 / 2.5 | 9.0 / 0.54 | 8.7 / 3.6 |
| P bootstrap_ms avg / p50 | 50.3k / 37.4k | 4.6k / 1.0 | 47.1 / 11.9 | 53.2 / 0.76 |
| D bootstrap_ms avg | 5.5 | 0.40 | 0.057 | 0.063 |
| D alloc_ms avg / p50 / p99 | 26.1k / 71.5 / 215.9k | 9.8 / 1.1 / 82.4 | 0.91 / 0.82 / 3.9 | 1.14 / 1.06 / 3.2 |
| P / D transfer-failed reqs (profiling) | | 4 / 429 | | 7 / 389 |
| P bootstrap-failed reqs (profiling) | | 265 | | 72 |
| P queue_time_seconds avg / p50 | 294 / 153 | 9.9 / 0.06 | 215 / 105 | 7.8 / 0.07 |

r22 differs from r20 in P bootstrap time (4.6 s vs 53 ms mean in profiling) and bootstrap failures (265 vs 72); cause not established
(r22 adds `--log-requests --log-requests-level 0 --log-requests-format json`, the only cmd difference [FH p0/cmd.txt]).

---

## 6. Open / not established
1. Source of the extra 1 B per latent slot (584 estimate vs 585 page bytes) - read `DeepSeekV4SingleKVPool` layout `page_bytes`.
2. Host-hit tokens (10.8M / 18.1M) vs `load_back_tokens_total` (17k / 28k): which path loads host hits and what the counter counts.
3. `hicache_backup_bytes_total` / `load_back_bytes_total` magnitudes are inconsistent with per-token bytes and the duration histograms.
4. Whether `evicted_tokens_total` includes SWA slots, and whether P SWA-tail pressure (available ~1 %) drops reusable prefixes.
5. Host SWA pages needed per cached prefix (host SWA = 5,674 pages per rank vs 483,459 full pages): whether host SWA capacity bounds the
   number of host-resident reusable prefixes. No host-SWA gauge exists; needs a code read of the SWA host entry + a counter.
6. r22 D `kv_transfer_alloc_ms` warmup tail (mean 26 s) while the prealloc-queue gauge was 0 at every scrape.
7. r23 (P2D2) KV metrics: not yet available (run in warmup when read); capacity numbers above are from its startup log.
