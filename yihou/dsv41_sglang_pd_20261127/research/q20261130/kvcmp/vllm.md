# KV cache on the vLLM side (llying kit, 1P1D, P DP2 TP1 + D DP2 TP1, c640) — PD only

Date 2026-11-30. Scope: prefill (P) and decode (D) engines of the vLLM PD reference, each looked at separately.
Tags: [FH] = I read the line/file at the pointer; [2H] = arithmetic or inference, formula shown.

Pointers:
- `V/` = vLLM 0.34.0rc1.dev897+g9c1d45c21 as installed in the image, streamed copy at
  `yihou/dsv41_kf_20261120/decode_top4/source/usr/local/lib/python3.12/dist-packages/vllm/`. The log file:line tags match this
  copy (e.g. log `[kv_cache_utils.py:1134] GPU KV cache size`, code `V/v1/core/kv_cache_utils.py:1134`; `[gpu_worker.py:847]`
  `Available KV cache memory` = `V/v1/worker/gpu_worker.py:847-850`).
- `REF/` = crusoe `/shared_nfs/yihou/dsv41_vllm_pd_20261119/llying_repro/w/logs/pd1p1d-c640-r4-a4w4p-1124T1544/`. This is **our
  repro of llying R4 run with his kit** on crsuse2-m2m-v3-033 (489,954 tok/s/GPU; `llying_repro/w/logs/summary.log`, line
  "AgentX c640 rc=0 ... total tok/s/GPU 489,954") — the same run q6 calls "vLLM ref".
- `SMX` = `REF/agentx-c640/result/conc_640/aiperf_artifacts/server_metrics_export.{csv,json}` (aiperf server-metrics export;
  endpoints :31300 = P, :31301 = D, :28700 = infera router; `engine` label = DP rank).
- Phases (SMX json `summary.phase_time_ranges`, ns converted to UTC) [FH]: warmup 16:31:04-17:07:35Z (2,191 s), profiling
  17:07:35-18:08:15Z (3,640 s). No drain window: server metrics stop at the profiling end, and the engine logs end at 18:07:58 (P)
  / 18:08:25 (D) with 0 running on D [FH logphase below]. **Drain: not established** (no data).
- My helper scripts and raw outputs: `kvcmp/scratch/{smx_phase.py,smx_phase.out,logphase.py,logphase.out,ref_metrics_kv.csv}`.

## 0. TL;DR (per DP rank unless stated)

| item | P (prefill) | D (decode) | evidence |
|---|---|---|---|
| `--gpu-memory-utilization` | 0.95 | 0.95 | REF/prefill.cmd, decode.cmd [FH] |
| requested = ceil(total x gmu) | 273.59 GiB of 287.98 | 273.59 GiB | prefill.log:465, decode.log:946 [FH] |
| weights + non-torch | 179.72 GiB | 179.96 GiB | same lines [FH] |
| peak activation (incl. CUDA-graph estimate) | 16.04 GiB | 10.65 GiB | same [FH] |
| **KV memory** | **77.83 GiB** | **82.97 GiB** | prefill.log:371, decode.log:809 [FH] |
| KV blocks (`num_gpu_blocks`) | **448,413** | **478,037** | SMX `vllm:cache_config_info num_gpu_blocks` [FH] |
| bytes per block (all KV groups alias one block) | 186,368 B | 186,368 B | [2H] §1.3; 77.83 GiB / 448,413 = 186,368 B |
| block = 128 token positions of the compressed/indexer group | 57.40M positions | 61.19M positions | [2H] blocks x 128 |
| logged "GPU KV cache size" | 38,199,294 tokens | 40,722,895 tokens | prefill.log:343, decode.log:811 [FH] |
| what the logged size means | num_blocks / (blocks one 1M-token request reserves = 12,309) x 1,048,576 | same | [2H] §3.1, exact to the token |
| theoretical bytes/token, prefix-cacheable state | 1,456 B (1,280 compressed KV + 176 indexer, padded) | same | [2H] §1 |
| SWA (43 layers incl. 3 DSpark) | bounded per request (window 128), 4 blocks-groups x ~5-6 blocks | same | §1.2 |
| max_num_seqs | 1024 (default) | 1024 (default) | V/engine/arg_utils.py:3016-3024 [FH]; not set in cmd |
| max_num_batched_tokens | 16384 | 16384 | cmd [FH] |
| prefix caching on GPU | on | off (`--no-enable-prefix-caching`) | SMX cache_config_info [FH] |
| CPU tier | MoRI UMBP standalone server, 449 GB DRAM (428,199 MiB), shared by both P ranks; stores only the compressed+indexer block (186,368 B / 128 tokens) | none | REF/umbp.log, SMX [FH] |
| UMBP token capacity | 2.41M blocks = **308M tokens** total (154M per P rank share); 292M if objects round up to 64 KiB pages | — | [2H] §4 |
| vLLM native CPU offload | not configured (`kv_offloading_size None`, `num_cpu_blocks None`) | same | SMX [FH] |
| profiling `kv_cache_usage_perc` mean (p50/p90/max) | 0.034 (0.028/0.066/0.35) | 0.596 (0.650/0.725/0.82) | SMX [FH] |
| profiling running mean (p50/max) | 3.4 (3/16) | 208.6 (225/282) | SMX [FH] |
| profiling waiting mean | 28.5 / 30.3 (capacity 27.4/29.1, deferred 1.1) | 3.8 (capacity 0.73, deferred 3.06) | SMX [FH] |

Key reading (observations only):
- vLLM's logged "GPU KV cache size" is a formula, not a pool count: it divides the block pool by the blocks one request of
  max_model_len (1,048,576) would reserve, and that reserve includes 4 x 1,029 sliding-window blocks for 32,768 in-flight tokens.
  The raw pool holds 57.4M (P) / 61.2M (D) token positions of compressed+indexer KV, 1.50x the logged number [2H].
- On P the gauge `kv_cache_usage_perc` counts only blocks referenced by live requests; cached-but-unreferenced prefix blocks are on
  the free queue and are not counted (V/v1/core/block_pool.py:912-923, 824-830). So P's 3.4% says nothing about how full the GPU
  prefix cache is.
- D in the profiling window: 208.6 running/rank, KV usage 0.60, no preemptions; D waiting is mostly "deferred" (KV transfer). Nothing
  in these metrics shows max_num_seqs (1024) or KV (max 0.82-0.84) binding on D [FH values; "not binding" is 2H].

---

## 1. Theoretical KV bytes per token (code -> log)

### 1.1 Layers and caches (from the model's attention-layer table in the log)
`REF/prefill.log:179-182` (same on decode.log:181-184) [FH]:
```
attention | 40 | ROCM_FLASHMLA_SPARSE_DSV41 [kv_cache=fp8_e4m3] | language_model.model.layers.[0-39].attn
attention | 40 | DEEPSEEK_SPARSE_SWA                            | language_model.model.layers.[0-39].attn.swa_cache_layer
attention |  4 | DEEPSEEK_V41_ROCM_MXFP4_INDEXER                | language_model.model.layers.[2-20 (4)].attn.indexer.k_cache
attention |  3 | CompressorBackend                              | language_model.model.layers.[2, 8, 14].attn.compressor.state_cache
```
plus the DSpark draft: `model.layers.[0-2].attn` x3 and `.swa_cache_layer` x3 (prefill.log:212-213) [FH].
Model facts (from `research/model_structure_impl.md` §1, which read the checkpoint config.json) [2H for me]: compress_ratios 0 for
layers 0, 1 and draft 40-42, 2 for 2-19, 1 for 20-39; kv_source_layer_ids [2, 8, 14, 20]; index head 128; window 128; head_dim 512.
Only kv-source layers own a compressed cache (`V/models/deepseek_v41/attention.py:1290-1299`: "Only kv-source layers own a
compressed-KV cache; consumers read the source's cache") [FH].

### 1.2 Per-cache spec (code)
| cache | spec (code) | bytes | per token |
|---|---|---|---|
| compressed KV, layers 2/8/14 (ratio 2) | `MLAAttentionSpec(block_size=128, head_size=512, dtype=fp8_e4m3, tokens_per_state=2, alignment=512)` `V/models/deepseek_v41/attention.py:1301-1321`; state = (512 + head_size_v 0) x 1 B `V/v1/kv_cache_interface.py:494-498, 531`; plain rows because fp8_e4m3 is not a `_ds_mla` layout (`attention.py:243-259`) [FH] | page 64 states x 512 = 32,768 B per layer | 256 B x 3 = 768 B |
| compressed KV, layer 20 (ratio 1) | same, tokens_per_state=1 | 65,536 B | 512 B |
| indexer K, layers 2/8/14 | `DeepseekV4IndexerCache.get_kv_cache_config` `attention.py:1365-1404`; row = 128/2 + 128/32 = 68 B (`attention.py:185-193`, MXFP4) [FH]; page 64 x 68 = 4,352 rounded to 512 -> 4,608 B (`kv_cache_interface.py:533-538`) [2H] | 4,608 B per layer | 36 B x 3 = 108 B (raw 34 x 3 = 102) |
| indexer K, layer 20 | 128 x 68 = 8,704 B (already a 512 multiple) | 8,704 B | 68 B |
| **prefix-cacheable sum** | one block of the full-attention group | **186,368 B / 128 tok** | **1,456 B/token** (raw 1,450) [2H] |
| SWA, 40 target + 3 draft layers | `DeepseekV4SWACache` block_size 32, head 512, fp8_e4m3 plain rows (`V/v1/attention/backends/mla/sparse_swa.py:120-148`; `attention.py:649-668`), `SlidingWindowManager(sliding_window=128, bounded_replay=True)` [FH] | 32 x 512 = 16,384 B per layer per 32 tokens | 512 B x 43 = 22,016 B per token **inside the window only** |
| compressor state, layers 2/8/14 | `CompressorStateCache` fp32, state_dim 2x512, block = max(8, pow2 >= 5+2) = 8 rows, `CircularBufferManager` (1 block per request) `V/models/deepseek_v41/compressor.py:236-271, 338-345` [FH] | 8 x 4,096 = 32,768 B per layer | per request, not per token |

So per token of context the vLLM DSv4.1 KV is **1,456 B** (all of it prefix-cacheable and transferable), plus a per-request
constant: SWA window (43 layers x ~128-160 tokens) and the compressor ring [2H].

### 1.3 How the groups pack into blocks (code + log)
- Log: `kv cache group sizes (32, 32, 32, 32, 128, 8)`, `kv lcm block sizes 128` (prefill.log:344-345; decode.log:812-813) [FH];
  code `V/v1/core/kv_cache_utils.py:848-851`.
- Layout BLHNC (block-outermost) [FH SMX `kv_cache_layout BLHNC`, prefill.log:202]. With block-outermost layout and mixed page sizes
  `_get_packed_kv_cache_groups` (`V/v1/core/kv_cache_planning.py:861-982`) buckets layers by manager; the full-attention bucket
  (4 compressed + 4 indexer) has unequal counts per page size, so no repeat pattern; the widest group is it, 186,368 B
  (`anchor_bytes`, :943-954). SWA is a "state bucket" and is split to fit the anchor: 186,368 // 16,384 = 11 layers per group ->
  cdiv(43, 11) = 4 SWA groups (11/11/11/10 layers) (:957-981). The compressor ring (3 x 32,768 = 98,304 B) fits in one group.
  This reproduces the 6 logged groups (4 x 32, 128, 8) [2H, from code + log].
- `bytes_per_block` = largest group page = 186,368 B (`kv_cache_planning.py:542-559`); `num_blocks = available_memory //
  bytes_per_block` (:635). Check: 77.83 GiB / 186,368 = 448,410 vs logged 448,413 (rounding of "77.83") [2H]; D 82.97 GiB ->
  478,024 vs 478,037 [2H]. All groups draw block IDs from **one shared pool** and alias the same bytes
  (`kv_cache_interface.py` KVCacheTensor doc; `kv_cache_utils.py:1062-1087` "all device groups draw those block ids from one shared
  pool") [FH]. So one SWA block (32 tokens x 11 layers) or one ring block costs a full 186,368-B block ID.
- Per request at context L (steady decode) [2H]: cdiv(L,128) full blocks + 4 SWA groups x (cdiv(127 + in-flight, 32) + 1) + 1 ring.
  At L = 167k (decode p50 ctx, vllm_pd_code.md §1.4): 1,305 + ~24 + 1 ≈ 1,330 blocks ≈ 248 MB; SWA+ring ≈ 1.9% of it.
  Check against D: usage 0.596 x 478,036 = 284.9k blocks / 208.6 running = 1,366 blocks/request [2H] — consistent.
- Bytes actually moved P->D (profiling): P `mooncake_bytes_transferred` sum 5.511e12 + 5.063e12 B (SMX) / D external (p2p) hits
  3,566,625,434 + 3,536,477,540 tokens = **1,488.6 B per transferred token** [2H] ≈ 1,456 + SWA tail (~3.5 MB / ~126k tok ≈ 28 B).

---

## 2. gpu-memory-utilization: what it fractions

- Both legs `--gpu-memory-utilization 0.95` [FH cmd]. `requested_memory = ceil(total_memory x gmu)` (`V/v1/worker/utils.py:803-804`)
  = 0.95 x 287.98 = 273.59 GiB [FH log].
- `available_kv_cache_memory_bytes = requested - non_kv_cache_memory - cudagraph_memory_estimate` (`V/v1/worker/gpu_worker.py:828-832`)
  where non_kv = weights+non-torch + transient peak, and the logged "peak activation" = transient + graph estimate (:823-826).
  P: 273.59 - 179.72 - 16.04 = 77.83 GiB [2H = log]; D: 273.59 - 179.96 - 10.65 = 82.98 ≈ 82.97 GiB [2H].
- So GMU is a fraction of the **whole device** (not of free memory), and KV gets the remainder after weights (incl. MoE etc.,
  "Model loading took 150.82 GiB", prefill.log:200), activations and graphs. P gets 5.1 GiB less KV than D because its eager 16k-token
  prefill activation peak is larger (16.04 vs 10.65 GiB) [FH values].
- The startup line "Replace ... `--kv-cache-memory=73591597364` (68.54 GiB) to fit into requested memory" (prefill.log:465) subtracts
  the actual graph memory on top of a peak that already contains the graph estimate (`gpu_worker.py:1191-1206` adds
  `cuda_graph_memory_bytes` to `peak_activation_memory`) [FH code]; it is not the KV in use (77.83 GiB, same line).
- KV is in GEM buffer objects (`LD_PRELOAD=libhip_gem_alloc.so`, cmd; summary.log smoke "KV cache in GEM BOs") [FH].
- Host memory outside KV: Engram table 94.42 GiB pinned host, shared across DP replicas via /dev/shm (prefill.log:89-90) [FH].

## 3. GPU token capacity, max-num-seqs, D admission

### 3.1 What "GPU KV cache size: N tokens" is
- `get_kv_cache_capacity` = `int(max_concurrency x max_model_len)` (`V/v1/core/kv_cache_utils.py:1107-1115`), max_concurrency =
  `num_blocks / sum_g max_allocated_blocks_per_request(g)` (:1062-1087) [FH].
- Per group at max_model_len 1,048,576 [FH code, 2H numbers]: full-attention cdiv(1,048,576, 128) = 8,192
  (`single_type_kv_cache_manager.py:116-137`); each SWA group `max_admission_blocks` = cdiv(127 + extra 0 + max_in_flight_tokens, 32) + 1
  (:1140-1167) with max_in_flight_tokens = 2 concurrent batches x 16,384 (`V/config/vllm.py:650-666`, async scheduling on:
  prefill.log:27 / decode.log:28 "when using async scheduling") -> 1,029; ring 1 (:1649-1658). Sum = 8,192 + 4 x 1,029 + 1 = 12,309.
- 448,413 / 12,309 x 1,048,576 = 38,199,294.x -> logged 38,199,294; 478,037 / 12,309 x 1,048,576 = 40,722,895.x -> logged 40,722,895;
  max_concurrency 36.4297 / 38.8364 = SMX `kv_cache_max_concurrency` [2H, exact match].
- Therefore the logged size understates the raw pool by 12,309/8,192 = 1.50x; raw = 57.40M (P) / 61.19M (D) positions per rank
  (x2 ranks per engine: P 114.8M, D 122.4M) [2H]. For requests near 100-170k tokens the per-request SWA/ring cost is ~25 blocks.

### 3.2 Request limits
- `max_num_seqs` unset -> 1024 per DP rank on >=160 GiB devices (`V/engine/arg_utils.py:3016-3024`) [FH]; `max_num_batched_tokens`
  16,384 on both legs (cmd; prefill.log:25 "Chunked prefill is enabled with max_num_batched_tokens=16384") [FH].
- D graphs: `FULL_DECODE_ONLY`, `--max-cudagraph-capture-size 1728` (= 288 req x 6 tokens) [FH cmd]. D `--prefill-schedule-interval 2`.
- Observed D (profiling, SMX): running max 281/282, p90 254/253; KV usage max 0.820/0.836; `num_preemptions` 0 on all engines;
  waiting 3.8/rank of which `capacity` 0.73 and `deferred` 3.06 [FH]. D `num_requests_kv_fetch_by_stage`: in_progress 2.31,
  completed_waiting 0.75/0.72, waiting_to_start 0.73 [FH].
- What limits D admission: not established as a single cause. From the numbers: not max_num_seqs (282 << 1024), not KV (no preemption,
  usage <= 0.84); the D queue is short and mostly requests whose KV pull is in progress [2H]. D running is set by what arrives from
  P (P waiting 28-30/rank on token budget; P steps p50 16,384 tokens, summary.log analysis line) [FH numbers].
- P (profiling): running 3.4/rank (max 16), waiting by reason capacity 27.4/29.1 (= token budget / admission, not KV: usage 0.034) [FH].

## 4. CPU tier

| item | value | evidence |
|---|---|---|
| who | P only. P `kv_transfer_config` = MultiConnector[Mooncake producer, UMBPStoreConnector kv_both, mode standalone]; D has only Mooncake consumer | REF/prefill.cmd, decode.cmd [FH] |
| server | MoRI `umbp_standalone_server`, embedded DRAM backend, no master, no SSD | REF/umbp.log:1-12 [FH]; launch via kit common.sh (q1_umbp.md §a5) |
| size | `total_bytes=448999981056` (428,199 MiB), page 64 KiB, hugepages false; local eviction ON, high 0.9 low 0.7 | umbp.log lines "PageBackend Init", "DistributedClient initialized", "local eviction ON tier=2 high=0.9 low=0.7" [FH] |
| per-GPU share | one pool for both P ranks (2 GPU IPC clients, device 0 and 1); 224.5 GB per P GPU if split evenly | umbp.log "registered GPU IPC client_id=umbp-521-0 ... device=0", "umbp-522-0 ... device=1" [FH]; split [2H] |
| what is stored | only prefix-cacheable groups: `prefix_cacheable_group_ids` (`V/v1/kv_cache_interface.py:898-905`) = the full-attention group; SWA under bounded replay is not prefix-cacheable (`single_type_kv_cache_manager.py:1123-1125`), ring not (:1645-1646) [FH]. Keys are (block_hash, group_id) (`umbp/scheduler.py:79-93`) [FH] | |
| granularity | 1 object = 1 vLLM block of the full group = 128 tokens = **186,368 B**: profiling bytes/objects = 4,556,082,212,864 / 24,446,698 = 186,368.0 exactly (store), 775,127,062,528 / 4,159,121 = 186,368.0 (load), same on engine 1 | SMX umbp counters [FH], division [2H] |
| token capacity | 448,999,981,056 / 186,368 = 2,409,211 objects x 128 = **308.4M tokens**; if each object occupies whole 64 KiB pages (3 pages = 196,608 B) 292.3M; at the 0.9 high watermark 0.9x | [2H]; page rounding of objects **not established** (MoRI source not read) |
| vs GPU | P GPU raw 57.4M positions/rank (114.8M per engine); UMBP 308M ≈ 2.7x the P engine's GPU pool | [2H] |
| vLLM native CPU offload | `kv_offloading_size None`, `num_cpu_blocks None`, `simple_cpu_offload_num_blocks None` on P and D | SMX cache_config_info [FH] |
| traffic (profiling, both P ranks) | store 47.24M objects, 8.80 TB (2.42 GB/s); load 7.59M objects, 1.41 TB; failed 0 | SMX [FH]; rates [2H] |
| loads = external hits | 4,159,121 + 3,429,253 = 7,588,374 objects x 128 = 971,311,872 tokens = `external_prefix_cache_hits` P sum exactly | [2H] |
| occupancy over time | **not established**: umbp.log has only init lines; no occupancy metric exported. Profiling store volume is 19.6x the pool, so it either evicts or deduplicates; which is not established | — |

## 5. KV metrics by phase (definitions from code first)

### 5.1 Definitions (V/ line numbers)
| metric | definition | pointer |
|---|---|---|
| `vllm:kv_cache_usage_perc` (gauge, per engine) | `1 - free_blocks / (num_gpu_blocks - 1)`. Freed blocks with a hash go back on the free queue (evictable LRU), so **cached-but-unreferenced prefix blocks count as free**; usage = blocks referenced by running/holding requests | set `V/v1/metrics/loggers.py:1182`; `scheduler.py:3439`; `kv_cache_manager.py:228-235`; `block_pool.py:912-923`, free path :824-830 [FH] |
| `vllm:num_requests_running` | `len(self.running)` | loggers.py:1164-1166; scheduler.py:3053-3059, 3434 [FH] |
| `vllm:num_requests_waiting` | `len(waiting) + len(kv_holding_waiting) + len(async_kv_waiting)` (capacity + deferred) | loggers.py:1167-1171; scheduler.py:3053-3059, 3431-3436 [FH] |
| `..._waiting_by_reason{capacity,deferred}` | deferred = `len(deferred_waiting)`: requests skipped this step for transient constraints (KV transfer/load pending, blocked status); capacity = the rest | loggers.py:560-580, 1172-1177; scheduler.py:1056-1066, 2783-2785 [FH] |
| `vllm:num_requests_kv_fetch_by_stage{waiting_to_start,in_progress,completed_waiting}` | waiting requests with an async KV load by stage (P: UMBP loads; D: Mooncake pulls) | loggers.py:583-604, 1178-1181; stats.py:213-221; scheduler.py:3571-3579 [FH] |
| `vllm:prefix_cache_queries/hits` | per request at admission: queries += prompt tokens, hits += GPU-local computed tokens | loggers.py:675-693, 1184-1189; kv_cache_manager.py:276-285; stats.py:138-155 [FH]; same as q6 §1.3 |
| `vllm:external_prefix_cache_queries/hits` | queries = residual after GPU hit, hits = connector tokens (P: UMBP; D: p2p) | loggers.py:699-721, 1196-1202; scheduler.py:1551, 3282 [FH]; q6 §1.3 |
| `vllm:prompt_tokens_by_source{local_compute,local_cache_hit,external_kv_transfer}`, `prompt_tokens_cached(_by_source)` | per finished prefill: computed + local hit + external = total | loggers.py:1276-1283; stats.py:445-486 [FH] |
| `vllm:request_prefill_kv_computed_tokens` | histogram of new KV tokens computed in prefill (excl. cached) | loggers.py:1035-1043 [FH] |
| `vllm:umbp_transfer_{submitted,completed,failed,bytes}` | UMBP objects (blocks) per operation load/store; bytes of completed ranges | umbp/stats.py:93-127; umbp/worker.py:143-166, 278-287 [FH] |
| `vllm:mooncake_xfer_time_seconds`, `_bytes_transferred` | one sample per Mooncake WRITE submission (may batch several requests' blocks) | mooncake/stats.py:204-222; mooncake_connector.py:2309-2328 [FH] |
| `vllm:kv_block_{lifetime,idle_before_evict,reuse_gap}_seconds` | exported with count 0 in this run (collector off) | SMX [FH] |
| Rust frontend 10-s log "GPU KV cache used / Prefix cache hit rate / External prefix cache hit rate" | emitted by `vllm-rs` `log_stats.rs:314`; source not available to me, definition **not established**; its Running = sum of both DP ranks (D 416.8 ≈ 208.6 + 208.1) | REF/*.log [FH] |

Note: `VLLM_USE_RUST_FRONTEND=1`. The /metrics names and help strings in SMX are the Python ones above (e.g. "KV-cache usage. 1 means
100 percent usage."); whether the Rust frontend proxies or re-implements them was not checked.

### 5.2 Values per phase (SMX `warmup_metrics` vs `metrics`(profiling); gauges = mean over aiperf scrapes, ~333 ms)
P = :31300, D = :31301, "e0/e1" = DP ranks. [FH: kvcmp/scratch/smx_phase.out, ref_metrics_kv.csv]

| metric | P warmup e0/e1 | P profiling e0/e1 | D warmup e0/e1 | D profiling e0/e1 |
|---|---|---|---|---|
| kv_cache_usage_perc mean (p90 / max) | 0.082 / 0.114 (0.20-0.25 / 0.94-0.98) | 0.034 / 0.033 (0.066 / 0.35) | 0.003 / 0.002 | 0.596 / 0.593 (0.725 / 0.82-0.84) |
| num_requests_running mean (max) | 1.7 / 1.5 (17) | 3.4 / 3.3 (16) | 0.1 / 0.1 | 208.6 / 208.1 (282) |
| num_requests_waiting mean | 182.4 / 184.6 | 28.5 / 30.3 | 0.8 / 0.6 | 3.8 / 3.8 |
| waiting capacity / deferred | 167.5/158.1 ; 14.9/26.5 | 27.4/29.1 ; 1.1/1.1 | ~0 ; 0.76/0.65 | 0.73/0.73 ; 3.06/3.03 |
| kv_fetch in_progress / completed_waiting / waiting_to_start | 2.7/1.7 ; 12.2/24.7 ; 0.01/0.16 | 0.58/0.49 ; 0.52/0.64 ; 0 | 0.74/0.63 ; 0.02 ; 0.002 | 2.31/2.31 ; 0.75/0.72 ; 0.73/0.73 |
| prefix_cache hits / queries | 361.4M/1,797.2M ; 315.1M/842.3M | 3,033.0M/3,703.2M ; 2,818.9M/3,399.9M | 0 | 0 (prefix caching off) |
| external hits / queries | 1,312.2M/1,435.8M ; 429.8M/527.2M | 532.4M/670.1M ; 438.9M/581.0M | 699.8M/699.8M ; 556.1M/556.1M (p2p) | 3,566.6M/3,566.7M ; 3,536.5M/3,536.5M (p2p) |
| prompt_tokens_by_source compute / local hit / external | 94.1M/333.7M/198.4M ; 93.6M/314.8M/221.3M | 137.8M/3,033.0M/532.4M ; 142.1M/2,818.9M/438.9M | — | 28.3k/0/3,566.6M ; 27.9k/0/3,536.5M |
| umbp load submitted / completed / failed (objects) | 10.25M/1.55M/8.70M ; 3.36M/1.73M/1.63M | 4.16M/4.16M/0 ; 3.43M/3.43M/0 | — | — |
| umbp store submitted / completed / failed | 3.51M/3.13M/0.38M ; 3.14M/3.12M/0.02M | 24.45M/24.45M/0 ; 22.80M/22.80M/0 | — | — |
| mooncake xfer count, mean s, mean bytes | 2,408/2,337 ; 0.038/0.033 s ; 385/398 MB | 12,765/12,251 ; 0.027/0.027 s ; 432/413 MB | — | — |
| num_preemptions | 0 | 0 | 0 | 0 |

Derived (profiling) [2H from the table]:
- P token hit: GPU 0.824, UMBP +0.137, total 0.961 — **already established in q6 §2** (same counters); UMBP hit of the residual 0.776.
- P computed prompt share: (137.8 + 142.1)M / 7,103.1M = 3.9% (= q6 miss fraction).
- D: local_compute 1 token per request (28,329 / 27,912 requests), everything else pulled from P (bounded replay N-1 pull,
  vllm_pd_code.md §1.3).
- Warmup is not steady state: P waiting ~183/rank, KV usage peaks 0.94-0.98, and UMBP loads failed 8.70M + 1.63M objects. The
  prefill.log shows 8 `UMBP standalone transfers are refused while 4 timed-out transfer(s) are still blocked in MORI` warnings from
  17:00:05Z (inside warmup) [FH logphase.out]. Warmup external "hits" (1,312.2M on e0) exceed that rank's prompt-token external
  source (198.4M); hits are recorded at admission and loads then failed (`kv_load_failure_policy: recompute`, prefill.cmd) — the
  causal link is my reading, **not verified** per request.

Engine-log 10-s lines by phase (Rust frontend, both DP ranks summed; definition not established, see 5.1) [FH logphase.out]:
| phase | P prompt tok/s mean | P running / waiting | P KV used % mean (max) | D gen tok/s mean | D running / waiting | D KV used % mean (max) |
|---|---|---|---|---|---|---|
| warmup (215/211 lines) | 87,134 | 3.1 / 364.5 | 8.1 (95.4) | 3.3 | 0.2 / 1.4 | 0.2 (11.1) |
| profiling (363/364 lines) | 77,193 | 6.8 / 59.4 | 3.3 (13.2) | 14,919 | 416.8 / 7.6 | 59.5 (76.6) |
| drain | no P lines after 18:07:58 | — | — | 2 lines, 0 running | — | — |

Router (infera :28700, profiling) [FH SMX]: `infera_engine_kv_cache_usage` decode 0.5945, prefill 0.0338 (engine-reported, same
quantity as above); `infera_prefix_cache_blocks_hit/blocks` prefill 45,649,983 / 55,465,078 = 0.823 (q6 §1.3, index not traced).

## 6. Open (not established) and the measurement that settles each
1. UMBP occupancy and eviction over time: MoRI server-side stats (UMBP log at DEBUG or a usage endpoint) or a periodic client
   `ExistKey` sample; needed to say whether the 449 GB tier was full in the profiling window.
2. Whether a UMBP object occupies ceil(186,368 / 64 KiB) = 3 pages (-> 292M tokens) or packs (-> 308M): read MoRI `PageBackend`
   allocation code at the image's MoRI version.
3. GPU prefix-cache content on P (cached, ref_cnt 0 blocks): not exported (kv_block_* histograms empty); enable the KV metrics
   collector or count `block_hash != None` free blocks.
4. Rust frontend log-line definitions (`vllm-rs log_stats.rs`): need the vllm-rs source at the image commit.
5. Store dedup: 47.2M stored objects vs ~2.41M capacity; whether the server skips existing keys is not known (MoRI source).
6. Drain-phase behaviour: no data in this run (metrics stop at profiling end, engines torn down at ~18:08-18:11).
