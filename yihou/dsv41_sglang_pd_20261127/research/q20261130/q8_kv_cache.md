# q8: KV cache, SGLang PD vs vLLM PD (DSv4.1-Flash, MI355X): bytes, memory fraction, GPU/CPU capacity, KV metrics by phase

Date 2026-11-30. Scope: PD disaggregation only. Prefill (P) and decode (D) engines are reported separately.
Tags: [FH] = line/file read first-hand (pointer given, mostly via the part files); [2H] = arithmetic or inference (formula shown).
This file merges three parts and adds no new measurement; every number carries the tag and pointer of its part:
- `kvcmp/sglang.md` (cited "SG§n"), `kvcmp/vllm.md` ("VL§n"), `kvcmp/metric_semantics.md` ("MS§n"). Token-hit definitions: `q6_cache_hit.md`.
- SGLang runs (crusoe `/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs`): r22 = `s12-v3120r22-p3log-c768f` (P4D4 c768, `--log-requests`),
  r20 = `s12-v3037r20-p3-c768f` (P4D4 c768, same flags without request logging), r23 = `s14-v3228r23-base-p2d2` (TP2 DP2, startup only).
  Each SGLang engine = TP4 DP4 EP4 + DP attention: 4 DP ranks, 1 GPU each, each rank has its own pools, radix tree and host pool (SG header).
- vLLM ref = `llying_repro/w/logs/pd1p1d-c640-r4-a4w4p-1124T1544` (our repro of llying R4 with his kit on v3-033, 489,954 tok/s/GPU),
  1P1D, P DP2 TP1 + D DP2 TP1, c640. 1 DP rank = 1 GPU (VL header).
- Line-number note: sglang.md cites the "DSV4 pool sizes / bytes_per_full_token" lines as r22 p0:294-295, metric_semantics.md as
  p0:370-371 (same content, different line). Not re-read here; the values agree.

## TL;DR

| item | SGLang P | SGLang D | vLLM P | vLLM D |
|---|---|---|---|---|
| bytes / long-context token (outside window) | 1,632.5 B [2H SG§1.3] (budget 1,673.31 incl. draft reserve [FH log]) | same | 1,456 B [2H VL§1.2] (raw 1,450) | same |
| extra bytes / token inside 128-token window (43 SWA layers) | +25,155 B (585 B/layer) [2H SG§1.4] | same | +22,016 B (512 B/layer) [2H VL§1.2] | same |
| memory knob | `--mem-fraction-static 0.85` of free-before-weights [FH SG§2.1] | 0.85 | `--gpu-memory-utilization 0.95` of total HBM [FH VL§2] | 0.95 |
| KV memory per GPU | 150.23 GiB [FH] | 150.23 GiB | 77.83 GiB [FH] | 82.97 GiB |
| weights per GPU | 83.91 + 2.18 GB draft [FH] | same | "Model loading took 150.82 GiB" [FH] | (179.96 GiB weights+non-torch) |
| GPU full-token capacity per GPU | 82,510,336 [FH] | 92,113,152 [FH] | 57.40M positions [2H] (logged 38,199,294) | 61.19M [2H] (logged 40,722,895) |
| per engine | 330.0M (4 GPUs) [2H] | 368.5M [2H] | 114.8M (2 GPUs) [2H] | 122.4M [2H] |
| CPU / external tier | HiCache 238.58 GB / 123.77M tokens per GPU; 954.3 GB / 495.1M per engine [FH/2H] | none | MoRI UMBP 449 GB / 308.4M tokens per engine (2 GPUs) [FH/2H] | none |
| client concurrency per GPU (whole PD deployment) | 768 / 8 = 96 [2H] | | 640 / 4 = 160 [2H] | |
| P token hit (device + 2nd tier), profiling | r22 0.855 (0.846 + 0.009); r20 0.909 (0.901 + 0.009) [2H SG§5.3] | - | 0.961 (0.824 + 0.137) [2H q6] | - |
| P computed share of prompt | r22 8.9 %; r20 7.9 % [2H] | - | 3.94 % [2H] | - |
| D running per rank, profiling mean (max) | - | r22 60.1 (140); r20 38.4 (82) [FH] | - | 208.6 (282) [FH] |
| D referenced-KV usage mean (max) | - | full 0.312 (0.474) r22 [FH] | - | 0.596 (0.84) [FH] (not same quantity) |
| D KV / slots binding admission? | - | no: prealloc queue 0 at every scrape [FH] | - | no: 0 preemptions, usage <= 0.84 [FH] |

Main differences for throughput (each backed below; no mechanism claimed): vLLM D holds 3.5x (vs r22) / 5.4x (vs r20) more running requests per
rank while neither engine's D is KV-bound; vLLM P recomputes 3.94 % of prompt tokens vs SGLang 7.9-8.9 %, with the gap in the 2nd tier
(UMBP +0.137 vs HiCache +0.009); SGLang host tier is ~a mirror of its device cache (host used ~= device evictable).

---

## 1. Theoretical KV bytes per token

| pool | SGLang (per GPU, DP attention, whole tokens per rank) | vLLM (per GPU, TP1) |
|---|---|---|
| model facts used | 40 target layers + 3 DSpark draft; ratio 0 (SWA only) for 0, 1, draft; ratio 2 for 2-19 (kv_source 2/8/14); ratio 1 for 20-39 (kv_source 20); no c4/c128 layers; window 128; fp8_e4m3 [FH SG§1.1] | same model facts [2H VL§1.1, from model_structure_impl.md]; log attention table shows 40 FLASHMLA_SPARSE + 40 SWA + 4 indexer + 3 compressor layers [FH prefill.log:179-182] |
| compressed KV row | 585 B per latent slot (page 149,760 B / 256) [FH log :363/:371/:397]; configurator estimate 584; extra 1 B not established (SG§1.2) | 512 B plain fp8 rows (`MLAAttentionSpec` head 512, alignment 512) [FH VL§1.2] |
| ratio-2 compressed (layers 2, 8, 14) | 3 x 585/2 = 877.5 B/token [2H] | 3 x 256 = 768 B/token [2H] |
| ratio-1 compressed (layer 20) | 585 B/token [2H] | 512 B/token [2H] |
| indexer (fp4/MXFP4 keys + scale, 68 B row) | ratio 2: 3 x 68/2 = 102; ratio 1: 68 -> 170 B/token [2H SG§1.3] | 108 (padded; raw 102) + 68 = 176 B/token [2H VL§1.2] |
| **long-context total** | **1,632.5 B** [2H]; budgeted 1,673.31 = x41/40 draft reserve = log `bytes_per_full_token` exactly [FH/2H SG§1.3] | **1,456 B** (raw 1,450); block = 186,368 B per 128 tokens [2H VL§1.2-1.3] |
| SWA (in-window only) | 43 layers x 585 = 25,155 B per in-window token [2H SG§1.4]; paged 256 | 43 layers x 512 = 22,016 B [2H VL§1.2]; block 32 |
| in-window token total | 26,787.5 B [2H] | 23,472 B [2H: 1,456 + 22,016] |
| per-request fixed state | ratio-2 open-pair fp32 ring `c2_state_fixed` 0.01 GB P / 0.02 GB D per GPU [FH SG§1.2] | compressor ring 3 layers x 32,768 B, 1 block per request [FH VL§1.2]; in the shared pool it costs a full 186,368-B block ID [2H VL§1.3] |
| measured P->D bytes per transferred token | 186.3 MiB per transfer (r22) vs 112.2k-token mean prompt: 183.2e6 B at 1,632.5 + ~12e6 B ~= 2 SWA pages [2H SG§1.5, not verified field by field] | 1,488.6 B per transferred token ~= 1,456 + SWA tail [2H VL§1.3] |

Ratio: SGLang long-context bytes / vLLM = 1,632.5 / 1,456 = 1.121 [2H]. The difference is the row size (585 vs 512 B per compressed slot
and per SWA layer-token); the indexer bytes are equal before padding (68 B rows on both).

## 2. Memory fraction config

| | SGLang `--mem-fraction-static` | vLLM `--gpu-memory-utilization` |
|---|---|---|
| value (P / D) | 0.85 / 0.85 (P cmd lists 0.85 twice; last wins) [FH SG§2.2] | 0.95 / 0.95 [FH VL§2] |
| what it fractions | the **free memory measured before weight load** (`pre_model_load_memory`): weights + KV may use mfs x pre-load-free; KV = free-after-weights - (1-mfs) x pre-load-free - mm reservation [FH `kv_cache_configurator.py:3002-3071`, SG§2.1] | the **whole device**: requested = ceil(total x gmu); KV = requested - (weights + non-torch + transient peak) - CUDA-graph estimate [FH `gpu_worker.py:828-832`, `utils.py:803-804`, VL§2] |
| reconciliation P | 192.06 - 0.15 x 278.15 - 0.10 = 150.24 ~= 150.23 GiB [2H = log] | 273.59 - 179.72 - 16.04 = 77.83 GiB [2H = log] |
| reconciliation D | 150.23 GiB (same inputs) [FH] | 273.59 - 179.96 - 10.65 = 82.98 ~= 82.97 GiB [2H] |
| what reduces KV on P vs D | fixed SWA bytes subtracted first: P 21.63 GiB (prefix_tails 2048) vs D 6.66 GiB (tails 0) [FH SG§2.3] | P activation peak 16.04 vs D 10.65 GiB (eager 16k-token prefill) [FH VL§2] |
| left free at serve start | P 36.27 GB (no prefill graphs); D 24.09 GB after ~19 GB decode graphs [FH SG§2.1] | not extracted |
| SWA sizing | "cap" mode: per request 1,164 slots x max-running per rank (+2 chunks x 16,384 + 256 on P) + prefix_tails x 384 [FH/2H SG§2.3]; P SWA = 968,448 slots, of which 786,432 (81 %) reserved for 2,048 cached prefix tails [2H] | no separate SWA pool: SWA groups (4 x 11/11/11/10 layers) draw 186,368-B block IDs from the one shared pool [FH/2H VL§1.3] |
| request caps | `--max-running-requests` P 512 (128 per rank), D 1024 (256 per rank) [FH SG§2.2] | `max_num_seqs` default 1024 per rank, `max_num_batched_tokens` 16,384 [FH VL§3.2] |

## 3. GPU total token capacity

Unit caveat: SGLang "full token" = one logical position costing 1,632.5 B plus SWA held separately (SG§3); vLLM raw "position" = 1/128 of a
186,368-B block, while vLLM's logged "GPU KV cache size" = num_blocks / 12,309 x 1,048,576 (blocks one max_model_len request reserves,
8,192 full + 4 x 1,029 SWA admission + 1 ring) [2H VL§3.1, exact to the token]. The raw count is comparable to SGLang's full tokens; the logged
one is not.

| | SGLang P (r22/r20) | SGLang D | vLLM P | vLLM D |
|---|---|---|---|---|
| per GPU (= per DP rank) | 82,510,336 [FH] | 92,113,152 [FH] | 448,413 blocks x 128 = 57.40M [FH/2H] | 478,037 x 128 = 61.19M [FH/2H] |
| logged figure | `max_total_num_tokens` = pool count | same | 38,199,294 (formula) [FH] | 40,722,895 [FH] |
| SWA per GPU | 968,448 slots (+ draft SWA 968,448) [FH] | 297,984 (+ draft) [FH] | inside shared pool | inside shared pool |
| GPUs per engine | 4 | 4 | 2 | 2 |
| per engine | 330.0M [2H] | 368.5M [2H] | 114.8M [2H] | 122.4M [2H] |
| per deployment (P + D) | 698.5M on 8 GPUs [2H] | | 237.2M on 4 GPUs [2H] | |
| request cap per rank | 128 | 256 | 1024 | 1024 |
| SGLang r23 (TP2 DP2) per rank, for shape reference | 35,958,528 [FH] | 47,102,720 [FH] | | |

Per-GPU concurrency and per-request capacity in the reference runs [2H]:

| | SGLang P4D4 c768 (8 GPUs) | vLLM 1P1D c640 (4 GPUs) |
|---|---|---|
| client concurrency per GPU | 96 | 160 |
| per D GPU, if all c sat on D | 192 | 320 |
| D GPU tokens per D-GPU share of c | 92.1M / 192 = 480k | 61.2M / 320 = 191k |
| observed D running per rank (profiling mean) | r22 60.1, r20 38.4 [FH] | 208.6 [FH] |
| observed KV per running D request | `decode_sum_seq_lens` 8.53M / 60.1 = 142k tokens (r22) [2H MS§4] | 0.596 x 478,036 / 208.6 = 1,366 blocks ~= 175k positions incl. SWA/ring blocks [2H VL§1.3] |

Why SGLang has more tokens per GPU (observation from the inputs): weights per GPU 83.91 GB (TP4/EP4 shards) vs vLLM 150.82 GiB (TP1)
[FH], and mfs/gmu semantics differ (§2). SGLang r23 at TP2 (151.71 GB weights) drops to 36-47M per rank [FH], i.e. same order as vLLM's
57-61M raw positions.

### 3.1 What limits D admission (both observed not KV-bound)
- SGLang: prealloc queue 0 at every scrape and every "Decode batch" log line, retracted 0, full usage max 0.47, SWA max 0.53, running max 140
  of 256; requests wait in the transfer queue, mean 98.6 (r22) / 91.8 (r20) per rank [FH SG§3.1]. The transfer queue also contains P queue +
  P compute time, because D allocates at bootstrap (`disaggregation_decode_allocation_policy='early'`) [FH MS§1.2].
- vLLM: 0 preemptions, usage max 0.82-0.84, running max 282 << 1024; D waiting 3.8/rank, 3.06 "deferred" (KV pull in progress) [FH VL§3.2].
  vLLM dispatch is serial (router waits for P before posting D), so vLLM D waiting never contains P time [2H MS§2.2 from vllm_pd_code.md].
- What sets D running in either engine: not established by these metrics (both parts say so).

## 4. CPU / external tier capacity

| | SGLang P (HiCache L2 host) | vLLM P (MoRI UMBP standalone) |
|---|---|---|
| sizing rule | host pages = int(device pages x `--hicache-ratio` 1.5), separately for full pools and SWA pool [FH `hybrid_pool_assembler.py:537-563`, SG§4.1] | fixed `total_bytes=448999981056` (428,199 MiB), page 64 KiB, local eviction high 0.9 / low 0.7 [FH umbp.log, VL§4] |
| scope | one host pool per DP rank (per GPU) | one server shared by both P ranks (2 GPU IPC clients) [FH] |
| what is stored | full pools (c1, c2, indexers) + SWA (43 layers incl. draft) [FH SG§4.1-4.2] | only the prefix-cacheable full group (compressed + indexer); SWA (bounded replay) and ring not stored [FH VL§4] |
| bytes per token | 1,632.5 B full; 25,155 B per SWA slot [2H] | 186,368 B per 128-token object = 1,456 B/token [FH counters / 2H] |
| per GPU | 238.58 GB; 123,765,504 full tokens + 1,452,544 SWA slots [FH log / gauge] | 224.5 GB, 154M tokens if split evenly [2H] |
| per engine | 954.3 GB pinned+mlocked; 495.1M full tokens [2H] | 449 GB; 2,409,211 objects x 128 = 308.4M tokens (292.3M if objects round up to 3 x 64 KiB pages; not established) [2H] |
| vs engine GPU pool | 1.5x (495.1M / 330.0M) [2H] | 2.7x (308.4M / 114.8M) [2H] |
| per node | r20/r22 tags name one node (v3-037 / v3-120); P and D both on `ionic_2` [FH cmd.txt]; same-node placement inferred [2H] -> 954.3 GB host KV on the node (D has none) | 1P1D on v3-033 -> 449 GB on the node [FH] |
| write policy | `write_through`: every inserted node backed up on first hit count (threshold 1) [FH SG§4.3] | store of every computed block (profiling: 47.24M objects stored, 19.6x pool size; evict vs dedup not established) [FH/2H VL§4] |
| L3 storage | none (`hicache_storage_backend None`) [FH] | none (no SSD, no master) [FH] |
| D | no host tier (`enable_hierarchical_cache False`, radix off) [FH SG§4.4] | none [FH VL§4] |
| vLLM native CPU offload | - | not configured (`kv_offloading_size None`) [FH] |

r23 P (TP2 DP2) HiCache: 131.45 GB, 53.94M full tokens per rank [FH/2H SG§4.2].

## 5. KV metrics per phase

Definitions are taken from code (MS§1-2, SG§5.2, VL§5.1). Two facts govern every comparison below [FH MS§0]:
- SGLang `full_token_usage`/`token_usage` and vLLM `kv_cache_usage_perc` both exclude evictable (cached, unreferenced) prefix KV.
- But SGLang reports per pool (full, SWA) and `token_usage` = round(max over pools, 2); vLLM is a block fraction of one pool mixing all groups.

Windows: SGLang r22/r20 profiling 1,240 s; vLLM profiling 3,640 s; warmup 2,445 / 1,872 / 2,191 s [FH]. vLLM has no drain data [FH VL header];
SGLang drain: every gauge 0, no histogram delta [FH SG§5.1], so drain is not compared.

### 5.1 Like-for-like pairs (same definition on both sides), profiling window

| quantity | definition pair | SGLang r22 | SGLang r20 | vLLM ref |
|---|---|---|---|---|
| P token hit, total | `cached_tokens_total{device+host}/prompt_tokens_total` vs `(prefix_cache_hits + external_hits)/prefix_cache_queries` (q6) | 0.855 [2H] | 0.909 [2H] | 0.961 [2H q6] |
| P device-tier hit | `{device}`/prompt vs `prefix_cache_hits/queries` | 0.846 | 0.901 | 0.824 |
| P 2nd-tier hit, share of prompt | `{host}`/prompt vs `external_prefix_cache_hits`/queries | 0.009 | 0.009 | 0.137 |
| P computed share | `prefill_effective_tokens{input}` vs `prompt_tokens_by_source{local_compute}` | 8.9 % [2H MS§4] | 7.9 % [2H: 161.1/(161.1+1,865+18.11)] | 3.94 % [2H] |
| D running per rank (decode batch / running list) | `num_running_reqs` vs `num_requests_running` | 60.1 (max 140) | 38.4 (max 82) | 208.6 (max 282) |
| D retraction / preemption | `num_retracted_reqs` vs `num_preemptions` | 0 | 0 | 0 |
| prompt tokens in window (P, all ranks) | | 1,153.5M | 2,071M | 7,103.1M |

Warmup token hit: SGLang 0.267 (r22) / 0.256 (r20) [2H SG§5.3]; vLLM warmup external hits are recorded at admission and 8.70M + 1.63M UMBP
loads failed in warmup [FH VL§5.2], so a vLLM warmup hit ratio is not meaningful (q6 used profiling only).

### 5.2 Engine-specific values (not comparable; reported in each engine's own semantics)

| quantity | SGLang (r22 / r20, per rank, profiling mean) | vLLM (per rank, profiling mean) | why not comparable |
|---|---|---|---|
| referenced-KV usage, P | full 0.006 / 0.008, SWA 0.018 / 0.020, token_usage 0.019 / 0.020 [FH] | 0.034 / 0.033 (max 0.35) [FH] | per-pool max vs mixed block fraction; vLLM P also counts blocks of finished requests still being pulled by D [FH MS§2.1] |
| referenced-KV usage, D | full 0.312 / 0.281 (max 0.474 / 0.411); SWA 0.302 / 0.229 [FH] | 0.596 / 0.593 (max 0.82-0.84) [FH] | same; D usage on both includes KV reserved for incoming transfers |
| D KV reserved for incoming transfer | `prealloc_full_token_usage` 0.219 / 0.220 = 70 % of used full pool in r22 [FH/2H MS§4] | inside `kv_cache_usage_perc`, not separable [FH MS§2.1] | SGLang reservation spans P queue + compute (early alloc); vLLM only after P finished |
| D requests waiting for KV | transfer queue 98.6 / 91.8; prealloc 0 [FH] | waiting 3.8 (deferred 3.06, kv_fetch in_progress 2.31) [FH] | different spans (bootstrap vs after P) |
| P resident device prefix cache | `kv_evictable_tokens` 65.5M / 72.7M; fill (used+evictable)/capacity 0.80 / 0.89 [FH/2H] | not exported [FH MS§2.1] | SGLang only |
| P free device tokens | `kv_available_tokens` 16.6M / 9.1M [FH] | not exported (cached blocks count as free) | SGLang only |
| P device eviction (4 ranks) | `evicted_tokens_total` 0.30M / 43.5M [FH] | not exported (`kv_block_*` histograms empty) [FH] | SGLang only |
| P SWA pool | available 11.4k / 10.5k, evictable 939k of 968k [FH] | no separate pool | SGLang only |
| P 2nd-tier occupancy | `hicache_host_used_tokens` 65.9M / 75.0M of 123.8M (0.53 / 0.61); max 79.6M / 94.1M [FH/2H] | not exported (umbp.log init lines only) [FH] | SGLang only |
| P 2nd-tier traffic | backup{kv} 92.4M / 148.8M tokens; load_back{kv} 17.2k / 27.6k (units for DSv4 not established) [FH SG§5.3] | store 47.24M objects / 8.80 TB; load 7.59M objects / 1.41 TB = 971.3M tokens = external hits exactly [FH/2H VL§4] | SGLang counter units unresolved |
| P running | 2.23 / 2.81 = last prefill batch size [FH MS§1.2] | 3.4 = running list (chunked prefills) [FH] | batch snapshot vs list length |
| P waiting | queue 79.5 / 85.9, bootstrap 10.5 / 0.20, inflight 1.9 / 2.6 [FH] | 28.5 / 30.3 (capacity 27.4/29.1) [FH] | SGLang splits bootstrap/sending; vLLM has no bootstrap stage |
| `sglang:cache_hit_rate` | 0.426 / 0.688 (last prefill batch ratio) [FH] | - | not a token-level hit (q6) |
| SGLang D `cached_tokens_total` | repeats P's values [FH MS§1.3] | - | summing endpoints double counts |

Warmup (engine-specific): SGLang D holds ~180-190 requests per rank in the transfer queue with preallocated KV (full usage 0.41 = prealloc 0.41,
~203k tokens per request) while running ~1-2 [FH/2H SG§5.4]; vLLM P waiting ~183/rank, P usage peaks 0.94-0.98, 8 UMBP "transfers refused"
warnings from 17:00:05Z [FH VL§5.2].

## Similarities
- Same model layer map: 4 kv-source compressed layers (2/8/14 ratio 2, 20 ratio 1), 68-B MXFP4/fp4 indexer rows, 43 SWA layers incl. 3 DSpark
  draft, window 128, fp8_e4m3 KV [FH SG§1.1, VL§1.1].
- Per-token cost of long context is ~1.5-1.6 kB on both; SWA is the per-request window cost on both [2H].
- Both usage gauges exclude cached-unreferenced prefix KV [FH MS§0]; neither usage gauge measures prefix-cache fill.
- Both put the 2nd tier on P only; D has no prefix cache and no host tier on either [FH].
- Neither D shows KV-capacity, slot or preemption limits in profiling [FH SG§3.1, VL§3.2].
- Both deployments move P->D KV transfer bytes close to the theoretical per-token bytes (SG 1,632.5 + ~2 SWA pages; vLLM 1,488.6 vs 1,456) [2H].

## Differences that matter for throughput
(Observed differences; which of them causes the throughput gap is not established.)
1. D concurrency: vLLM D runs 208.6 requests per rank vs SGLang 60.1 (r22) / 38.4 (r20), with neither KV-bound [FH]. SGLang D's transfer
   queue (~95/rank) holds preallocated KV for requests still queued/computing on P (early allocation), 70 % of used full KV in r22 [FH/2H].
2. P recompute: vLLM computes 3.94 % of prompt tokens, SGLang 7.9-8.9 % [2H]; the gap is in the 2nd tier (+0.137 vs +0.009 of prompt) [2H].
3. 2nd-tier content: SGLang host used ~= device evictable (65.9M vs 65.5M; 75.0M vs 72.7M per rank), so host-only content is ~0.2-2.3M
   tokens per rank [2H SG§5.3]; UMBP is 2.7x its engine's GPU pool vs HiCache 1.5x [2H].
4. Bytes per token: SGLang 1,632.5 vs vLLM 1,456 B (+12 %), from 585 vs 512 B rows [2H].
5. Device capacity per GPU: SGLang 82.5M (P) / 92.1M (D) full tokens vs vLLM 57.4M / 61.2M raw positions [FH/2H], driven by 83.91 GB vs
   150.82 GiB weights per GPU (TP4 vs TP1) and the mfs/gmu definitions [FH].
6. P SWA reservation: SGLang P reserves 21.63 GiB of SWA (81 % of it for 2,048 prefix tails) and the SWA pool is ~99 % held by cached tails
   [FH/2H]; vLLM does not store SWA in the prefix cache (bounded replay) [FH VL§4].
7. Request caps: SGLang 128 (P) / 256 (D) per rank vs vLLM 1024 per rank [FH]; not observed binding on D in either (SGLang max 140 of 256).
8. Deployment density: SGLang c768 on 8 GPUs (96/GPU) vs vLLM c640 on 4 GPUs (160/GPU) [2H].

## Open questions and the measurement that settles each
1. What sets SGLang D running at 38-60/rank while KV/slots are free: per-request D timeline (bootstrap -> transfer-queue entry -> KV arrival ->
   first decode) from D request logs, against P queue/compute times; compare with vLLM serial dispatch.
2. SGLang host-hit tokens (10.8M / 18.1M) vs `load_back_tokens_total` (17k / 28k): trace `materialized_host_hit_len`
   (`schedule_policy.py:1053-1063`) to the H->D copy and its counter; one-request probe with a known host-only prefix (SG§6.2, MS§6.1).
3. SGLang `hicache_backup_bytes_total` / `load_back_bytes_total` units (~256 kB per "token", ~950 GB/s implied): code read of DSv4 host pool
   `op.device_indices` granularity (SG§6.3).
4. Whether SGLang P SWA-tail eviction drops reusable prefixes (device misses while full tokens are free): per-request match length vs
   device-resident full prefix, plus an SWA-tail eviction counter (none in this build) (SG§6.4).
5. Whether host SWA capacity (5,674 pages per rank vs 483,459 full pages) bounds host-resident reusable prefixes: code read of the SWA host
   entry + a counter (SG§6.5).
6. UMBP occupancy/eviction over time and object page rounding (308.4M vs 292.3M tokens): MoRI server stats at DEBUG or a usage endpoint;
   read MoRI `PageBackend` allocation at the image version (VL§6.1-6.2, 6.5).
7. vLLM P resident prefix cache: enable KV-block metrics collector or count hashed free blocks (VL§6.3).
8. Source of SGLang's 585 vs 584 B per slot: read `DeepSeekV4SingleKVPool` layout `page_bytes` (SG§6.1).
9. r22 vs r20 differences (P bootstrap 4.6 s vs 53 ms mean; half the prompt tokens processed): only cmd difference is `--log-requests` [FH];
   an A/B rerun with and without request logging settles whether it is the cause.
10. Conflict between parts: metric_semantics.md §1.1 describes c4/c128 pools "sized from full", sglang.md §1.2 says these are configurator
    values for absent ratios (no host pool, `c4_state=0`). sglang.md's reading has more evidence; settle with the "Memory pool end" byte
    accounting per pool.
11. r23 (P2D2, closest per-GPU shape to vLLM's TP-heavy weights) KV metrics: not yet available; rerun scratch/smx.py on its export when
    profiling ends.
