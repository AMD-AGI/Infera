# Capacity angle 2: prefill-side and cache-tier capacity remedies in the KB vs our SGLang PD stack (DSv4.1-Flash, MI355X)

Date 2026-11-30. Scope: PD-disaggregated serving only, AgentX-style long multi-turn agentic workload, throughput goal.
Angle: prefill device KV, HiCache host tier (size, write policy, IO/layout, eviction), L3 storage backends, SWA tail retention
for hybrid-SWA models, prefix-affinity routing, prefix reuse across DP ranks. UMBP excluded (user).
Tags: [FH] = read in a KB file / code / our file (path given); [2H] = second-hand inside the KB (teammate run) or my inference.
Every KB number below is GLM-5.2 or Muse on MI355X unless stated; they are priors, not predictions for DSv4.1.

## Sources
- KB = `/home/yihou/.cache/infera-agent-sys/knowledge/yihou/draft/handoffs/` (synced 2026-11-30 via astk). Handoffs read:
  `pdx-hicache`, `pdx-hicache-evict-headroom`, `pdx-prefill-kv-capacity`, `pdx-router`, `pdx-router-r2-decode-demand`,
  `pdx-context-resend-decode-radix`, `pdx-prefill-complete-policy`, `pdx-storage-host-limits`, grep of `pdx-offloaderv2`,
  `pdx-shape-pd-ratio-instances`, `pdx-prefill-spf`, `pdx-prefill-pp4-tp1`, `pdx-case-teammate-campaigns`, `pdx-decode-admission-policy`.
  Task `tasks/pd_agentx_tuning` (handbook copy).
- Handbook = `~/.claude/skills/pd-agentx-tuning/` : `references/levers-catalog.md` §2, §3.3-3.5; `references/knowledge-map.md` §2.15;
  `handoffs/muse-fooww-prefix-reuse/` (README, items/command, items/watchout, items/env/environment.md).
- Our stack: `scripts/go_p2d2r.sh`, `scripts/s3_pd_lib3.sh`, `scripts/s3_pd_p2d2r.sh`, `mission.md`, `research/q20261130/q8_kv_cache.md`,
  `research/q20261130/kvcmp/sglang.md`, `dsv41_sglang_pd_20261127.packup_20261129/README.md`, `research/vllm_pd_code.md` (router G5),
  image source `debug/sgl6be/python/sglang/srt` (commit 6be0d75). All paths below relative to `yihou/dsv41_sglang_pd_20261127/` unless absolute.
- KB searches with no hit for this angle: radix eviction policy (lru/lfu/priority), 3FS / hf3fs / file storage backend, L3 prefetch policy,
  `layer_first` host layout for the prefill tier, sglang-router `cache_aware` thresholds, sglang-router `consistent_hashing`. The KB does
  not document these; they are not listed as KB remedies.

## Our stack, what is already in place (this angle)
| item | value | evidence |
|---|---|---|
| P HiCache | `--enable-hierarchical-cache --hicache-ratio 1.5` (user-mandatory) | [FH] `scripts/go_p2d2r.sh:19` |
| write policy / IO / layout / L3 | `write_through`, `kernel`, `page_first`, storage backend None, `radix_eviction_policy lru` | [FH] `research/q20261130/kvcmp/sglang.md:143-144,244-247` |
| host pool per DP rank | P4: 238.58 GB, 123.77M full tokens + 1,452,544 SWA slots; P2D2 r23 (TP2 DP2): 131.45 GB, 53.94M full tokens | [FH] `q8_kv_cache.md:119,128` |
| P mem fraction | 0.85 (GEM allocator) | [FH] `scripts/go_p2d2r.sh:36` |
| P SWA tails | `--swa-prefix-tails 2048`; P SWA 968,448 slots = 21.63 GiB, 81 % reserved for tails, ~99 % held by cached tails | [FH] `go_p2d2r.sh:36`; [FH/2H] `q8_kv_cache.md:68,196` |
| D | `--swa-prefix-tails 0`, radix off, no host tier | [FH] `go_p2d2r.sh:37`; `q8_kv_cache.md:125` |
| bounded replay | decoder only, both roles (`PD_BOUNDED_REPLAY=1` -> `--enable-decoder-swa-bounded-replay`) | [FH] `go_p2d2r.sh:34`, `s3_pd_lib3.sh:176` |
| P scheduling | `--schedule-policy shortest-prefill-first`, `--max-running-requests 512` | [FH] `s3_pd_p2d2r.sh:21`, `go_p2d2r.sh:35` |
| router | sglang-router PD: `--prefill-policy cache_aware --decode-policy round_robin --dp-aware`, `FORCE_QUERY_PREFILL_DP_RANK=1` | [FH] `s3_pd_lib3.sh:220,94-103` |
| session key | client sends `X-SMG-Routing-Key` (`AIPERF_HTTP_X_SMG_ROUTING_KEY_FROM_CORRELATION_ID=true`), but `cache_aware` does not read it (only `manual`/`consistent_hashing` do); `cache_aware` = approximate text tree with min-load fallback (abs 64 / rel 1.5) | [FH] `s3_pd_lib3.sh:250`; [FH as recorded] `research/vllm_pd_code.md:62,143` |
| measured | P token hit 0.855-0.909 (device 0.846-0.901 + host 0.009); vLLM 0.961 (UMBP +0.137); host used ~= device evictable (host mostly a mirror) | [FH/2H] `q8_kv_cache.md:28,36,191`; packup README finding 3 |

## Remedies documented in the KB (this angle)

Format per item: what / exact flag / where used / measured effect (source) / caveats / OUR STATUS (evidence).

### A. Host tier (HiCache L2)

A1. Turn the prefill host tier on.
- Flag: `--enable-hierarchical-cache` on P only (decode HiCache rejected with MTP in that launcher).
- Used on: GLM-5.2 SGLang v0.5.19-0.5.22, MI355X, all PD shapes.
- Effect: on vs off P8D8 C80 1200 s 15,519 -> 16,891 tok/s/GPU, TTFT p90 -25.9 % (unaligned single run, teammate) [2H];
  shrinking 450 -> 50 GB/rank -9.1 % with computed prompt tokens +21.6 % (node/build confounded) [FH KB `pdx-hicache/content/README.md` Result rows].
- Caveat: host hits were only 2-6 % of tokens on GLM-5.2; size gains saturate.
- OURS: USED [FH `go_p2d2r.sh:19`].

A2. Size the host tier to the working set inside the DRAM budget (`--hicache-size` GB per rank, or `--hicache-ratio`).
- Used on: GLM-5.2; 450 GB/rank on 2.7-2.9 TB nodes; final stack 250 GB/rank.
- Effect: 450 vs 360 GB/rank -2.0 %; HC500 +3.2 % (host hits up, beat unchanged) but over the InferenceX AgentX DRAM budget
  (1,499 GB per 4-GPU server); HC300+E1 vs E1@250 -0.4 % (neutral) [FH KB `pdx-hicache` sub-item hicache-size;
  `pdx-hicache-evict-headroom` Result].
- Caveats: per-rank, KV-only (DSA indexer pool +~23 % on GLM-5.2); pinned and unswappable; teardown/startup scales with pool
  (10-65 min VRAM drain); "a full pool with zero load-back is pure overhead" - read `hicache_host_used_tokens`, `load_back_tokens_total`;
  pin `--hicache-size` when testing device capacity, because ratio couples host to device pool.
- OURS: PARTLY. Ratio 1.5 only (`--hicache-size` is rejected by DSv4 HiCache per `mission.md` user decision 11-29); ratio 3 (r21) was
  stopped at host mapping (packup README row r21; overlays `hicache_rc`); host tier holds ~device-evictable content, host-only 0.2-2.3M
  tokens/rank [2H `q8_kv_cache.md:191`]. The KB's "is load-back flat?" check is open for us (`q8_kv_cache.md:204-207`, counter units unresolved).

A3. `--hicache-write-policy write_back` (device and host tiers exclusive, more total capacity).
- Used on: GLM-5.2 2P1D C176 (teammate, v0.5.21), our PP4+DCP4 C56, final 4+4 kit (llr37).
- Effect: +19.3 % (25,695 -> 30,659, prefill-bound C176; new compute -21 %, cache share 93.0 -> 95.3 %) [2H]; neutral at C56 where P had
  slack (27,426 vs 27,457) [FH KB `pdx-hicache` Result + Mechanism].
- Caveats: single drifted run pair (only P restarted, ISL +4.5 %); write_back puts D2H backup on the eviction/allocation path (fence waits
  on the forward; full prefill chunk +13 %); ROCm staged write-back JIT gate differs per host pool (MLA `_is_cuda or _is_hip`, DSA
  `_is_cuda` only); all MI355X SGLang HiCache recipes on InferenceX used write_through / selective [FH KB `pdx-hicache` Watch out].
  In our image `pool_host/dsa.py:273` still gates the write-back JIT on `_is_cuda` [FH]; which host pool class DSv4.1 uses was not checked.
- OURS: NOT USED (write_through) [FH `kvcmp/sglang.md:143,244`]. Whether DSv4 HiCache accepts write_back in this image: unclear (not run).

A4. E1 eviction headroom patch (`SGLANG_EVICT_HEADROOM_TOKENS=524288`, KB patch `items/code/evict-headroom.patch` on
`unified_radix_cache.py evict_for_alloc`).
- Used on: GLM-5.2 4+4 PP4 prefill, write_back, 250 GB/rank, C104 (teammate).
- Effect: evictions/step 1.16 -> 0.11, prefill beat p50 381 -> 328 ms, 48,360 -> 49,807 / 49,631 (+2.8 % mean of 2) [2H, FH KB
  `pdx-hicache-evict-headroom` Result].
- Caveats: only matters with write_back and a saturated device pool; capped-pool gate garbled 4/200 with and without the patch.
- OURS: NOT USED; precondition (write_back) absent. Check first: `sglang:eviction_duration_seconds_count` per step on P
  (we have `evicted_tokens_total` 0.30M / 43.5M per 4 ranks in r22/r20 [FH `q8_kv_cache.md:164`]).

A5. E2 no write fence (`SGLANG_HICACHE_NO_WRITE_FENCE=1`): KB says required fence for SWA models - do not remove [FH KB
`pdx-hicache-evict-headroom` Watch out]. NOT APPLICABLE (DSv4.1 has 43 SWA layers).

A6. `write_through_selective`: KB rejected (-4.8 % C48, collapse to 8,681 at C64) [FH KB `pdx-hicache`]. NOT USED (fine).

A7. IO backend / layout: `kernel` + `page_first` is the safe MI355X choice; `direct` + `page_first_direct` collapsed the prefill
(0.21 batch/s) [FH KB `pdx-hicache`]. OURS: USED (`kernel`, `page_first`) [FH `kvcmp/sglang.md:143`].

A8. `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` (ROCm: pools > 256 GiB/rank registered in chunks -> prefill MAF past the boundary).
- Effect: MAF fixed, pool to ~100 % [FH KB `pdx-hicache` sub-item hicache-host-pool]. Rule: S x 1e9 / 2^30 < CHUNK_GB.
- OURS: NOT USED; not needed at 238.6 GB/rank (= 222 GiB < 256), needed for any host pool > 274 GB/rank (e.g. ratio 3).

A9. GTT host pool (sglang PR #42553, `HSA_USERPTR_FOR_PAGED_MEM=0`): one exact-size hipHostMalloc, no chunked registration; hard cap
GTT = MemTotal/2 node-wide (~280 GB/rank x 4 fit); throughput gain unverified (+5.1 % at C8 is the author's) [FH KB `pdx-hicache`].
OURS: NOT USED; whether the PR is in our image: unclear.

A10. Async CPU tier in a separate process (Mooncake Store master + owners on 2 MiB THP; GPU process pins no large host buffer).
- Used on: another team's ATOM PD kit, GLM-5.2 4P4D MI355X (Infera PR #209), second-hand.
- Effect: input tok/s/GPU 46,234 (C96) / 48,154 (C112) with Mooncake Store vs LMCache fallback 30.7K / 23.3K (synchronous loads 47-52 %
  of each PP stage) [2H, FH KB `pdx-hicache` sub-item async-cpu-tier]; ATOM jobs cleared GPU memory within 10 s.
- Caveats: on some hosts Store reads into HBM landed as zeros (correctness); our HiCache load-back timing never measured; needs a
  write-then-read-back startup probe.
- OURS: NOT USED (`hicache_storage_backend None`) [FH `kvcmp/sglang.md:247`]. The image also has `--hicache-host-memory-mode buffer_only`
  (L3-only, prefill-only) [FH `arg_groups/hicache_hook.py:362-390`]; not in the KB.

A11. PR #37152 (ROCm HiCache JIT widening for the 576 B MLA row): never A/B'd [FH KB]. NOT APPLICABLE as written (DSv4.1 rows are 585 B).

### B. Prefill device capacity

B1. Raise prefill `--mem-fraction-static` after measuring the runtime VRAM peak (rocm-smi every 5 s over a full bench).
- Used on: GLM-5.2 same-node P4D4 C48.
- Effect: 0.88 -> 0.90 +3.7 % (pf90, other node), 0.92 A1 +5.2 % vs 0.90 A1; each 0.02 = ~108k tokens/rank; GPU hit 0.839 -> 0.93;
  regime-specific: +7.2 % KV flat at 3P1D C144, +0.12 % at P8D8 C80 [FH KB `pdx-prefill-kv-capacity` Result, sub-item].
- Caveats: ~20 GiB runtime above the pool; prefill hangs seen after a squeeze (teammate, unexplained); host pool grows with it under
  `--hicache-ratio`.
- OURS: PARTLY: 0.85 on P [FH `go_p2d2r.sh:36`]; no P VRAM-peak sampler result found in the files read. P full pool fill
  (used+evictable)/capacity 0.80 / 0.89 [FH/2H `q8_kv_cache.md:162`], i.e. the device prefix cache is near full.

B2. Capacity probe: relieve one leg (synthetic expert truncation) plus a KV-capped control (`--max-total-tokens`) to prove that P KV binds.
Effect: uncapped +16.1 %, capped control +0.8 % on GLM-5.2 C48 [FH KB `pdx-prefill-kv-capacity`]. Method only, output invalid by design.
OURS: NOT USED.

B3. OffloaderV2 on P (stream MoE expert weights from host to buy KV): `--offload-group-size G --offload-num-in-group 1
--offload-prefetch-step 1 --offload-mode cpu`.
- Effect: KV +6.9 % (G8) .. +32.9 % (G2); same-node score neutral (G4 +2.8 %, other node); cross-node G3 vs G4 +2-4.6 %; dropped with PP4
  [FH handbook `levers-catalog.md:204-208`].
- Caveats: competes with HiCache load-back for PCIe H2D; per-rank pinned expert copies add host RAM; only cpu mode at TP>1.
- OURS: NOT USED.

### C. SWA retention (hybrid-SWA)

C1. FOOWW: `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1` (free out-of-window SWA slots during chunked prefill so prefix
matches keep their window).
- Used on: Muse Spark 816B MXFP4 (46 SWA + 16 full layers), colocated SGLang TP4/EP4 C40, MI355X; KB says re-test on the PD prefill leg.
- Effect: +5.4 / +5.8 / +6.3 % in three same-node pairs; prefilled tokens -18 %, full chunks -34 %, prefill queue 1.2 -> 0.5; phase 2 TP8
  C96 +14.6 % [FH handbook `handoffs/muse-fooww-prefix-reuse/README.md` Result].
- Caveats: SWA-pool usage on log lines did not predict the effect; upstream #36131 reports a single-stream decode cost (not measured).
- OURS: USED BY DEFAULT: `EnvBool(True)` in the image [FH `debug/sgl6be/python/sglang/srt/environ.py:787`]; only the Muse hook forces
  False (`arg_groups/muse_spark_hook.py:27`); our env list does not override it (`s3_pd_lib3.sh:96-108`). Live value not yet confirmed
  from a P server log.

C2. Host SWA pool sizing (Muse phase 2): raising host SWA 125 GB +8.9 % (600 s screen); host full 165 / SWA 40 GB -11 % (3600 s);
`--swa-full-tokens-ratio 0.1` lost 10.9 % vs 0.2 [FH `muse-fooww-prefix-reuse/items/watchout` item 8, README cross-links].
- OURS: NOT USED as a separate knob. Our host SWA is ratio-derived (1,452,544 slots/rank vs 123.8M full tokens) and q8 lists "host SWA
  capacity bounds host-resident prefixes?" as open [FH `q8_kv_cache.md:119,210`]. `swa-full-tokens-ratio` does not size the DSv4 SWA pool
  in cap mode (sized from the request cap + `swa-prefix-tails`) [FH/2H `q8_kv_cache.md:68`]; whether a host-SWA-only size knob exists for
  DSv4 in this image: unclear.

### D. Prefix-affinity routing and DP-rank prefix reuse

D1. Prefill session affinity: pin each session to the prefill worker/rank it used last (Infera Rust router `--session-affinity prefill`,
TTL 3600 s; client session header `x-session-id` / `X-Dynamo-Session-ID`).
- Used on: GLM-5.2 3P1D C144 and P8D8 C80 (teammate); final 48k stack.
- Effect: +12.1 % (3P1D, cache share 88 -> 94 %, new compute -42 %, TTFT p90 48.5 -> 24.4 s); +2.15 % output, TTFT -14 % (P8D8);
  aggregated, affinity off -70.4 % [2H, FH KB `pdx-router` Result + sub-item].
- Caveats: no-op with a single prefill choice; ITL rises with the larger decode batch; never pin decode (hot ranks, -4.0 % ours).
- OURS: NOT USED. sglang-router `cache_aware` ignores `X-SMG-Routing-Key` and falls back to min-load at abs 64 / rel 1.5 [FH as
  recorded `research/vllm_pd_code.md:62,143`]. P2D2 P = DP2, so the router has 2 prefill ranks to choose from per slot (choice exists).

D2. KV-aware prefill routing with exact cached-prefix blocks from engine KV events and a high prefix weight (Infera router
`--router-policy kv-aware --kv-prefill-overlap-weight 20`; cost = -w x cached blocks + active + recent).
- Effect: recipe of the 48k stack, not A/B'd alone [FH KB `pdx-router` sub-item router-kv-aware-recipe].
- OURS: PARTLY: prefix-aware `cache_aware` (approximate text tree, not engine KV events) [FH `s3_pd_lib3.sh:220`].

D3. R1: release prefill routing accounting at prefill completion (`--pd-prefill-guard-release completion`, Infera PR #185).
Effect: +5.44 % P8D8 C80 (P queue 4.86 -> 2.68 s); -1.0 % at 3P1D C144 [2H, FH KB `pdx-router`]. Infera-router-specific.
OURS: NOT USED; how sglang-router accounts prefill load in PD: unclear.

D4. Do not trade a cached prefix for balance (KB rejected scores): R4 effective-work -31.3 % output, Dynamo-style first pick -2.45 %,
R3 tiered GPU/host directory changed 0 of 1,139 decisions [2H, FH KB `pdx-router` router-rejected-scores].
OURS: UNCLEAR: our `cache_aware` min-load fallback (abs 64 / rel 1.5) is a balance override of the prefix pick; the share of picks
that fell back was not measured. Related own observation: P queue reordering (hrrn/lpm/max-wait) collapsed hit and score by 64-70 %
[FH packup README finding 2].

D5. More prefill instances / P:D > 1 when the prefix cache binds: removing a prefill instance moved the limiter to the prefix cache
(2P1D GPU hit 50.3 %, queue imbalance from session affinity) [2H, FH KB `pdx-shape-pd-ratio-instances`]. OURS: NOT USED (P2D2 1:1 per
slot; user-fixed shape decision 11-30).

### E. Cross-references to other angles (decode side, noted only)
- `prefill_complete` decode allocation forces P HiCache `write_back`, rejects other P HiCache modes (image validator
  `arg_groups/pd_disaggregation_hook.py:240-243` [FH]); KB rejected on GLM-5.2 (sign flip, -4.0 % teammate) [FH KB `pdx-prefill-complete-policy`].
  Relevant to our D prealloc = 70 % of used KV [FH `q8_kv_cache.md:160`].
- Decode radix (send only the suffix): transfer MB p50 864 -> 45 but -4.0 % from sticky DP imbalance [FH KB `pdx-context-resend-decode-radix`].

### F. Adjacent, NOT from the KB (image/IX facts only; listed so they are not lost, no KB evidence)
- `--enable-encoder-swa-bounded-replay`: per the image help, with DSpark only the draft layers are paged and the default tail count is
  multiplied by num_layers // draft_layers [FH `arg_groups/fields/schedule.py:168-181`]; InferenceX DSv4 SGLang uses it with
  `swa-prefix-tails 2048` [FH `research/ix_sglang_dsv41.md:188`]. Ours: not used (decoder replay only). No measurement.
- `--swa-prefix-tails` count on P (2048 now; tails hold ~99 % of the P SWA pool): no KB data for DSv4.
- sglang-router `consistent_hashing` (reads `X-SMG-Routing-Key`): used by the InferenceX DSv4 disagg recipe
  [FH `../dsv41_vllm_pd_20261119/notes/ix/dsv4_sgl_disagg/disagg-umbp-dspark.yaml:13`]. Not KB.
