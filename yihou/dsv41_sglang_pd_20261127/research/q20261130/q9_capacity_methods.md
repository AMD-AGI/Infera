# q9: KB capacity remedies NOT yet used in our SGLang PD stack (DSv4.1-Flash, MI355X, P2D2), ranked against our measured bottlenecks

Date 2026-11-30. Scope: PD-disaggregated serving, AgentX, throughput. Merges `capacity/angle1.md` (decode KV), `capacity/angle2.md`
(prefill / cache tier / routing), `capacity/angle3.md` (weights / allocator / pinned) and adds a code check of every flag against sglang
6be0d75ae (`git -C /home/yihou/dev/git.16-19/sglang show 6be0d75ae:<path>`, abbreviated `SG:`) and a re-grep of our launch files.
Tags: [FH] read first-hand (path given); [2H] second-hand inside the KB, or my arithmetic/inference. No GPU run was made for this note.
Every KB number is GLM-5.2 or Muse (SGLang, MI355X); the KB has no DeepSeek-V4 or Kimi PD capacity material [FH angle1/angle3 KB search].
They are priors, not predictions for DSv4.1.

Abbreviations: H = `~/.claude/skills/pd-agentx-tuning/` (byte-identical to KB task copy, angle1); `H/ho/<x>` = `H/handoffs/<x>/README.md`;
LC = `H/references/levers-catalog.md`; lib3 = `scripts/s3_pd_lib3.sh`; p2d2r = `scripts/s3_pd_p2d2r.sh`; go = `scripts/go_p2d2r.sh`;
r24 = `scripts/go_r24.sh` (current run, c640); q8 = `research/q20261130/q8_kv_cache.md`; q10 = `q10_queue_report_r20p3.md`; q6 = `q6_cache_hit.md`.

## 0. Measured bottlenecks this ranking targets (from our files)
| id | observation | evidence |
|---|---|---|
| B1 | D running 38-60 /rank (P4D4 c768) vs vLLM 208.6; ~470 of ~620 in-system requests sit in D's transfer queue, i.e. waiting for P; P WAITING ~450 | [FH] q8 §5.1, q10 D/P tables |
| B2 | D KV reserved for incoming transfers = 70 % of used full KV (r22), because allocation is `early` (at bootstrap, spans P queue + compute) | [FH] q8 §5.2, §3.1 |
| B3 | P second-tier hit +0.009 of prompt vs vLLM +0.137; SGLang host used ~= device evictable (host is ~a mirror under write_through) | [FH/2H] q8 §5.1-5.2, Diff 3 |
| B4 | Rank-switch misses: 7.7 % of joined turns change P DP rank, zero-hit 54.5 %, hold 60 % of those turns' computed tokens | [FH] q6:174-177 |
| B5 | P2D2 (TP2) halves per-rank pools vs P4D4: P 35.96M, D 47.10M full tokens/rank vs 82.5M / 92.1M; host 53.94M vs 123.77M | [FH] q8 §3, §4 |

P2D2 D-binding arithmetic [2H]: r24 runs c640 -> 320 requests per D rank if all sat on D; at the P4D4-observed 142k tokens per running
request (q8 §3) that is 45.4M = 96 % of 47.10M; at the 203k per preallocated request seen in warmup (q8 §5.2) it exceeds the pool. So in
P2D2 D KV may bind, unlike P4D4 (prealloc queue 0). Not measured: needs r24 D `#prealloc-req`, `token_usage`, `prealloc_full_token_usage`.

## 1. TL;DR: remedies NOT yet used, ranked by expected impact on B1-B5

| # | remedy | flag / patch | targets | KB evidence (GLM/Muse) | applies to DSv4.1 @ 6be0d75ae on MI355X? | risk | cheapest experiment |
|---|---|---|---|---|---|---|---|
| 1 | Session-sticky P routing (stop rank switches) | sglang-router `--prefill-policy consistent_hashing` (reads `X-SMG-Routing-Key`, which our client already sends) or `manual`; lighter: raise `--balance-abs-threshold` (64) / `--balance-rel-threshold` (1.5) of `cache_aware`. Pass via `RX_A/RX_B` -> `PD_RT_EXTRA` | B4, B3, B1 (P compute) | Infera `--session-affinity prefill`: +12.1 % (3P1D C144, cache share 88->94 %, new compute -42 %), +2.15 % (P8D8) [2H teammate; FH `H/ho/router`:29-30,146]. Never pin decode (-4.0 %) | Policies exist [FH SG:`sgl-model-gateway/bindings/python/src/sglang_router/router_args.py`:25-34,58-60,306-318]; we use `cache_aware` + `--dp-aware` [FH lib3 `pd_router`]; whether `consistent_hashing` hashes over per-DP-rank workers with `--dp-aware` in PD mode: not read [2H]. P2D2 P = DP2, so a choice exists | Load imbalance across 2 P ranks (sticky hot sessions); consistent_hashing ignores load | Same-node A/B slot A `cache_aware` vs slot B `RX_B="--prefill-policy consistent_hashing"`; read q6 rank-switch share + P token hit + score |
| 2 | HiCache `write_back` (device and host tiers exclusive -> host stops being a mirror) | P `--hicache-write-policy write_back` | B3, B1 | +19.3 % (2P1D C176 prefill-bound, new compute -21 %) [2H teammate]; neutral where P had slack (C56) [FH `H/ho/hicache`:26,91-92,122-123] | Accepted: only `buffer_only` rewrites it [FH SG:`arg_groups/hicache_hook.py`:371-381]; DSv4 host pool D2H on HIP takes the non-staged `transfer_kv_all_layer_mla_lf_pf` path because `can_use_write_back_jit = _is_cuda and ...` [FH SG:`mem_cache/memory_pool_host.py`:387,548-565]. Not run on DSv4 | Backup moves onto the eviction/alloc path (KB: full chunk +13 %); slower non-JIT D2H on HIP; SWA host pool also written back | Same-node A/B, write_through vs write_back, c640; read host_used vs device evictable, `{host}` hit, `evicted_tokens_total`, P step |
| 3 | Late decode allocation `prefill_complete` | `--disaggregation-decode-allocation-policy prefill_complete` on BOTH roles; requires #2 on P | B2, B1, B5 (D) | Sign flip -5.6 / +4.4 % (GLM C48), teammate -4.0 % (2P1D C192, D waiting 7.6->2.2, running +13 %); upstream +26.8 % only on decode-KV-capped load [FH `H/ho/prefill-complete-policy`:1-24, LC §5.4] | Validator [FH SG:`arg_groups/pd_disaggregation_hook.py`:209-256]: needs Mooncake (ours), PP/CP/DCP=1 (ours), `tp_size == dp_size` under DPA (ours TP2 DP2), P HiCache L2 `write_back` without storage backend, no D HiCache. DSv4 not run | KV residency moves to P (P pool is only 35.96M/rank in P2D2); TTFT absorbs full transfer; only pays if D KV binds (B5 arithmetic says it may) | After #2: A/B early vs prefill_complete at c640; first check r24 D prealloc queue / usage. If D prealloc stays 0, skip |
| 4 | D `--mem-fraction-static` step-up, funded by trimming D graph / dp-lm-head | D 0.85 -> 0.88 -> 0.90; `PD_GBS_D` below 320 (observed running p99); drop `--enable-dp-lm-head` on D | B5 (D), B1 if D binds | 0.93->0.95 +1.1 % (KV +4.2 %), 0.96 +1.2 % single run; dp-lm-head on -48k tokens/rank and -3.1 %; graph capture is not a KV lever, only headroom [FH `H/ho/decode-mem-fraction`, `H/ho/decode-max-running-graph-bs`, LC §5.2, §8] | D free at serve start 19.50 GB on TP2 [FH angle3 §0 via kvcmp/sglang.md §2]. `--enable-dp-lm-head` set for both roles in p2d2r `DPA` [FH p2d2r:18]; it requires attention DP [FH SG:`arg_groups/overrides.py`:1644-1646]. mfs is NOT rescaled x0.85 for DSv4 (q8 reconciliation 0.85) [2H] | HSA OOR aborts (KB: 2.22-7.66 GB free after capture); KB says pays only if D KV binds | One slot D 0.85 vs 0.90 (+ GBS_D 256) at c640, startup log `max_total_num_tokens` + free-after-capture; then score |
| 5 | Decode extra-slots trap (req pool = MR/dp exactly) | `--disaggregation-decode-extra-slots N` on D, or `PD_MR_D` > CONC | B1 under P2D2 imbalance | Code read, untested [FH `H/ho/decode-kv-capacity` sub-item] | Default 0 when MR//dp > 32 [FH SG:`pd_disaggregation_hook.py`:129-143]; decode req pool rows = MR/dp + extra + 1 [FH SG:`disaggregation/decode.py`:255]; prealloc breaks when `req_to_token_pool.available_size() <= 0` [FH :1778]. Ours: MR = CONC = 640 -> 320 rows/rank, extra 0 [FH p2d2r:17, r24]; with round_robin over 2 D ranks any imbalance > 320 on one rank blocks prealloc [2H] | req_to_token rows cost (MR/dp+extra) x max_context x 4 B of HBM [FH :259-262] | Read r24 D prealloc queue per rank; if non-zero while usage < 0.9, set extra slots 64 |
| 6 | Raise P `--mem-fraction-static` | P 0.85 -> 0.88/0.90 after a VRAM-peak sampler run | B3 (device prefix cache), B5 (P) | +3.7 % (0.88->0.90), +5.2 % (0.92 A1); regime-specific [FH LC §3.3, KB `pdx-prefill-kv-capacity`] | P free at serve start 37.77 GB on TP2 [FH angle3 §0]; ~+14 GiB KV at 0.90 [2H]; host pool grows with it (ratio coupling) -> host RAM check needed | Prefill runtime peak at chunk 16k/rank not measured; KB saw post-squeeze hangs | rocm-smi/sysfs VRAM sampler during one c640 run, then P 0.85 vs 0.88 |
| 7 | Separate host-SWA sizing | patch `_deepseek_v4_num_host_pages` to scale `swa_host_pages` independently (no flag exists) | B3 | Muse: host SWA 125 GB +8.9 % (600 s screen); full 165 / SWA 40 GB -11 % [FH `H/ho/muse-fooww-prefix-reuse/items/watchout` item 8] | Host SWA = int(device SWA pages x ratio) only [FH SG:`mem_cache/hybrid_cache/hybrid_pool_assembler.py`:535-563]; P4D4 host: 5,674 SWA pages vs 483,459 full pages per rank [FH kvcmp/sglang.md §4.2]. Whether host SWA bounds host hits: open (q8 open 5) | Patch; host RAM; mechanism unproven | First: code read of the host-hit path (does a host hit need a host SWA tail?) + per-request host-hit length; patch only if yes |
| 8 | Decode routing by in-flight KV / load | Infera router `--decode-input-demand on` (PR #188) n.a. for sglang-router; closest: `--decode-policy power_of_two` / `cache_aware` | B5 (D rank imbalance) | +6.6 % (C80) only when D KV binds; -1.0 % when slack [FH `H/ho/router-r2-decode-demand`, LC §2] | `decode-input-demand` absent in sglang [FH grep SG:6be0d75ae, no hit]; sglang-router policy list [FH router_args.py:25-34] | load-based picks not KV-based | Only if #5/#4 show per-rank D imbalance |
| 9 | E1 eviction headroom | KB patch `items/code/evict-headroom.patch` + `SGLANG_EVICT_HEADROOM_TOKENS=524288` | B3 (after #2) | +2.8 % (mean of 2), evictions/step 1.16->0.11 [FH KB `pdx-hicache-evict-headroom`] | Env absent in 6be0d75ae [FH grep, no hit] -> needs port onto `unified_radix_cache.py` | Patch; only with write_back + full device pool | After #2, read `eviction_duration_seconds_count` per step |
| 10 | Capacity probe (which leg's capacity binds) | synthetic expert truncation on one leg + `--max-total-tokens` capped control | method for B1/B5 | P-only +16.1 %, D-only +5.8 %, control +0.8 % (GLM) [FH `H/ho/capacity-probe-truncation`, LC §3.3] | Needs a truncated DSv4.1 checkpoint (none built) [2H] | Outputs invalid by design | Only if #1-#4 leave the binding leg unclear |
| 11 | D custom all-reduce off | `--disable-custom-all-reduce` on D | B5 (D) | +148,096 tokens/rank, +1.8 % single run, step +7 % [FH `H/ho/decode-mem-fraction` llr44->45] | Flag exists [FH SG:`arg_groups/overrides.py`:1181]; whether custom AR is active on D (TP2 DPA2) not checked [2H] | Step slower | Read D startup log for custom AR buffers first |
| 12 | Allocator/scratch guards for higher fractions | all-rank conditional `empty_cache()` decode patch (`H/ho/allocator-empty-cache/items/code/03-ec2-allrank.decode.patch`); `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0`; D `HSA_NO_SCRATCH_RECLAIM=1` | enabler for #4/#6 | +6.7 % at 0.88 (DCP4, single); scratch env ~0 % cost, stability [FH LC §8, `H/ho/muse-tp4-scratch-crash`] | Ours: `HSA_NO_SCRATCH_RECLAIM=0` both roles, no async-reclaim env, no patch [FH lib3 `pd_envs`] | Patch port to DPA never run (KB) | Only if #4/#6 abort with flat live tensors |
| 13 | Host pool > 256 GiB/rank enablers | `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512`; GTT pool `HSA_USERPTR_FOR_PAGED_MEM=0` | B3 via larger ratio | MAF fixed (enabler); GTT tput unverified [FH LC §3.5, `H/ho/hicache`] | Env default 256 [FH SG:`environ.py`:892]; GTT path present [FH SG:`pool_host/common.py`:443-478]. P2D2 host is 131.45 GB/rank at ratio 1.5, so ratio up to ~2.9 fits under 256 GiB without either [2H]. Ratio 3 on P4D4 nearly exhausted node RAM (r21) [FH watchdog 02:35Z] | Host RAM / InferenceX DRAM rule | Ratio 2.5 on P2D2 only if #2 shows host tier used beyond mirror |
| 14 | MTP verify / draft footprint (K3, FP8 draft), MTP off | DSpark block 5 -> smaller | B5 (D) | K3 freed ~4.1 GB, +4.8 % (simulated acceptance); MTP off +7.3 % KV [FH LC §6, §8] | Breaks DSpark-5 / 3.51 parity with vLLM (q7) [FH lib3 `PD_COMMON`] | Parity loss | Not recommended unless the user drops parity |
| 15 | Non-expert FP8 (ATOM ptpc) | - | B5 | ~+11 % KV (estimate) [2H, `H/ho/decode-kv-capacity`] | Numerics change: needs user rule 11-29 correctness check | precision | Low priority |

Ranking rationale [2H]: B1 is dominated by P (q10: D waits on P); so the levers that cut P recompute (#1 rank switches, #2 host-tier
exclusivity) come first. B2/B5 levers (#3-#5) move up only if r24 shows D binding in P2D2. #2 is also a prerequisite of #3 and #9.

## 2. Remedies already used (one line each)
- P HiCache L2 host tier, `--enable-hierarchical-cache --hicache-ratio 1.5` (user-mandatory) [FH go `side()` PX].
- HiCache IO `kernel` + layout `page_first` (KB-safe choice; `direct` collapsed) [FH kvcmp/sglang.md:143; KB `pdx-hicache`].
- FOOWW `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS` = True by default in the image, not overridden by us [FH SG:`environ.py`:787; lib3 `pd_envs`]; live value not confirmed in a log.
- Decoder SWA bounded replay on both roles (`PD_BOUNDED_REPLAY=1`) [FH go, lib3 `pd_start`].
- P SWA prefix tails 2048 / D 0 [FH go `PD_P_EXTRA`/`PD_D_EXTRA`].
- Prefix-aware P routing, sglang-router `cache_aware` + `--dp-aware` + `FORCE_QUERY_PREFILL_DP_RANK=1` (partial analogue of KB kv-aware routing) [FH lib3 `pd_router`, `pd_envs`].
- P `--schedule-policy shortest-prefill-first`, P MR 512 (go overrides p2d2r default 256), chunk 32768 (16,384/rank) [FH go, p2d2r:20-21].
- mem fraction 0.85 on both roles (stepped up from 0.55 once GEM made it fit) [FH go; packup README r1b].
- GEM KV allocator (KFD charges Mooncake-registered KV once) and `MC_MAX_MR_SIZE=1073741824` [FH lib3:19-21, 117-125].
- DP attention (DPA2) with EP = TP; fp8_e4m3 KV and MXFP4 indexer rows [FH p2d2r:18; q8 §1].
- D `--max-running-requests` = CONC and `--cuda-graph-max-bs-decode` = (CONC+1)/2 (sized to concurrency, not to KV) [FH p2d2r:17,26-27].

## 3. Excluded by user decision or not applicable
| remedy | why | evidence |
|---|---|---|
| UMBP / MoRI external tier | user decision 11-30: only if KB shows GLM-5.2/Muse used it; not met | [FH] mission.md "User decisions" 04:20Z |
| `--hicache-size` per rank | DSv4 HiCache raises on it; ratio only | [FH] SG:`hybrid_pool_assembler.py`:548-552 |
| DCP decode | DSv4.1 DSpark PD requires DCP=1 (and KB found DPA > DCP on GLM PD) | [FH] SG:`arg_groups/deepseek_v4_hook.py`:450-465; `H/ho/decode-dpa-vs-dcp` |
| Prefill PP4 x TP1 | DSv4.1 rejects pipeline parallelism | [FH] SG:`deepseek_v4_hook.py`:429 ("pipeline parallelism") |
| Encoder SWA bounded replay (P side) | rejected for PD prefill on ROCm and DP attention on ROCm | [FH] SG:`deepseek_v4_hook.py`:372-412 (lines 397, 403) |
| FP4 KV | DSv4 kv dtype must be fp8_e4m3 or bfloat16 | [FH] SG:`arg_groups/overrides.py`:979-997 |
| OffloaderV2 expert offload | offloader referenced only in `deepseek_v2.py`, not `deepseek_v4.py` -> likely not wired for DSv4 | [FH] grep SG:`models/` (absence; not run) |
| Decode HiCache / decode host tier / decode radix | D forces radix off; prefill_complete validator rejects D HiCache; KB: does not raise running count, decode radix -4.0 % | [FH] SG:`pd_disaggregation_hook.py`:120-127, 239-242; `H/ho/decode-kv-capacity`, `H/ho/context-resend-decode-radix` |
| `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION` | only acts when `attention_backend == "aiter"`; q8 reconciliation shows our 0.85 is applied unscaled | [FH] SG:`arg_groups/attention_hook.py`:252-279; [2H] q8 §2 |
| E2 no write fence | KB: fence required for SWA models (DSv4.1 has 43 SWA layers); env absent in image | [FH] KB `pdx-hicache-evict-headroom` Watch out; grep SG (no hit) |
| `write_through_selective` | KB rejected (-4.8 %, collapse at C64) | [FH] KB `pdx-hicache` |
| `direct` IO + `page_first_direct` | KB: prefill collapse | [FH] KB `pdx-hicache` |
| MXFP4 draft | InferenceX disallows | [FH] LC §6 |
| Context-length cut (graph page tables) | 11.7 % of AgentX inputs > 256K | [FH] `H/ho/memory`:112 |
| PR #37152 (576 B MLA row JIT) | DSv4 rows are 585 B | [FH] KB `pdx-hicache`; q8 §1 |
| Decode runshare caps, `--num-reserved-decode-tokens` cut, CLIP env | KB rejected / neutral (+0.35 %) | [FH] `H/ho/decode-admission-policy` |
| P queue reordering (hrrn / lpm / max-wait) | our own runs: -64 to -70 % | [FH] packup README finding 2 |
| Wider TP for capacity (back to TP4) | conflicts with user P2D2 decision 11-30 | [FH] mission.md; angle3 §1.1 |
| P:D ratio change | P2D2 1:1 fixed by user; KB has no evidence of P:D < 1 as a capacity cure | [FH] mission.md; angle1 R19 |

## 4. Side answer: D `--max-running-requests` today [FH]
`s3_pd_p2d2r.sh:17`: `PD_MR_D=${PD_MR_D:-$CONC}`, `PD_GBS_D=${PD_GBS_D:-$(( (CONC + 1) / 2 ))}`; D line: `--max-running-requests $PD_MR_D
--cuda-graph-max-bs-decode $PD_GBS_D`; `go_p2d2r.sh` and `go_r24.sh` set neither. r24 runs c640 -> D MR 640 engine-wide = 320 per DP rank,
graph max bs 320; with default extra slots 0 (MR//dp > 32) the D request pool is exactly 320 rows per rank (item #5). At c768: 768 / 384.
P side: `PD_MR_P=512` from go (p2d2r default 256). P4D4 history: D MR 1024 (256/rank), graph 256/rank.

## 5. Open (measurement that settles each)
- D binding in P2D2: r24 D per-rank `#prealloc-req`, `#transfer-req`, `token_usage`, `prealloc_full_token_usage` (gauges.txt :6200/:6400).
- Whether `consistent_hashing` with `--dp-aware` pins per DP rank in PD mode: read `sgl-model-gateway` Rust PD router policy selection.
- Whether a host hit needs a host SWA tail (bounds #7): code read of the DSv4 host match / load-back path.
- Custom AR active on D (TP2 DPA2): D startup log.

## Correction 2026-11-30 07:12Z (leader, first-hand)
Remedy #3 (`--disaggregation-decode-allocation-policy prefill_complete`) does NOT pass the 6be0d75 validator with our DP-attention
P/D: r26pc slot B p0 failed at startup with "ValueError: ... prefill_complete does not yet support attention tensor parallelism greater
than one" (runs/s14-v3228r26pc-pcomp-p2d2/p0/server.log). `_validate_prefill_complete` (pd_disaggregation_hook.py:217-219) computes
attn_dp_size = cfg.dp_size if enable_dp_attention, but parallel_hook rewrites dp_size to 1 under DPA (attn_dp_size holds N), so TP2 != 1.
Using it needs a validator patch AND a code read that prefill_complete is correct under DPA.
