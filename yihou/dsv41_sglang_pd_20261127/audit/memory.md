# Audit: memory / KV / cache decisions in the SGLang PD launch (DSv4.1-Flash, MI355X, 2026-11-27)

Scope: read-only audit of the memory group. No GPU job, no container, no commit. Crusoe NFS run logs (s3g, s3k) could not be
read from this host (login node refuses remote commands), so every c768 number below is arithmetic or "measure".
Tags: [FH] read today by me (pointer); [2H] another lens / author claim / my arithmetic.

Current launch: `scripts/sgl/s3_pd_a_p4d4.sh` + `s3_pd_lib.sh`, PD_XFER=mooncake, PD_IB=ionic_2, c768,
P extra `--mem-fraction-static 0.55 --swa-prefix-tails 2048`, D extra `--mem-fraction-static 0.55 --swa-prefix-tails 0`
(these override the script's `$DPA ... --mem-fraction-static 0.85` and `--swa-prefix-tails 12288` on both roles; argparse last wins).

## Summary table

| # | decision | current | verdict |
|---|---|---|---|
| 1 | mem-fraction P / D | 0.55 / 0.55 (KFD double-count workaround) | **test**: Mooncake `AMD_GEM` pool (sglang#50938 + Mooncake#5584/#5587, llying's fix) to go back to ~0.85 / 0.75 |
| 2 | script defaults (mem 0.85 + tails 12288 on D) | overridden by EXTRA only | **fix_now** (hygiene): per-role defaults P 0.55/2048, D 0.55/0 |
| 3 | P swa-prefix-tails | 2048 | keep (= GB300); measure hit at c768 |
| 4 | D swa-prefix-tails | 0 | keep (correct: D radix off) |
| 5 | decode radix cache | off (PD default) | keep |
| 6 | P HiCache host tier | **absent** | **test** (GB300 + llying UMBP + KB all use a host tier; matters at c768/c1024) |
| 7 | chunked-prefill-size | 65536 (= 16384 per DP rank) | keep |
| 8 | P max-running | 256 (64/rank) | keep |
| 9 | D max-running | = CONC (192/rank at c768) | keep; measure per-rank peak |
| 10 | D cuda-graph-max-bs-decode | CONC/4 = 192 | keep; measure capture mem/time |
| 11 | P cuda-graph-max-bs-decode | 128 | keep (inert on P) |
| 12 | decode-extra-slots | unset -> resolves to 0 | keep; GB300-style cap is a later discuss |
| 13 | KV pool sizing vs c768 | P ~28.6M, D ~38.9M tok/rank (2H) | measure at c768 |
| 14 | KV record layout (missing) | V4 1632.5 B/token | test (V41 890 B; HIP fast-path caveat) |
| 15 | FOOWW env (missing) | unset | test, low |

## 1. `--mem-fraction-static 0.55` on P and D

- Current: 0.55 both roles, via PD_P_EXTRA / PD_D_EXTRA.
- Origin [FH `debug/pd_decode_209.md`; `coordination/watchdog.md` 13:38Z]: KFD allocation limit double-counts NIC-pinned VRAM
  on crusoe (amdgpu 6.16.13 = 30.x, KVM, dma-buf only). With MoRI, D died with Triton HIP 209 at first decode (s3a2) and P OOMed
  under load at 0.85 (s3f); with Mooncake (eager registration at init) P died right after `registered 68 buffers` at 0.85
  and at 0.80 (s3m/s3m2). 0.55 was chosen so free-after-init minus registered stays positive.
- Is it still needed with Mooncake? Yes, as long as the pool is plain hipMalloc: sglang#50938 (Mooncake) describes the
  same failure for amdgpu-dkms 6.18.4..>=7.1.9 and #51758 for 30.x dma-buf [FH `debug/sglpr2/50938.json`, `51758.json`, both
  OPEN]. Margin arithmetic [2H, pd_decode_209.md Q2/Q3]: available(f) ~= 150.2 - 278 x (0.85 - f) GiB per rank
  (slope from two logs); at 0.55 ~42 GiB left after the double count, at 0.60 ~14 GiB, above ~0.62 negative.
- Cost of 0.55 [2H arithmetic on FH log values, s3a10 p0/d0 `DSV4 memory calculation`, 1673.31 B/full token]:
  P (tails 2048): (66.8 - ~19 GiB SWA) / 1673 B ~= 28.6M tokens/rank, about the same as the old 0.85/tails-12288 P
  (27.2M [FH s3a10 p0 log]). D (tails 0, MR 192/rank): ~38.9M tokens/rank (vLLM D 40.7M [2H vllm_pd_code.md G9]).
  At 0.85 with tails 2048 P would hold ~78M tokens/rank (~2.7x) [2H].
- Evidence for change: llying runs vLLM PD on the same crusoe nodes with Mooncake at GMU 0.95 using a GEM-BO KV allocator
  (`INFERA_AMD_GEM_ALLOCATOR` + LD_PRELOAD, `infera.engine.vllm.gem_mooncake`) [2H: `research/vllm_pd_code.md:92,113`,
  `research/llying_latest.md:50`]. The SGLang port of the same idea is sglang#50938 `SGLANG_MOONCAKE_CUSTOM_MEM_POOL=AMD_GEM`
  + kvcache-ai/Mooncake#5584 (HipGemAllocator) + #5587, authored by llying; PR text: GLM-5.2 one-node 4+4 MI355X, without the
  pool all prefill schedulers segfault, with it 121.77/141.74 GB KV per P/D GPU, GSM8K 197/200, transfer bandwidth unchanged
  [FH PR body in `debug/sglpr2/50938.json`; results 2H]. Our image 6be0d75 has no AMD_GEM value (only NVLINK / BAREX /
  INTRA_NODE_NVLINK) [FH via pd_decode_209.md Q2: `mem_cache/utils.py:64-90`, `disaggregation/mooncake/utils.py:65-100`].
  This is exactly the "fix Mooncake" path the user asked for, and it removes the reason MoRI was ever considered.
- Alternative: build Mooncake from #5584(+#5587) into the image and overlay #50938's sglang diff; then P 0.85, D 0.75
  (GB300 D 0.75 because D 0.85 OOMed at graph capture [2H IX #4595]). Intermediate without the pool: 0.60 (+~8M tokens/rank
  on P, margin ~14 GiB) is the ceiling [2H].
- Verdict: **test** (high priority). Measure first: s3k (Mooncake c768, 0.55) startup lines `available_bytes`,
  `RdmaTransport: registered N buffers`, free memory after the first transfers (`SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1000`).
  The pool only pays if P prefix capacity binds at c768/c1024 (section 13) or D KV binds.

## 2. Script defaults still carry the old-era values

- Current [FH `s3_pd_a_p4d4.sh:12-22`, `s3_pd_onectr.sh:13-17`]: `$DPA` hard-codes `--mem-fraction-static 0.85` for both roles;
  both roles get `--swa-prefix-tails 12288`. Only the EXTRA strings fix them. `sgl_node_go2.sh` still sets P extra to nothing
  (P runs 0.85/12288, the s3f P-OOM config) and PD_XFER=mori [FH sgl_node_go2.sh:31-33].
- Evidence: D tails 12288 = ~110 GiB/rank of SWA that D cannot use (radix off) [FH pd_decode_209.md, MS finding 2];
  0.85 is the config that crashed s3a2/s3f/s3m on crusoe [FH watchdog.md].
- Alternative: per-role defaults (P mem 0.55, tails 2048; D mem 0.55, tails 0) in both launchers; mark sgl_node_go2.sh as
  superseded (or pass the current knobs).
- Verdict: **fix_now** (no perf change for the current run; prevents a silent regression on the next node).

## 3. P `--swa-prefix-tails 2048`

- Origin: cut from #5034's 12288 to fit P at 0.55 (each tail ~8.7 MiB) [FH pd_decode_209.md Q3].
- Meaning [FH `model_executor/pool_configurator.py:1478-1496,1519`]: SWA headroom for cached prefixes; "a prefix is reusable
  only while its last sliding_window tokens still hold SWA slots"; default 4 x MR per rank = 256 here.
- Evidence: GB300 Dynamo-SGLang PD prefill uses 2048 (with encoder+decoder bounded replay) [FH IX §4]. c768 = 192 sessions per
  P rank -> ~10 tails per session [2H]. s3g c256 client prefix hit 95.8% vs colocated #5034 (12288) 96.3-96.4% [FH watchdog.md
  14:08Z, 04:37Z; different setups, not single-variable].
- Verdict: **keep**. Measure at c768: P cache hit vs theoretical 0.971 [2H IX #4595], SWA pool usage. Raise to 4096 only if
  the hit falls and the full pool is not the limiter; with the AMD_GEM pool, tails become cheap again.

## 4. D `--swa-prefix-tails 0`

- Correct for radix-off D: the code default is 0 when radix is disabled [FH pool_configurator.py:1484-1486]; the old 12288 was
  an explicit override that wasted ~110 GiB/rank [FH MS finding 2]. Verdict: **keep** (and make it the script default, item 2).

## 5. Decode radix cache off

- Current: PD decode forces `disable_radix_cache=True` unless `--disaggregation-decode-enable-radix-cache`
  [FH `arg_groups/pd_disaggregation_hook.py:98-127`]; marked EXPERIMENTAL with DP attention.
- Evidence against turning it on: V4.1 decode radix needs the unified KV layout which V4.1 rejects (#51960) [2H BASELINE §4
  rank 9 / PM §6]; KB GLM-5.2: decode radix -4.0% (DP-rank imbalance from stickiness), +3.0% / flat at teammates [2H skill
  `handoffs/context-resend-decode-radix`]; vLLM D also runs without prefix caching [2H vllm_pd_code.md §1.4].
- Verdict: **keep**. It would cut transfer bytes (D transfer queue was the deepest queue at c256 [FH results/s3g README]), so
  revisit only if transfer stays the bound after the Mooncake fixes.

## 6. P HiCache host tier (absent)

- Current: not set (no `--enable-hierarchical-cache` in any launcher) [FH grep of scripts/sgl].
- Evidence for: GB300 PD prefill: HiCache ratio 1.2, write_back, direct IO, page_first_direct; "prompt hit rate reaches 0.966
  (theoretical 0.971)" after device radix prefixes aged out under turn bursts [2H IX §4, #4595]. llying: UMBP host tier 428 GB,
  0.568 of the 0.980 hit comes from host [FH via BASELINE §2]. KB: host tier on, write_back +19.3% when prefill-bound, +0.1%
  with slack; 450->50 GB/rank -9.1% (confounded) [2H skill `handoffs/hicache`]. Arithmetic: c768 = 192 sessions x ~127k ISL
  ~= 24M tokens per P rank vs ~28.6M pool; c1024 ~= 32.5M > pool [2H], so eviction starts around the tuning point.
  Code: DSv4 pool has HiCache mirroring paths [FH `mem_cache/deepseek_v4_memory_pool.py:1011,1371,2165`]; PD prefill HiCache
  other than L2 write_back is refused only by the `prefill_complete` policy [FH pd_disaggregation_hook.py:235-242].
- Risks: ROCm image path for DSv4 HiCache in PD not run by us; GTT is MemTotal/2 node-wide and pinned host pools >256 GiB
  need chunking [2H skill `handoffs/hicache`]; llying moved Engram/UMBP to HIP VMM host memory for KFD stability [2H
  llying_latest.md:59-61]; Engram host tables already pin ~2 x 94 GiB per node [2H MS].
- Alternative: P `--enable-hierarchical-cache --hicache-write-policy write_back --hicache-io-backend direct
  --hicache-mem-layout page_first_direct --hicache-size <GB/rank within DRAM budget>` (size explicit: ratio x a 0.55 pool is small).
- Verdict: **test** at c768 after measuring the P hit and evictions without it. Measure: node MemTotal / GTT, HiCache
  host-used / load-back counters, computed tokens per request.

## 7. `--chunked-prefill-size 65536`

- Resolves to 16384 per DP rank [FH `arg_groups/parallel_hook.py:344-352`; s3a10 p0 log "adjusted from 65536 to 16384"],
  `max_prefill_tokens=16384` [FH same log] = vLLM's 16384-token steps [2H vllm_pd_code.md]. GB300 uses 32768/rank
  (65536 / DP2, max-prefill-tokens 32768) [FH IX §4]. Verdict: **keep**; a 32768/rank arm is a P-compute A/B for later.

## 8. P `--max-running-requests 256` (64/rank)

- Origin: #5034 c256 colocated MRR [FH IX table]. Equal to GB300's 64/rank [FH IX §4]. At c256 P running + inflight summed
  over 4 ranks was 11.5 + 16.1 (~7/rank) [FH s3g README]. Verdict: **keep**; measure P running+inflight per rank at c768.

## 9. D `--max-running-requests = CONC` (192/rank at c768)

- vLLM D: 1024/rank, ~204 running/rank at c704 [2H vllm_pd_code.md §1.4, BASELINE §2]. Every global cap divides by DP
  [2H skill `decode-max-running-graph-bs`]. Verdict: **keep**; measure busiest-rank peak running and prealloc queue at c768.

## 10. D `--cuda-graph-max-bs-decode = CONC/4` (192)

- Ladder above 64 is step 8 to 256 [FH `arg_groups/cuda_graph_hook.py:554-558`], dense enough (KB: coarse lists cost -8.9%).
  At bs 64 the target-verify capture took 91 s and 5.52 GB [FH s3a10 d0 log]; 192 costs more (measure), but 0.55 leaves
  ~100 GiB free on D [2H]. Verdict: **keep**; measure capture time/memory in the D log.

## 11. P `--cuda-graph-max-bs-decode 128`

- P captures no decode graphs: the s3a10 p0 log has no `Capture` lines, D's has [FH]. Inert. Verdict: **keep** (harmless).

## 12. `--disaggregation-decode-extra-slots` (unset)

- Resolves to 0 when MR/DP > 32 [FH pd_disaggregation_hook.py:129-143]; rows = MR + extra [FH `mem_cache/kv_cache_configurator.py:1176-1196`].
  With MR_D = CONC the rows already cover every session if routing is balanced. GB300 uses MR < CONC with 256 extra slots so
  excess requests wait for admission instead of widening the decode step [2H IX #4673]. Verdict: **keep**; GB300-style
  "MR below CONC + extra slots" is a decode-step lever to discuss only if D step time binds at c768.

## 13. KV pool sizing vs c768

- [2H arithmetic] Needs per rank: P radix working set ~24M tokens (192 sessions x 127k) vs ~28.6M; D at vLLM's ratio
  (~116k KV tokens per running request) ~17M + transfer queue vs ~38.9M. So D KV should not bind at c768; P prefix capacity is
  at the edge at c768 and short at c1024. Measure: P `cache_hit_rate` / evictions and D `token_usage` per rank over the window.

## 14. KV record layout (missing): V4 1632.5 B vs V41 890 B per token

- [2H MS finding 3] SGLang runs the V4 record; `SGLANG_DSV4_KV_LAYOUT=v41` would cut KV bytes to ~55% (more tokens per GiB and
  fewer transfer bytes; transfer queue was deepest at c256). Caveats [FH via MS]: HIP decode fast path `swapab_attention` is
  gated on V4 bytes, so V41 takes the generic path; `v41_new` (GB300's value) raises on HIP; both roles must match.
  Verdict: **test** (correctness + D step time risk).

## 15. FOOWW (missing)

- `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1`: +5.4..+6.3% on colocated hybrid-SWA Muse [2H KB]; whether 6be0d75 reads
  it for DSv4 is not checked. Verdict: **test**, low priority (grep the env in the image first).

## Open measurements (cheapest first)
1. s3k logs: `available_bytes`, `full_token`, `swa_fixed`, `registered N buffers`, late-Triton-load free memory (P and D).
2. c768 window: P cache hit vs 0.971, P evictions, D token_usage and running per rank, D prealloc/transfer queues.
3. Node MemTotal and GTT size (HiCache budget).
