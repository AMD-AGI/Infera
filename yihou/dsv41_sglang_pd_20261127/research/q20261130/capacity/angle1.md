# Capacity angle 1: decode-side GPU KV capacity remedies in the KB vs our SGLang PD stack (DSv4.1-Flash, MI355X)

Date 2026-11-30. Scope: PD only, AgentX, throughput. Tags: [FH] read first-hand in the cited file; [2H] arithmetic/inference or a
KB claim the KB itself marks second-hand. No experiment was run for this note.

## Sources read
- Handbook skill `~/.claude/skills/pd-agentx-tuning/` (SKILL.md, references/levers-catalog.md §0-§12, handoffs listed below). It is
  byte-identical to the KB task copy `~/.cache/infera-agent-sys/knowledge/yihou/draft/tasks/pd_agentx_tuning/assets/handbook/`
  (`diff -rq` empty) [FH]. Below, `H/` = `~/.claude/skills/pd-agentx-tuning/`, `LC` = `H/references/levers-catalog.md`.
- KB search (`astk.py remote search`, 127 items): every decode-capacity hit is a `pdx-*` / `kbk-*` mirror of the same handbook
  (GLM-5.2, MI355X, SGLang). Muse material in the KB (`case-muse-agentx-colocated`, `muse-calibprof-tp4-c40-v180p1`) is colocated,
  not PD; no Kimi or DeepSeek-V4 PD capacity material exists in the KB [FH: grep of the clone]. So every remedy below is GLM-5.2
  evidence (MLA + DSA + NextN MTP, page 64, fp8 KV), not DSv4.1.
- Our stack: `mission.md`, `research/q20261130/q8_kv_cache.md` (q8), `research/q20261130/q10_queue_report_r20p3.md` (q10), packup
  `README.md`, `scripts/s3_pd_lib3.sh`, `scripts/s3_pd_p2d2r.sh`, `scripts/go_p2d2r.sh` (all under `yihou/dsv41_sglang_pd_20261127/`).

## 0. Our D state and the KB binding test (read this before any remedy)
- KB rule [FH `H/handoffs/decode-kv-capacity/README.md` "How to run" step 3-4]: capacity binds only if token usage >= 0.95 a large
  share of the time AND prealloc-wait is high AND running < what the step can serve. "High usage but most of it held by
  `#transfer-req` -> the cure is upstream (prefill speed, transfer, admission policy), not a bigger pool."
- Our P4D4 c768 runs: D prealloc queue 0 at every scrape, full usage max 0.47, running max 140 of 256/rank [FH q8 §3.1]; r20 profiling:
  ~470 of ~620 in-system requests sit in D's transfer queue, D running ~150 (37/rank), prealloc 0 [FH q10 D table]. D KV reserved for
  incoming transfers = 70 % of used full KV (r22) because allocation is `early` (at bootstrap) [FH q8 §5.2].
- P2D2 (current shape, user decision 11-30): D TP2 DP2 has 47,102,720 full tokens/rank (r23 startup) vs 92,113,152 in P4D4 [FH q8 §3];
  its in-run usage/prealloc gauges are not in the files read here -> whether D KV binds in P2D2 is not established by this note.

## 1. Remedies (KB) with status on our stack

Legend for "ours": used / not used / partly / unclear, with the evidence line.

### R1. Decode `--mem-fraction-static` step-up
- What: bigger D KV pool; pool is linear in the fraction (~1 % of pre-load free memory per 0.01).
- Flag: D `--mem-fraction-static 0.92 -> 0.93 -> 0.95 -> 0.96`, one notch per full-length run, with an OOR guard.
- Used on: GLM-5.2, SGLang v0.5.19-v0.5.22 ROCm, MI355X, 4+4 PP4 prefill -> DPA4 decode.
- Effect: 0.93 -> 0.95 at K3 + FP8 draft: 47,447 -> 47,957 tok/s/chip (+1.1 %, KV +4.2 %); 0.96 at C104 48,806 vs 48,204 (+1.2 %,
  unreplicated, qps flat); 0.95 at K5 + custom AR: void (HSA OOR, 2.22 GB free); 0.92 -> 0.95 on the kit -3.7 % score but qps +2.4 %
  [FH `LC` §8; `H/handoffs/decode-mem-fraction/README.md`]. ~54,700 tokens per 0.01 (v0.5.19), ~61,600 (v0.5.22) [FH decode-kv-capacity].
- Caveats: aborts come from headroom outside the pool (OOR at 2.22-7.66 GB free after capture on DPA4; survival at 2.65 GB)
  [FH `LC` §8 guard row]; re-validate after every memory-moving change; "more KV pays only if concurrency can use it" (teammate 0.85 ->
  0.92 at C176 -0.9 %, +4.1 % only after C192) [2H, KB marks second-hand].
- Ours: **partly** - D `--mem-fraction-static 0.85` [FH go_p2d2r.sh `PD_D_EXTRA="--mem-fraction-static 0.85 --swa-prefix-tails 0"`];
  D leaves 24.09 GB free after ~19 GB decode graphs [FH q8 §2]. Never stepped above 0.85 on D.

### R2. Free graph/runtime memory so R1 can go higher (MTP verify depth)
- What: shorter speculative verify -> smaller verify graphs -> more headroom.
- Flag (GLM): `--speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4` (K3) both legs.
- Effect: verify graph 10.5 -> 7.5 GB; ~4.1 GB more free after capture (11.74 vs 7.66 GB at 0.93); 0.95 then ran clean; +4.8 % score
  (step-time lever, simulated acceptance 2.99 vs 3.61) [FH `LC` §6, `H/handoffs/decode-kv-capacity/README.md` lever table row 2].
- Caveats: gain rests on simulated acceptance; real K3 acceptance 2.32-2.61 [FH `LC` §6].
- Ours: **not used** for capacity - DSpark block size 5 fixed [FH s3_pd_lib3.sh `PD_COMMON ... --speculative-dspark-block-size 5`],
  simulated acceptance 3.51 matched to vLLM [FH s3_pd_lib3.sh env]. Any change breaks MTP parity with the vLLM reference (q7).

### R3. Draft weight quantization (smaller draft footprint)
- Flag (GLM only): `SGLANG_GLM_NEXTN_MOE_PTPC=1` (draft MoE online FP8); MXFP4 draft 6.92 -> 5.07 GB.
- Effect: +1.0 % (K3), +1.4 % (K5); MXFP4 -0.3 % and disallowed by InferenceX [FH `LC` §6].
- Ours: **not used**; the env is GLM-NextN specific, no DSpark equivalent found in what I read -> unclear whether it exists for DSv4.

### R4. Collectives memory on D: custom all-reduce and `--enable-dp-lm-head`
- What: custom AR buffers and dp-lm-head are charged before KV sizing.
- Effect: custom AR off at 0.95: +148,096 tokens/rank (3,043,840 -> 3,191,936), +0.47 GB free, score +1.8 % single run (llr44 -> llr45);
  `--enable-dp-lm-head` on: -48,000 tokens/rank and -3.1 % score (llr40, rejected) [FH `H/handoffs/decode-mem-fraction/README.md`
  rows llr40, llr44->llr45; `LC` §5.2]. Custom AR on was +0.4 % (step) and kept in the best stack but garbles without the copy-in fix.
- Ours: **used (the costly side)** - `--enable-dp-lm-head` on D [FH s3_pd_p2d2r.sh `DPA=... --enable-dp-attention --enable-dp-lm-head`];
  custom AR not disabled (no `--disable-custom-all-reduce` in `PD_COMMON`) and `SGLANG_AITER_CAPTURE_COPY_IN=1` set [FH s3_pd_lib3.sh].
  Dropping dp-lm-head on D is an untested remedy for us.

### R5. `--max-running-requests` / `--cuda-graph-max-bs-decode` (cap and capture set)
- What: per-rank running cap = MR / dp; capture clipped to MR/dp. Not a KV lever (KV sized before capture: 64 -> 16 gave identical
  2,226,368 tokens twice); it moves runtime headroom only [FH `H/handoffs/decode-max-running-graph-bs/README.md`].
- Effect: MR 64 -> 96 (16 -> 24/rank) enabler (+0.4 %, bundle); coarse 11-size capture list -8.9 % (padding), freed only 0.9 GB; per-rank
  cap 64 -> 80 void (OOR) at K5, -0.3 % at K3; teammate TP8 decode graphs ~6.4 GiB, bs 32 -> 24 saves ~1.5 GiB [FH same file; 2H teammate].
- Traps: CLI value is not the effective value (read the capture log); keep MR <= graph max (eager DSA builds full-width page tables);
  MR also sizes req_to_token and metadata (2x rows) and the default extra slots [FH same file, Watch out].
- Ours: **used, sized to concurrency, not to KV** - P2D2: D `--max-running-requests $CONC` (=768 engine, 384/rank at c768) and
  `--cuda-graph-max-bs-decode (CONC+1)/2` (=384) [FH s3_pd_p2d2r.sh `PD_MR_D=${PD_MR_D:-$CONC}; PD_GBS_D=${PD_GBS_D:-$(( (CONC + 1) / 2 ))}`;
  go_p2d2r.sh sets neither]. P4D4: MR 1024 (256/rank), graph bs 256/rank [FH packup README "Final stack"; q8 §2]. Observed running
  max 140/rank (P4D4) -> the cap never bound [FH q8 §3.1]. A capture set trimmed to the observed p99 (~140-180) would free graph memory for
  R1; the size of that saving on DSv4 is not measured.

### R6. `--disaggregation-decode-extra-slots` default trap
- What: default = 2 x per-worker running when per-worker <= 32, else 0 (`pd_disaggregation_hook.py:142` in the KB's image); pushing MR past
  32/worker silently removes transfer-queue slot headroom. Code read, untested [FH decode-kv-capacity Sub-items "extra-slots"; argdiff
  48 vs 0 in `H/handoffs/analysis-toolkit/README.md:106`].
- Ours: **unclear** - flag not set anywhere in the three launch files [FH grep]; per-worker MR 256-384 > 32 -> default would be 0 if our
  image has the same rule (not read in our image).

### R7. Shorten KV residence before generation: late decode allocation `prefill_complete`
- What: D reserves nothing until P finished computing; P parks the finished request and sends the whole KV once.
- Flag: `--disaggregation-decode-allocation-policy prefill_complete` on BOTH legs; validator forces P HiCache `--hicache-write-policy
  write_back`, no decode radix/HiCache, no PP>1, no DCP; v0.5.21 validator rejects TP>1 + DP attention (one-line fix, upstream #45337)
  [FH `H/handoffs/prefill-complete-policy/items/command`].
- Effect: GLM same-node C48 A1/A2 -5.6 % / +4.4 % (sign flip), C64 10,480; teammate 2P1D C192 -4.0 % (transfer 2.6 -> 4.7 s, decode waiting
  7.6 -> 2.2/rank, running +13 %) [FH `LC` §5.4; 2H teammate]. Upstream +26.8 % only on a decode-KV-capped mixed workload [FH same].
- Caveats: KV residency moves to P (hurts P prefix cache); TTFT absorbs the whole transfer; "only consider it when decode KV is the hard cap
  and KV transfer is much faster than prefill compute" [FH prefill-complete-policy Takeaway].
- Ours: **not used** - allocation is `early` [FH q8 §3.1 "`disaggregation_decode_allocation_policy='early'`"]; D transfer queue holds 70 % of
  used D KV (r22) and ~470 requests (r20) [FH q8 §5.2, q10]. Also would force write_back vs our default write_through (q8 §4).

### R8. Decode admission caps ("runshare") and reserve knobs
- runshare v1 (cap non-running decode KV at 50 %): -3.8 %; v2 (skip + 5 s aging): -2.2 % / -0.3 % - rejected [FH `LC` §5.4,
  `H/handoffs/decode-admission-policy/README.md`]. `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8`: +0.35 % neutral-kept;
  `--num-reserved-decode-tokens` 512 cut: not worth (0.13-0.28 % of pool) [FH same].
- Ours: **not used** (no CLIP env in pd_envs [FH s3_pd_lib3.sh]); KB verdict says low value.

### R9. Router: decode pick by in-flight KV demand (R2) / request weight
- What: rank balance by tokens instead of request count, so no single D rank fills first.
- Flag: Infera router `--decode-input-demand on` (Infera PR #188); `--decode-request-weight 1000000` (PR #213).
- Effect: +6.6 % (34,288 -> 36,543, C80), TTFT p90 22.95 -> 10.04 s; +9.3 % P8D4 (node-confounded); -1.01 % where decode KV was slack
  [FH `LC` §2, `H/handoffs/router-r2-decode-demand/README.md`]. "It pays only when decode KV binds."
- Caveats: failing rank looks emptiest and attracts load; needs >1 decode DP rank.
- Ours: **not used** - `--decode-policy round_robin` with stock sglang-router [FH s3_pd_lib3.sh `pd_router`]. The Infera router fork is a
  different binary; availability in our image not checked.

### R10. Allocator reserve creep: all-rank conditional `torch.cuda.empty_cache()`
- What: patch releasing the caching-allocator reserve on every rank when free < 6 GiB, every 8 decode iterations, so a higher mem fraction
  survives load (reserve grew +15.7 GiB vs allocated +0.8 GiB).
- Patch: `H/handoffs/allocator-empty-cache/items/code/03-ec2-allrank.decode.patch` (+01 memlog) on `srt/disaggregation/decode.py` [FH items/command].
- Effect: DCP4 decode 0.85 -> 0.88 + patch: 25,941 -> 27,685 (+6.7 %, other node); without it 0.87/0.88/0.92 aborted; `expandable_segments`
  and `garbage_collection_threshold` did not help; DPA port never run [FH `LC` §8].
- Ours: **not used** (no overlay on D besides GEM utils/conn [FH s3_pd_lib3.sh PD_GEM mounts]). Only relevant once R1 hits aborts.

### R11. DCP (decode context parallel) instead of DP attention
- Flag: `--tp-size 4 --ep-size 4 --dcp-size 4` (no DPA), router DP-rank affinity off; needs PD enablement port for DSA (launch guard +
  MTP draft KV relayout) [FH `LC` §5.1, `H/handoffs/dcp-on-pd-enablement/README.md`].
- Effect on GLM: DPA beat DCP in every matched PD comparison (26,321 vs 25,197; 34,288 vs 31,076; -17.2 % twice); DCP held LESS KV than DPA
  because index-K and aux buffers replicate per DCP rank (~17 GiB/GPU), custom AR costs 14 GiB; step ~30 % slower [FH `H/handoffs/decode-dpa-vs-dcp/README.md`].
- Ours: **not used** (DPA2/DPA4) [FH s3_pd_p2d2r.sh DPA string]. KB verdict: capacity lever in theory, delivered neither capacity nor speed
  in PD on GLM. DSv4's per-token state split (compressed rows, MXFP4 indexer, SWA) would need its own sharded-vs-replicated account.

### R12. Decode-side host tier / decode HiCache / FP4 KV / page size / `--max-total-tokens` (closed doors on GLM)
- Decode HiCache: PD decode forces `disable_radix_cache` -> ChunkCache, HiCache no-op; running requests read full context each step, so host
  KV cannot raise running count [FH decode-kv-capacity "closed doors", partly 2H]. FP4 KV: DSA pool floor fp8_e4m3 on that image. Page size:
  64 forced by HIP DSA kernels. `--max-total-tokens`: can only cap. Decode host receive (`--disaggregation-decode-host-receive-threshold`) needs
  dense MHA + host-target backend [2H]. [FH `LC` §8 row "Decode HiCache, FP4 KV, page size"; decode-kv-capacity Sub-items].
- Ours: **not used** - D has no host tier, radix off [FH q8 §4]; KV fp8_e4m3, indexer already MXFP4 68 B rows, page 256 [FH q8 §1]. For DSv4
  these doors were not re-checked in our image (KB checks were GLM-specific code reads) -> **unclear** whether FP4 compressed-KV exists for DSv4.

### R13. MTP off (capacity only)
- Effect: +7.3 % decode KV at 0.85, +37.2 % with 0.97 (draft weights + draft graphs; cell unchanged); throughput trade not measured [FH decode-kv-capacity Sub-items].
- Ours: **not used** (DSpark on). Breaks MTP parity with vLLM.

### R14. KV-layout savings: DSA index-K elision
- GLM 55,224 -> 47,700 B/token (+15.5 % tokens), gated off under PD on v0.5.19/21 (both legs must agree on buffer lists), present on the
  v0.5.22 stack [FH `LC` §8 row "DSA index-K elision"].
- Ours: **unclear / likely n.a.** - DSv4 indexer exists only on 4 kv-source layers with 68 B rows (170 B/token of 1,632.5) [FH q8 §1]; no shared-
  indexer elision analogue identified. Related DSv4 delta: SGLang row 585 B vs vLLM 512 B (+12 % bytes/token) [FH q8 §1] - not a KB remedy.

### R15. Non-expert layers FP8 (ATOM `ptpc_fp8`)
- ~+11 % KV on a 4-GPU decode, ~-2 ms/step (inference, teammate); not adopted: precision + benchmark-rule compliance [FH decode-kv-capacity Sub-items, 2H].
- Ours: **not used**.

### R16. ATOM-style decode memory recipe (util 0.94 + `--max-num-batched-tokens 2048` + `AITER_REUSE_IDENTICAL_COMM_GROUPS=1`)
- ATOM ~160K -> ~198.5K KV blocks, decode-prefix cliff ~C85 -> ~C100 (official/second-hand, other engine); not reproduced on SGLang [FH `LC` §8].
- Ours: **not used**; the shared-comm-groups env is not in pd_envs [FH s3_pd_lib3.sh]; SGLang equivalent not checked.

### R17. Role-scoped `HSA_NO_SCRATCH_RECLAIM` (prefill 0, decode 1)
- Headroom guard for scratch allocations outside the allocator; code read only, no A/B [FH `LC` §8].
- Ours: **not used** on D - both roles get `HSA_NO_SCRATCH_RECLAIM=0` [FH s3_pd_lib3.sh pd_envs].

### R18. Decode prefix reuse (decode radix, context resend)
- Cuts transfer bytes (MB p50 864 -> 45) but does NOT reduce active KV of a running request; -4.0 % on GLM 4+4 (DP-rank imbalance from
  stickiness), +3.0 % / flat teammate [FH `H/handoffs/context-resend-decode-radix/README.md`].
- Ours: **not used** (D radix off [FH q8 §4]). Not a capacity remedy per the KB.

### R19. Shape: P:D ratio / decode width / instances
- Narrower decode P8D4 vs P8D8: -14.5 % untuned (decode KV-bound), +2.4 % after mem 0.90 + graph 64 + R2 (node-confounded) [2H `LC` §1].
  Wider TP per leg: no per-chip gain. More prefill than decode GPUs + DEP decode (GB300 12:8): never run on GLM [FH `LC` §1].
- Ours: P2D2 1:1 [FH s3_pd_p2d2r.sh]; P4D4 / P16D8 earlier [FH packup README]. A larger D share (P:D < 1) has **no KB evidence** as a
  capacity remedy; KB says pick the smallest number of prefill instances that does not saturate and size D by its binding resource.

## 2. Answer to the side question (D max-running-requests, from the files) [FH]
P2D2 launcher: D `--max-running-requests $CONC` (engine-wide; c768 -> 768, i.e. 384 per DP rank at DP2) and `--cuda-graph-max-bs-decode
(CONC+1)/2` (384) - `scripts/s3_pd_p2d2r.sh` lines `PD_MR_D=${PD_MR_D:-$CONC}; PD_GBS_D=...` and the `pd_start d0` line; `go_p2d2r.sh`
overrides neither. P4D4 stack: MR 1024 (256/rank), graph bs 256/rank (packup README). P side: MR 512 (`PD_MR_P=512` in go_p2d2r.sh).

## 3. Open (measurement that would settle each)
- Whether D KV binds in P2D2 at c768: per-rank `Decode batch` lines (usage, `#prealloc-req`, `#transfer-req`, running) of the r23/r24 runs.
- Graph memory per capture size on D (DSv4, DSpark 5): startup capture log + "avail mem" after last capture, with graph max 384 vs ~192.
- Whether our image has the GLM-era gates (extra-slots default, prefill_complete validator with DPA, FP4 KV for DSv4 pools): code read of
  `pd_disaggregation_hook.py`, `server_args`/arg groups and the DSv4 KV pool in `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111`.
