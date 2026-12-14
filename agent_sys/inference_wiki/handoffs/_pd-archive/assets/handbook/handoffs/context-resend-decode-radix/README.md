# Whole-context re-send each turn; decode radix / prefix reuse

## Purpose

This node covers two linked things in PD-disaggregated serving of a multi-turn agentic workload (AgentX):

1. The pitfall. When the decode leg keeps no prefix cache, every turn of a session ships the **entire context KV**
   from prefill to decode. That holds even when the prefill hits 95 % of the prompt in its own radix/HiCache. Decode
   also has to pre-allocate and hold the full context. On GLM-5.2 `kv_transfer_total_mb` averaged **7.3-8.1 GB per
   request at every concurrency**. Prefill cache hits saved recompute only.
2. The lever. Decode-side prefix reuse means turning on the decode radix cache with
   `--disaggregation-decode-enable-radix-cache`. Decode then matches its own tree, reports `decode_prefix_len`, and
   prefill sends only the suffix. Getting this to pay requires three things:
   - (a) the engine must allow it together with speculative decoding (MTP/EAGLE);
   - (b) the router must send each session's next turn back to the **same decode DP rank**;
   - (c) the stickiness must not unbalance the DP-attention ranks, which step in lockstep.

Transferability: **[agnostic idea; arch:MTP blocks it on stock SGLang <= v0.5.21; arch:DSA has an extra per-token
state to check]**.

Takeaway for a new model:
- First check whether your decode leg silently runs without a prefix cache. Under MTP the launcher and engine may
  drop it without an error.
- Size transfer bandwidth and decode KV by the **full context per in-flight request**, not by the uncached tokens.
- Decode prefix reuse reliably cuts transfer bytes. On our stack the transfer MB p50 went 864 -> 45.
- It does **not** reduce the active KV a running request needs.
- On GLM-5.2 it did not raise throughput:
  - our 4+4 stack: -4.0 %, single run, from DP-rank imbalance caused by session stickiness;
  - teammate's runs: +3.0 % at P4D4 C40 and flat at P8D8 C80 (single runs, second-hand);
  - teammate's P8D4: dropping decode stickiness for load balance (plus more decode KV, same run) gave +9.5 % while
    decode reuse fell 35.3 % -> 14.0 % (second-hand, confounded).
- It only pays when routing can keep both locality and balance, and when decode has spare KV to keep old prefixes
  alive.

## Tree position

- Parent handoff: `kv-transfer` — KV transfer (Mooncake over RDMA / HIP IPC).
- Ancestors: `root` (PD-disaggregated AgentX throughput tuning knowledge tree).
- Child handoffs: none.
- Inline sub-items: none declared in the tree. The detail atoms are covered under `## Sub-items` below:
  - whole context sent;
  - prefill hit does not shrink decode KV;
  - evictable radix counted as available;
  - DSA indexer full transfer;
  - opt-in patch mechanics.
- Cross-links (edges):
  - `blocked-by -> spec-cache-interactions`: the owner of the fact that EAGLE/MTP disables decode radix and decode
    HiCache.
  - `trades-off -> router-r2-decode-demand`: demand-based decode rank picking. Session stickiness overrides it.
  - `trades-off -> decode-dp-balance`: sticky sessions create hot DP ranks that gate lockstep steps.
- See also (not an edge): `transfer-metric-semantics`. In llr12 the transfer latency p50 was still 1.37 s at a 45 MB
  p50 payload.

## How to run

The commands are in `items/command`. The placeholders are `${MODEL_DIR}`, `${IMAGE}`, `${PREFILL_NODE}`,
`${DECODE_NODE}` and `${WORK}`.

### Knobs

| Knob | Leg | What it does |
|---|---|---|
| `--disaggregation-decode-enable-radix-cache` | decode | Decode keeps a radix tree. It sends `decode_prefix_len`, which prefill uses as `start_send_idx`. Default False. |
| `SGLANG_EXPERIMENTAL_DECODE_RADIX_SPEC=1` | decode env | Only needed on SGLang bases that reject the flag with a spec algorithm (the v0.5.19 base `a9fb1c3238`). Needs the teammate's patch 01 (`items/code/`). Allows EAGLE/NEXTN with `--speculative-eagle-topk 1` only. |
| `--enable-kv-events --kv-events on` (+ `--kv-events-bind`, `--kv-snapshot-port`) | decode | Decode publishes BlockStored/BlockRemoved so the router sees decode prefixes. In Infera, KV events on the decode with the mooncake backend auto-append the radix flag (code read). |
| `--session-affinity both` (router CLI) / `INFERA_SESSION_AFFINITY=both` (teammate harness env) | router | Pins a session's decode target, including its DP rank, until the session has been idle for the TTL (3600 s idle). Without `both`, the decode DP pick ignores prefix overlap (code read). |
| `INFERA_R2_DECODE_HIT_CREDIT=<w>` (router build at Infera commit `c8b0069f`) | router | Alternative to stickiness. The R2 demand cost subtracts `w x cached prefix tokens on that rank`. Tested at w = 0.5 (second-hand). |

### Procedure (guidance; one variable per run against a named reference)

The steps are a minimum bar to save GPU hours and tokens, not a checklist to polish; skip what does not apply to
your base. The correctness smoke (step 5) is the one to keep.

1. **Analyse before spending GPU hours.** This lever costs a full perf run and a correctness smoke. First do the cheap
   analysis in `## Open directions` (code read of the guard / send path / router, upstream issues, the transfer
   share of TTFT and the decode evictable pool on your current stack). Run only if the result says transfer binds
   and decode has spare KV, or if the run can discriminate between named hypotheses.
2. **Diagnose the re-send.**
   - Check that the decode really runs without a prefix cache. Read the decode `server_info`
     (`disable_radix_cache`, `disaggregation_decode_enable_radix_cache`) or the decode log line "Radix cache is
     disabled for decode server".
   - Compare the prefill histogram `kv_transfer_total_mb` with the ISL. If the bytes track the full ISL while the
     prefill hit is high, the whole context is being re-sent.
3. **Check the guards for your base.**
   - On SGLang v0.5.19 (`a9fb1c3238`) and v0.5.21 (`11b1fb21de`) the PD hook rejects the flag with any speculative
     algorithm (code read). There you need patch 01 plus the env. Patch 01 was written against `a9fb1c3238`;
     whether it applies cleanly to v0.5.21 was not checked (unverified).
   - In the v0.5.22-based image we used (SGLang `e9b22a0818`), the check accepts EAGLE natively (code read). Infera
     PR #210 (PD example rebase to v0.5.22) notes the opt-in patch is a no-op on that base.
   - Also check for these rejections: `prefill_complete` allocation policy, hisparse, the fake backend, and hybrid-SWA
     models. The SWA double-ownership bug is fixed upstream in sglang #40857 (merged to main 2026-10-14; it also allows EAGLE/EAGLE3 with decode radix, so on
     bases after that merge no local opt-in patch is needed for EAGLE/EAGLE3).
   - Under DP attention the flag only warns "EXPERIMENTAL ... Requires prefix-aware DP rank routing".
4. **Enable it as one feature with two flags.** Add the decode radix flag and the router `--session-affinity both`
   together (or a balance-aware alternative, see step 7). After launch, confirm it is live:
   - the router startup `Config {...}` line shows `session_affinity: Both`;
   - the decode log shows "EXPERIMENTAL: Radix cache is enabled for decode server".
5. **Correctness smoke with real acceptance before the perf run** (correctness hazard: reused prefixes carry
   unverified per-request state). Leave the simulated acceptance unset.
   - Multi-turn probe: a second request sharing about 11k tokens of prefix should hit on decode (router log "hit
     169/170 blocks"); after a decode-only flush it should hit 0.
   - GSM8K with **fixed** few-shot. Random few-shot shares almost no prefix and does not exercise reuse.
   - Token-by-token equality is not a valid criterion: in the teammate's probe two control requests without decode
     reuse already differed; the differing requests landed on different DP ranks (cross-rank numerics suspected,
     not verified).
6. **Perf run.** Use the same concurrency, duration and warm-up as the reference. Useful reads:
   - prefill `kv_transfer_total_mb` p50/p90 and `kv_transfer_latency_ms`;
   - decode reuse (router decode hits, or an overlay log of `l1_prefix_len` / `decode_prefix_len`). Decode
     `cached_tokens` is seeded with prefill's count and mostly hides decode hits;
   - **per-DP-rank** `#running-req`, token usage and prealloc-queue fraction;
   - `decode_bootstrap` p90 (the prealloc wait);
   - "Eviction insufficient" warnings;
   - TTFT p50/p90, TPOT, qps, ISL and output length (the closed-loop mix drifts by more than 3 %).
7. **Decision guide.**
   - Keep it if the score beats the reference beyond the noise band (>= 1.6 % on our stack) **and** the
     per-rank running/prealloc stays balanced.
   - If transfer bytes fall but one rank runs hot, the router policy, not the cache, is the blocker. Try a hit-credit
     or demand-aware policy rather than pure stickiness, or unpin the decode (affinity on prefill only) and accept
     the lower reuse (teammate P8D4: +9.5 %, second-hand and confounded).
   - If decode KV is near full (resident about 95 % and the evictable pool small), reuse will mostly miss, because old
     prefixes are evicted before the next turn. Spend the effort on decode capacity instead.

## Result

Status: **rejected on our stack**, with a single run at -4.0 %. On the teammate's stacks it was neutral (second-hand).

The evidence comes in three kinds:
- **experiment:** our llr11/llr12 pair and the teammate's runs;
- **code-read:** the protocol, the admission rules and the router;
- **second-hand:** the teammate's notes and the published ATOM numbers.

### A. Our stack, cross-node 4+4, C80 (llr series, 2026-10-24)

The setup:
- `llr11` is the reference: the teammate's 4+4 kit plus the kernel team's decode kernels, decode custom AR, decode
  `SGLANG_OPT_USE_TOPK_V2=false`, decode mem 0.93 and prefill `--pp-async-batch-depth 1`.
- Prefill is PP4 x TP1 on GPU4-7 of `<prefill-node>`. Decode is TP4/DP4 DP-attention with EAGLE 5/1/6 on GPU4-7 of
  `<decode-node>`.
- 8 RDMA rails, AgentX C80, 3600 s.
- Simulated acceptance 3.61, so there is **no correctness claim**.
- Score = total tok/s per GPU over 8 GPUs.

`llr12` = `llr11` + decode `--disaggregation-decode-enable-radix-cache` + router `--session-affinity both`.

| run | change | score | delta | qps | ISL | TTFT p50/p90 s | TPOT ms | KV xfer latency p50/p90 s | status | evidence |
|---|---|---|---|---|---|---|---|---|---|---|
| llr11 | reference | 42,506 | — | 2.797 | 120.6k | 3.65 / 9.52 | 16.1 | 1.54 / 3.85 | reference | experiment |
| llr12 | + decode radix + `--session-affinity both` | 40,814 | **-4.0 %** | 2.712 | 119.4k | 3.78 / 13.69 | 16.4 | 1.37 / 3.72 | rejected | experiment |

Server-side histograms (from each run's `hist.json`):

| metric | llr11 | llr12 |
|---|---|---|
| prefill `kv_transfer_total_mb` avg / p50 / p90 | 1457.7 / 864.5 / 3657.5 | 764.8 / **44.6** / 2757.5 |
| prefill `kv_transfer_latency_ms` p50 / p90 | 1544.8 / 3852.3 | 1367.4 / 3720.6 |
| decode `decode_bootstrap` (prealloc wait) avg / p90 s | 0.876 / 1.189 | 1.926 / **6.473** |
| decode `decode_transferred` p50 / p90 s | 3.386 / 9.022 | 3.39 / 9.422 |
| decode TTFT p90 s | 9.289 | 13.856 |
| prefill_forward p50 / p90 s | 1.658 / 4.214 | 1.613 / 4.413 |

Per decode DP rank (steady-state window, `bneck`):

| rank | llr11 running mean | llr11 prealloc frac>0 | llr12 running mean | llr12 prealloc frac>0 | llr12 gen tok/s |
|---|---|---|---|---|---|
| DP0 | 10.8 | 0.18 | 12.5 | 0.16 | 802 |
| DP1 | 11.4 | 0.15 | 13.0 | 0.13 | 829 |
| DP2 | 11.4 | 0.17 | **8.3** | **0.42** | 547 |
| DP3 | 11.0 | 0.16 | 10.4 | 0.28 | 661 |

Reading:
- Reuse works mechanically: the transfer MB p50 fell about 19x.
- Sticky sessions unbalanced the ranks. llr11 ran 10.8-11.4 per rank. In llr12, DP2 sat at 8.3 running with prealloc
  waits 42 % of the time.
- The prealloc wait p90 rose 1.19 -> 6.47 s, the TTFT p90 rose 9.52 -> 13.69 s and the score fell 4.0 %.
- The prefill hit stayed 0.964 in both runs.
- Noise: our measured run-to-run spread is >= 1.6 % (llr14 vs llr14r). This is a single run (n = 1). The -4.0 %
  exceeds that band but is unreplicated.
- Correctness was not checked.

### B. Teammate results (second-hand; other node pairs, SGLang v0.5.19 base `a9fb1c3238` + patch 01)

| date | shape | runs | reference | value | delta | status | note |
|---|---|---|---|---|---|---|---|
| 2026-09-24 | P4D4 TP4/DP4 DPA both legs, prefill HiCache on, `PD_DP_RANK_AFFINITY=1`, sim acc 3.61, C40, 3600 s | A ChunkCache vs B decode radix (opt-in env + decode KV events) | A 166,229 total tok/s (20,779 /GPU) | B 171,279 (21,410 /GPU) | +3.0 % | neutral (single run each) | Gain on the TTFT side: decode waits for transfer about 1.1 s/request less, prealloc wait 113 -> 68 ms. TTFT mean -3.9 % but p50/p90 slightly worse. Decode hit 89.0 % of requests / 86.4 % of blocks. |
| 2026-09-24 | same | C = B + decode HiCache (write_through, ratio 1.5) | B 171,279 | 163,539 | **-4.5 %** | rejected | ITL +6.2 %: about +1.7 ms per decode step at equal load. Belongs to `spec-cache-interactions`. |
| 2026-09-24 | GSM8K, real acceptance, B config | random few-shot / fixed few-shot | InferenceX threshold 0.9 | 0.9682 / 0.9757 strict-match | — | correctness gate passed | Fixed few-shot: 95.1 % of requests reused a decode prefix. Long-prefix accuracy and eviction pressure were not tested. |
| 2026-09-28 | P8D8, C80, sim acc 3.61 | B2 = decode radix only (no decode session affinity) | 172.33 output tok/s/GPU | 170.53 | -1.04 % | neutral | TTFT p90 12.296 -> 10.796 s (-12.2 %). Decode local reuse 23.62 % of tokens. Decode prealloc wait mean 13.65 -> 22.21 ms. |
| 2026-09-28 | same | B3 = B2 + decode session affinity `both` | B2 170.53 | 175.75 | +3.06 % | neutral (confounded) | Reuse about 91.8 %. Decode-node 8-rail RDMA rx 15.54 -> 4.89 GB/s (-68.5 %). Avg output length +2.93 %, completions only +0.13 %, so the gain is mostly output length. Export recovered after a preemption. |
| 2026-10-09 | P8D4 C80, decode radix on, decode KV events off | unpin decode (`INFERA_SESSION_AFFINITY=prefill`) + decode graph max bs 256 -> 64 + decode mem 0.85 -> 0.90 | affinity `both`: 19,259 total tok/s/GPU, decode reuse 35.3 % | 21,081, reuse 14.0 % | +9.5 % | kept (base of the next run; confounded: two changes, single run) | Ranks only partly balanced (KV occupancy 79.9 / 73.3 / 66.0 / 65.6 %). |
| 2026-10-10 | P8D4 (different decode node), decode radix on, R2 on | R2 + decode hit credit 0.5 (decode KV events on) | P8D4 + R2: 23,051 total tok/s/GPU, decode reuse 9.2 % | 22,927, reuse 11.5 % | -0.5 % | neutral | Decode ranks stayed balanced. The evictable pool median was 0.52M tokens (5.5 % of 9.51M), about one session's context, so old prefixes were evicted before the next turn. The hit only saves transfer, and the transfer tail was 583 vs 586 ms. |

The same teammate P8D4 study (second-hand, 2026-10-09/10) is a direct example of the stickiness trade-off.
- Before tuning (session affinity `both`: decode rank picked by load on a session's first turn only, then pinned;
  19,259 total tok/s/GPU, decode local reuse 35.3 %), the mean decode KV occupancy per rank was:

  | rank | dp0 | dp1 | dp2 | dp3 |
  |---|---|---|---|---|
  | KV occupancy | 67.6 % | 50.2 % | 83.4 % | 84.8 % |

  52 % of samples had the hottest rank above 90 % while the coldest was below 50 %.
- Dropping decode stickiness (`INFERA_SESSION_AFFINITY=prefill`, decode rank re-picked by load every turn) together
  with more decode KV per GPU (decode graph max bs 256 -> 64, decode mem 0.85 -> 0.90) in one run: 19,259 -> 21,081
  (+9.5 %); decode reuse fell 35.3 % -> 14.0 %. Two changes at once, so the share due to unpinning is not separated.
- Adding R2 decode-demand routing on top (on a different node pair): 23,051 tok/s/GPU, decode reuse 9.2 %. The R2
  gain is node-confounded (see `router-r2-decode-demand`).
- Net reading (inference; both steps confounded): on this stack, giving up most decode reuse for balance paid more than the reuse did.

### C. Published reference (second-hand)

ATOM's PD kit (Infera PR #209) skips the cached leading blocks in the transfer.
- Published decode prefix hit: 92.3 / 84.1 / 52.9 / 25.1 % at C56 / 72 / 96 / 112. ATOM's README says the hit falls
  once "C x prompt length outgrows the decode's KV pool".
- No throughput delta was published for reuse on vs off.
- The InferenceX 50K+ DEP points do not use decode prefix reuse.

### D. Diagnostic observation (v0.5.21, same-node 1P1D P4D4, 2026-10-19)

- `kv_transfer_total_mb` averaged 7.3-8.1 GB per request at every concurrency, about 55 KB per prompt token.
- Code read: `decode_prefix_len = 0` because the radix flag is off and is rejected with EAGLE.
- Whether the metric counts the whole sequence's pages or sums across TP ranks was **not checked in code**.

## Environment

See `items/env/environment.md`. In short:

- 8x MI355X-class GPU nodes; prefill and decode on different nodes for the llr runs.
- 8 RDMA rails, Mooncake transfer engine.
- `${IMAGE}` = SGLang v0.5.22-based ROCm image + local patches (SGLang `e9b22a0818`) for llr11/llr12. The teammate's
  runs used a v0.5.19-based image (SGLang `a9fb1c3238`) with patch 01.
- Infera router: kv-aware policy, `--decode-input-demand on` (Infera #188), session TTL 3600 s.
- Model: GLM-5.2 MXFP4 (DSA sparse attention, MLA, EAGLE MTP 5/1/6). Simulated acceptance 3.61 in all perf runs.

## Watch out

- **Silent downgrade.**
  - Stock SGLang (v0.5.19 / v0.5.21) rejects decode radix with any speculative algorithm. The guard came with sglang
    #19746 and no rationale was given.
  - Infera and the harnesses avoided the error by not appending the flag. The decode then runs ChunkCache with no
    error, no radix tree and no KV events.
  - Always read the decode `server_info` rather than trusting the launch command.
- **Prefill hit does not equal less decode work.**
  - Example: a 100K-token prompt that hits 96K on prefill computes about 4K on prefill.
  - Decode still pre-allocates and holds about 100K of KV, and prefill still sends the cached prefix plus the suffix.
- **Reuse is not capacity.**
  - Decode admission counts evictable radix entries as available (`_allocatable_token_budgets`, code read).
  - A running request needs its full context resident whether it hit or not.
  - Do not budget decode KV capacity from the reuse rate.
- **Stickiness vs balance.**
  - `--session-affinity both` pins the decode DP rank until the session has been idle for the TTL. It is idle time,
    not total time.
  - Long agentic sessions grow each turn, so a few of them can keep one rank hot.
  - Demand balancing only affects the first pick of a session (teammate's P8D4 analysis, second-hand; consistent
    with our router code read that the pinned target bypasses the demand pick).
  - On DP attention the busiest rank gates every lockstep step. This is the lockstep-DP model (inference); the llr12
    per-rank imbalance was measured, the causal link to the score loss was not isolated.
- **Version-dependent DSA indexer state.**
  - The teammate's code read of the v0.5.19 image found the main KV sent incrementally. `StateType.DSA` (indexer
    state) used `_full_kv_pages_payload()` over `[:seq_len]`, i.e. the whole prompt.
  - Our verified code read of the v0.5.22 image found index-K suffix-only on both sides (prefill.py:1573-1583,
    decode.py:1664-1674).
  - Re-check on your base.
- **Unknowns on reused prefixes.**
  - `index_share_for_mtp_iteration` seed metadata (`disaggregation/utils.py:130-138`) is carried as per-request aux
    metadata. Its validity on a decode-radix-matched prefix is UNKNOWN.
  - Draft-KV reuse correctness is an inference.
  - The fully-matched prompt (0 suffix pages) case is UNKNOWN.
  - The kernel team's decode overlay has not been validated with radix on.
- **Patch 01 has no SWA guard.** With the env set, hybrid-SWA models would hit the double-ownership bug that sglang
  #40857 fixes.
- **Transfer latency is not bandwidth here.** In llr12, `kv_transfer_latency` p50 fell only 1.54 -> 1.37 s while the
  bytes fell about 19x. The metric includes the polling / PP-consensus wait after the last chunk (code read), so
  fewer bytes need not mean lower TTFT (see `transfer-metric-semantics`).
- **Prefill compute.** Prefill still computes the full prompt; only the transfer shrinks. This is an INFERENCE: no
  compute skip on `decode_prefix_len` was found, but the PP path was not read to the end.
- **Evidence quality.**
  - All throughput numbers are single runs with simulated acceptance.
  - The teammate's B3 +3.06 % is confounded by +2.93 % output length.
  - Closed-loop AgentX mixes drift, so judge by qps, TTFT/TPOT, per-rank stats and ISL, not the score alone.

## Open directions

GLM-5.2 numbers here are priors, not rules.
- **Not tried or not isolated.** Our llr12 is n = 1; the imbalance -> score link was not isolated. A hit-credit
  router (`INFERA_R2_DECODE_HIT_CREDIT`) ran only on the teammate's P8D4 (-0.5 %, neutral), never on our stack. The
  unpinning share of the teammate's +9.5 % is not separated from the decode KV increase. Correctness with reuse on the
  v0.5.22 image + kernel overlay is unchecked (index_share seed metadata, draft KV, fully-matched prompt). DSA
  indexer-state trimming (v0.5.19) was not tested. Whether `kv_transfer_total_mb` sums TP ranks, and whether prefill
  could skip compute on `decode_prefix_len` (PP path), were not read to the end.
- **When the conclusion could flip (inference).** A stack where transfer is the binding stage (slower fabric, same-node
  HIP IPC, see `same-node-hip-ipc`); a decode with a large evictable pool (teammate P8D4: ~5.5 % of KV, about one
  session, so reuse mostly missed; ATOM's hit falls as C x prompt outgrows the pool); a decode without DP-attention
  lockstep, where stickiness cannot create a gating hot rank; a router that trades hit against load.
- **If this lever stalls**, step back to the binding stage (`bottleneck-localization`) and consider structural
  options: rank balance (`decode-dp-balance`, `router-r2-decode-demand`), decode capacity (`decode-kv-capacity`,
  `decode-capacity-closed-doors`), decode layout (`decode-dpa-vs-dcp`), P:D ratio (`shape-pd-ratio-instances`), a host
  KV tier (`async-cpu-tier`, `hicache`).
- **Cheap analysis before a GPU run on a new model/base.**
  - Read (LSP/serena): `pd_disaggregation_hook.py` (the spec guard; `_decode_radix_spec_allowed` in patch 01), decode
    `decode.py` prefix-len path and `_allocatable_token_budgets`, prefill `prefill.py` `start_send_idx` loop, every
    per-token state type in the sender (e.g. `StateType.DSA`), router `policy.rs` / `session_affinity.rs`.
  - Search upstream: sglang #19746 (guard) and #40857 (SWA fix, EAGLE allowed); Infera PRs #184, #188, #209, #210.
  - Read on the current stack: decode `server_info`, `kv_transfer_total_mb` vs ISL, transfer share of TTFT
    (`transfer-metric-semantics`), `decode_bootstrap` p90, per-DP-rank running/prealloc, evictable pool vs one
    session's context.
  - Unnecessary if transfer is exonerated as the binding stage or the evictable pool holds about one session (reuse
    will miss). Decisive if transfer dominates TTFT and decode has spare KV: then run reuse with a balance-aware policy.

## Mechanism (evidenced)

- **Prefix-length protocol** (code read, v0.5.22 image):
  - decode `decode.py:1769-1777` -> `mooncake/conn.py:2952-2960` -> prefill `prefill.py:415-428`;
  - the send loop starts at `start_send_idx` (`prefill.py:1490`);
  - the early cached-prefix send respects it too (`prefill.py:1437-1443`).
- Each DP rank has its own radix tree: "Init Unified Radix Cache" appears 4 times in the decode log.
- Finished requests' KV is checkpointed into the tree and unlocked as evictable (`common.py:395-428`). Decode-step
  allocation evicts from the tree first (`allocation.py:152-158`).
- **Router** (Infera):
  - With `decode-input-demand on`, the decode pick is the least-demand target and ignores overlap
    (`policy.rs:776-792`).
  - `--session-affinity both` pins the decode target including its DP rank, matching on `route_key` and the worker
    (`session_affinity.rs:187-203`). Demand is still booked.
  - The rank travels in the `X-Data-Parallel-Rank` header.
- Why llr12 lost: session pinning overrode demand balancing (measured per-rank imbalance). The causal chain from that
  imbalance to the score loss is consistent with the lockstep DP model but was not isolated by a separate experiment.

## Sub-items

- **Whole context sent per request** (code read, v0.5.21 `11b1fb21de`):
  - The send start is `decode_prefix_len` (`prefill.py:413-417`).
  - Decode sets it non-zero only with the radix flag (`decode.py:1408-1420`, else 0 at `1452-1455`).
  - The flag is documented as incompatible with speculative decoding (`arg_groups/fields/disagg.py:85-88`).
- **Prefill hit does not shrink decode KV** (second-hand, teammate scheduling Q&A): see Watch out.
- **Evictable radix counted as available** (code read, teammate and our verification `decode.py:2050-2059`,
  `2222-2242`). This corrects an earlier teammate claim that lower reuse consumes more capacity.
- **DSA indexer full transfer** (code read on v0.5.19; open): a candidate transfer optimization. Before trimming the
  indexer state, check:
  - the indexer cache lifecycle;
  - source/destination page alignment;
  - retry/cancel behaviour;
  - a hit-vs-flushed-decode comparison with real acceptance.
- **Opt-in patch mechanics** (code read):
  - Patch 01: SGLang `pd_disaggregation_hook.py` `_decode_radix_spec_allowed` requires the env, an algorithm in
    (EAGLE, NEXTN) and topk == 1. That makes the draft a chain, so the accepted tokens are a prefix of the draft slots
    and the committed KV is contiguous.
  - Patch 02: Infera `args.py` appends the flag under spec decoding only with the env.
  - Patch 03: the harness `DECODE_KV_AWARE=1` turns on decode KV events and passes the env when `DECODE_MTP=1`.
  - The PD hook sees the raw CLI value before NEXTN->EAGLE normalization, hence the explicit `NEXTN` in the allow list.

## Sources

- Pack-up llrepro-atomdyn-tune (2026-10-25): README results table (llr11, llr12), notes item 5, the
  `coderead_decode_radix_pp_overlap` verification (task B, 33 claims), and the llr11/llr12 `hist.json`, `bneck.txt`,
  site env and router startup line.
- Optimization ledger row 12; priority plan item 4.
- Pack-up v0521-g4tune-xfer (2026-10-20): notes section 1 and the research workflow JSON (whole context sent).
- ATOM/Dynamo vs SGLang analysis (2026-10-23): REPORT section 5.1 P1 and analysis.md item 1 (ATOM decode prefix hit).
- Teammate notes:
  - decode-kv-aware-mtp-radix (2026-09-24): ROOT-CAUSE, SOLUTION, GATE-RESULTS, PERF-AB, UPSTREAM-STATUS and patches
    01-03;
  - router-capacity-campaign (2026-09-28): B2 RESULT/COMPARISON, B3 RESULT, D-INDEXER-TRANSFER;
  - b4-align P8D4 optimization (2026-10-10): sections 1-3, 7 and 8;
  - p8d8 tracing scheduling Q&A, sections 6.3 and 8.1;
  - Infera PR #210 body.
- Weekly report 2026-10-19..26, main results.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/01-sglang-decode-radix-allow-eagle.patch` (unreleased historical overlay, diff or raw log).
- `items/code/02-infera-decode-radix-spec-opt-in.patch` (unreleased historical overlay, diff or raw log).
