# Router and request placement

## Purpose

In PD-disaggregated serving, the router makes two choices for every request: a prefill worker/rank and a decode DP rank.
It posts the request to both legs. The decode then pre-allocates KV for the full input, the prefill computes the
missing prefix and sends the KV, and the decode generates. This branch covers how those two picks were configured,
what they actually did on each leg, which policies paid on GLM-5.2 AgentX, and which were rejected.

- **Bottleneck it targets:** two different ones, depending on the leg.
  - Prefill pick: prefix reuse (cache misses become new prefill compute) and the prefill queue.
  - Decode pick: decode KV capacity balance across DP ranks. A full rank makes requests wait in its pre-allocation queue
    while other ranks have room.
- **Architecture:** any PD deployment with a KV-aware router in front of DP-attention ranks. Multi-turn agentic traffic
  with high prefix reuse is the case measured here. It applies to any model family.
- **Transferability:** [agnostic]. Exact flag names are those of the Infera Rust router. The ideas are not
  router-specific: session pinning, accounting lifetimes, demand-based decode balance, and protecting the prefix.

**Takeaway for a new model (the decision guide in short).**
1. **First prove what the router sees on each leg.** Read the router startup `Config { ... }` line and the per-rank
   pick counts.
   - Our decode published no KV events, so the "kv-aware" decode pick was in effect request-count round robin. The
     decode overlap weight of 2 changed nothing (teammate code-read).
   - With only one prefill worker, every prefill-side policy (session affinity, R1) has nothing to choose
     (our code-read).
2. **Set DP-rank affinity by layout, not by habit.**
   - Prefill rank i -> decode rank i was required on rail-isolated fabrics before the Mooncake cross-rank fix.
   - It must be OFF when the two legs have different DP widths (PP prefill = one DP rank; DCP decode = DP1).
3. **Pin sessions to a prefill rank** (`--session-affinity prefill`). This was the largest router lever for multi-turn
   traffic in the teammate's runs: +12.1 % at 3P1D C144, +2.15 % output and TTFT -14 % at P8D8 C80. Turning affinity
   off in an aggregated deployment cost -70 %. Do not pin decode sessions: that made persistent hot ranks.
4. **Fix accounting lifetimes before formulas (R1).** Release the prefill reservation when the prefill response
   completes, not when decode ends.
   - +5.44 % at P8D8 C80, where prefill was the bound (teammate).
   - Noise (-1.0 %) at 3P1D C144, where decode was near saturation. Kept anyway.
5. **Balance the decode by in-flight token demand, not by request count (R2, child `router-r2-decode-demand`).**
   - +6.6 % on our PP4 + DPA4 stack at C80 (34,288 -> 36,543 tok/s/chip).
   - It pays only when decode KV binds.
6. **Avoid trading a large cached prefix for a small queue gain.** Every load-balancing prefill score tried lost:
   R4 effective work -31.3 % output; a Dynamo-style first-pick score -2.45 %. The tiered-cache directory and the
   decode hit credit gave no gain.
7. **A/B router policies with one binary and a switch.** Screen them in shadow mode first.

The 48.2k best stack (llr37 = the best-stack run, 48,204 tok/s/chip mean of 3 at C104) ran the router as:
`kv-aware` with prefill/decode overlap weights 20/2, `--session-affinity prefill` (TTL 3600 s),
`--pd-prefill-guard-release completion` (R1) and `--decode-input-demand on` (R2), with no DP-rank affinity. That is the
recipe to start a new model from.

## Tree position

- **Parent handoff:** `root`, "PD-disaggregated AgentX throughput tuning knowledge tree (distilled from GLM-5.2 on
  MI355X, SGLang + Mooncake RDMA: 20.7k -> 48.2k tok/s/chip)".
- **Child handoffs:**
  - `router-r2-decode-demand` (R2: pick the decode DP rank by in-flight input/KV demand).
- **Sub-items covered inline (section "Sub-items"):**
  - `router-kv-aware-recipe`
  - `router-dp-rank-affinity`
  - `router-prefill-session-affinity`
  - `router-r1-guard-release`
  - `router-rejected-scores`
  - `router-ab-method`
- **Cross-links (edges in tree.final.json):**
  - the node `router` itself has no edges;
  - `router-dp-rank-affinity`: `superseded-by -> cross-rank-fix`, `related -> rail-pinning`;
  - `router-prefill-session-affinity`: `trades-off -> context-resend-decode-radix`;
  - child `router-r2-decode-demand`: `found-by -> gap-analysis-vs-reference`, `pays-only-if -> decode-bound-diagnosis`,
    `relieves -> decode-dp-balance`.
- **Related nodes (not edges):**
  - `live-config-verification`: proving a router flag is live;
  - `pp-integration-pitfalls`: PP prefill needs affinity off;
  - `dcp-on-pd-enablement`: DCP decode needs affinity off;
  - `noise-replicates`: the noise band used below.

## How to run

**Knobs (Infera Rust router; launched as `python3 -m infera.server --router-backend rust ...`).**

| knob | value in the 48k stack | leg | what it does | evidence |
|---|---|---|---|---|
| `--router-policy kv-aware` | on | both | cost(rank) = -w x cached-prefix blocks + distinct active blocks + recent blocks (recent decays x0.97 per pick) | code-read (teammate) |
| `--kv-prefill-overlap-weight` | 20 | prefill | weight of prefix hits vs load; the router global default is 1.0 | code-read + startup Config line |
| `--kv-decode-overlap-weight` | 2 | decode | inert when decode publishes no KV events (decode started with `--no-enable-kv-events`) | code-read (teammate) |
| `--session-affinity prefill` (env `INFERA_SESSION_AFFINITY=prefill`) | on, TTL 3600 s (`INFERA_SESSION_AFFINITY_TTL_SECS=3600`) | prefill | pins a session to the prefill worker/rank it used last; the first pick uses the legacy score | experiment (teammate) |
| client session header | AIPerf `AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID` (newer, `x-session-id`) or `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true` (older, `X-Dynamo-Session-ID`) | client | without a session header, affinity has nothing to bind | kit README, teammate |
| `--pd-prefill-guard-release completion` (env `INFERA_PD_PREFILL_GUARD_RELEASE=completion`; default `decode`) | on | prefill accounting | R1: drops the prefill routing reservation when the prefill response body is drained | experiment (teammate) |
| `--decode-input-demand on` (env `INFERA_DECODE_INPUT_DEMAND`; older branch env `INFERA_R2_DECODE_DEMAND`) | on | decode | R2, see child `router-r2-decode-demand` | experiment (ours + teammate) |
| `--pd-dp-rank-affinity` (env `INFERA_PD_DP_RANK_AFFINITY=true/false`; bench wrapper `PD_DP_RANK_AFFINITY=1/0`) | not in the best-stack router's startup Config (off) | decode | constrains decode to the prefill's DP rank; 503 if that rank does not exist | experiment + code-read |
| `INFERA_SESSION_AFFINITY=both` | not used | both | also pins the decode rank at session start | experiment (teammate): hot ranks |
| R3 / R4 / Dynamo first score / decode hit credit (`INFERA_R3_CACHE_TIERS`, `INFERA_R4_PREFILL_WORK`, `INFERA_P_DYNAMO_SCORE`, `INFERA_R2_DECODE_HIT_CREDIT`) | off | prefill / decode | rejected or no gain (sub-item `router-rejected-scores`) | experiment (teammate) |

**Procedure (a suggested order; one variable per run against a named reference).** The checks below are a minimum
bar to keep runs meaningful, not a checklist to polish; skip what does not apply to your shape.
0. **Analyse before spending GPU hours on a new policy.** Router A/B arms are expensive (teammate: ~95 min per
   reused-engine arm). First read the pick code, count the choices each leg actually has, replay or shadow-log the
   candidate picks, and read the per-rank stage metrics (see "Open directions"). Run a GPU A/B only when that analysis
   leaves two named hypotheses that the run can tell apart.
1. **Start from the recipe.** Launch the router with the 48k-stack flags above (`items/command`, step 1). For a symmetric
   rail-isolated fabric without the Mooncake cross-rank fix, add DP-rank affinity (step 2). Otherwise leave it off.
2. **Prove every flag is live.**
   - Grep the router startup `Config { ... }` line for `router_policy`, `session_affinity`, `pd_prefill_guard_release`,
     `decode_input_demand` and the overlap weights.
   - Check the router container env (`docker inspect`) and the binary's `--help` / `strings` for each env name you rely on.
   - Several router knobs were silently dead (sub-item `router-dp-rank-affinity`).
3. **Know what each leg's pick can see.**
   - Does the decode publish KV events? If not, the decode pick is request-count based. Check: per-rank request counts
     are near-equal while per-rank KV usage is uneven.
   - How many prefill workers/ranks are there? With one, prefill policies are no-ops, so runs on them are usually
     wasted.
4. **Measure the baseline per stage and per rank.**
   - prefill queue;
   - miss tokens / cache hit rate;
   - decode `decode_bootstrap` (pre-allocation wait) per DP rank;
   - the prealloc queue and KV usage per rank;
   - TTFT p50/p90, qps and mean ISL.

   This tells which leg binds. Pick the router lever for that leg only:
   - prefill misses or migrations high -> session affinity;
   - prefill accounting stale (P queue high while P GPUs finished) -> R1;
   - decode ranks unequal in KV / bootstrap -> R2 (child).
5. **For a new policy,** first run shadow mode (log the candidate pick next to the dispatched one), then an A/B with the
   same binary and only the switch changed (sub-item `router-ab-method`).

**Decision rule.**
- Keep a router change when the score rises beyond the noise band and the stage it targets moves. Examples: P queue
  for R1; misses/hit share for affinity; per-rank `decode_bootstrap` for R2.
- Compare at a similar mix (mean ISL) and prefix hit share; note it when they differ.
- Treat a prefill score that raises miss tokens as a strong warning sign, even if it fills prefill batches or lowers
  ITL: on GLM-5.2 those were wasted recompute and a starved decode.
- If two or three router changes in a row land inside the noise band, stop tuning the router and re-diagnose the
  binding stage (see "Open directions").
- The noise band: replicates on the same node pair (4+4 cross-node, llr14 config) ±0.8 % (single-run pair up to 1.6 %) at C80, teammate ±3.5 %, node-to-node up to ~9-10 % (`noise-replicates`).

## Result

All scores are AgentX with simulated MTP acceptance 3.61 (EAGLE). Most router results are **second-hand** (teammate
campaigns), single runs, often with a node change between arms. Our own router experiments are the R2 A/B (child),
the decode-radix + decode session-pinning run, and the code-reads.

**Comparison of the branch's headline results.**

| item | change | reference | value | delta | conc | shape | date | status | evidence |
|---|---|---|---|---|---|---|---|---|---|
| child `router-r2-decode-demand` (ppda3 vs ppda1; ppda = our PP4 prefill + DPA4 decode runs) | R2 on | 34,288 tok/s/chip | 36,543 | +6.6 % | C80 | 4+4 cross-node PP4xTP1 / TP4-DPA4 | 2026-10-23 | kept | experiment (ours), single run each |
| R2 at P8D4 (teammate) | R2 on | 21,081 tok/s/GPU | 23,051 | +9.3 % | C80 | 8 P GPUs + 4 D ranks | 2026-10-10 | kept | second-hand, node change confounded |
| R2 at P8D8 (teammate) | R2 on | output 156.37 tok/s/GPU | 154.79 | -1.01 % | C80 | P8D8 | 2026-09-24 | neutral | second-hand; decode KV slack |
| prefill session affinity (teammate) | `--session-affinity prefill` on top of R1 | 19,308 tok/s/GPU (R1) | 21,639 | +12.1 % | C144 | 3P1D (3x TP4 prefill) | 2026-10-13 | kept | second-hand, single run |
| prefill session affinity (teammate) | same | output 168.70 tok/s/GPU (G0 = R1 only) | 172.33 | +2.15 % | C80 | P8D8 | 2026-09-28 | kept | second-hand, decode node differed, single run |
| session affinity off, aggregated serving (teammate) | `both` -> `off` | 32,776 tok/s/GPU | 9,694 | -70.4 % | C48 | aggregated TP4 | 2026-10-20 | rejected | second-hand |
| R1 guard release (teammate) | release at prefill completion | total 20,166.30 tok/s/GPU (A0) | 21,264.18 (G0) | +5.44 % | C80 | P8D8 | 2026-09-23 | kept | second-hand, same node and engine process, sequential |
| R1 guard release (teammate) | same | 19,503 tok/s/GPU | 19,308 | -1.0 % (noise) | C144 | 3P1D | 2026-10-13 | kept (TTFT -6 to -8 %) | second-hand |
| decode radix + decode session pinning (ours, llr12 vs llr11) | `--session-affinity both` + decode radix | 42,506 tok/s/chip | 40,814 | -4.0 % | C80 | 4+4 PP4 / DPA4 | 2026-10-24 | rejected | experiment (ours), single run; see `context-resend-decode-radix` |
| R4 effective-work prefill score (teammate) | R4 on, with R1 | output 168.70 tok/s/GPU | 115.87 | -31.32 % | C80 | P8D8 | 2026-09-24 | rejected | second-hand, cross-node vs historical G0 |
| Dynamo-style first-pick prefill score (teammate) | B1 on, with R1 + P affinity | output 172.33 tok/s/GPU | 168.11 | -2.45 % | C80 | P8D8 | 2026-09-28 | rejected | second-hand, single run |
| decode hit credit 0.5 with decode KV events (teammate) | credit 0.5 on top of R2 | total 23,051 tok/s/GPU | 22,927 | -0.5 % | C80 | P8D4 | 2026-10-12 | neutral | second-hand, single run |
| R3 tiered cache directory (teammate, shadow mode) | GPU/host tiers in the router | - | 0 of 1,139 decisions changed | - | - | P8D8 | 2026-09-24 | open (no perf run) | second-hand |
| DP-rank affinity (ours, 1P1D P4D4 DPA) | affinity on + per-GPU NIC pinning | team issue log (second-hand, earlier P8D8 2P1D shape, affinity off): 48 cross-rank failures / 600 s | 0 affinity 503s, 0 cross-rail failures at C32 and C40 | - | C32 / C40 | 1P1D P4D4 DPA | 2026-09-18 | fixed (later superseded) | experiment |

**Per-item stage effects (second-hand, teammate dimension analysis, P8D8 C80; paired request subsets).**

| change | prefill queue mean | decode wait-for-KV mean | other |
|---|---|---|---|
| R1 | 4.857 -> 2.677 s | 23.31 -> 17.46 s | selected prefill rank active blocks mean 13,046 -> 3,201 (router ledger, not physical KV); consecutive-turn prefill switch rate 14.71 % -> 10.49 % |
| R4 (on top of R1) | 2.677 -> 19.098 s | 17.46 -> 50.70 s | miss share 4.55 % -> 10.92 %; full-chunk share 66.16 % -> 95.39 %; decode running 36.62 -> 23.61 |
| prefill session affinity (on top of R1) | -25.62 % | - | miss 4.551 % -> 3.826 %; TTFT mean 7.579 -> 6.515 s; ITL 13.48 -> 14.38 ms; 490 multi-request sessions, 0 rank switches |
| Dynamo-style first score (on top of affinity) | 1.991 -> 2.483 s (+24.68 %) | 14.94 -> 16.34 s | miss 3.826 % -> 4.138 % |

`items/result/summary.json` lists every run with its notes.

## Environment

See `items/env/environment.md`. In short:
- Ours: two 8x MI355X nodes, `<prefill-node>` -> `<decode-node>` cross-node 4+4 (PP4xTP1 prefill + TP4/DPA4 decode,
  EAGLE MTP, simulated acceptance 3.61); KV over Mooncake RDMA.
- Image: `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches; the Infera Rust router is in the same image).
  Earlier 1P1D P4D4 DPA work used an SGLang v0.5.21-based image.
- Teammate campaigns: P8D8, P8D4, 3P1D, 2P1D and aggregated deployments of the same GPU type on `<cluster>`.
- Infera router PRs as written in the sources:
  - #185 (R1);
  - #186, then #188 (session affinity; #188 binds by `x-session-id` and adds R2 `--decode-input-demand`);
  - #213 (decode request weight).
- Commits: DP-rank affinity Infera 99fa0406; failed-session probe 850d555.
- Dynamo sources read: 71eb001e, ff3ac59e.

## Watch out

- **Simulated acceptance is not correctness.** All scores use `SGLANG_SIMULATE_ACC_LEN=3.61`. The 48k stack garbles
  under real acceptance (other causes, see `best-stack-garble`). No router item here was checked for output
  correctness.
- **Most numbers are second-hand single runs,** several with the decode or prefill node changed between arms (P8D8
  affinity, R4, P8D4 R2). The same delta may not reproduce on a new model.
- **A router knob can be silently dead.** Three cases on this branch:
  - The DP-rank affinity env was exported but the router binary was built without the feature; picks crossed ranks.
  - The bench launcher passed no `-e` flags into the router container.
  - The R2 env name changed between router builds: the older name `INFERA_R2_DECODE_DEMAND` occurs 0 times in a later
    router binary (`strings` count), so it would be ignored there (inference from the binary check, not tested).

  Verify from the router startup `Config` line, not from the env file.
- **Boolean parsing:** the router's clap `ArgAction::Set` accepts only `true`/`false`. The bench wrapper translates 1/0.
- **Asymmetric layouts:** DP-rank affinity pins decode DP = prefill DP. With a PP prefill (one DP rank) every request
  would land on decode rank 0. With a DCP / DP1 decode, ranks 1-3 return 503. Turn it off; an inherited
  `PD_DP_RANK_AFFINITY=0` also tripped one dryrun check.
- **Decode session pinning (`both`) creates hot ranks** because agentic contexts grow every turn:
  - teammate P8D4: one rank had 696 blocked requests and a mean allocation wait of 43.1 s;
  - ours: -4.0 % with decode radix.
- **Balanced dispatch counts do not mean balanced admission.** A request parked on a full decode rank waits there; it
  is not re-routed (teammate code-read). Measure admission waits per rank.
- **Fuller prefill batches and lower ITL can be bad signs.** Under R4 they came from recomputing evicted prefixes and
  a starved decode.
- **Free-KV gauges stay low with a prefix cache on.** Unlock, eviction, GPU-free and router guard release are four
  different events. Judge pressure by non-evictable usage and admission waits.
- **R1 and affinity add ITL.** They feed the decode faster, so the decode batch grows. For prefill affinity this was
  checked: at equal decode load the ITL was unchanged in the teammate's matched pairs (12.88 vs 12.82 ms over 203
  pairs). For R1 (3P1D, ITL p50 12.4 -> 13.8 ms) the same reading is the source's interpretation, not separately tested.
- **Open:**
  - Prefill instantaneous imbalance under affinity: in 37.04 % of 2 s samples one rank had a queue >= 4 while
    another was empty, though the cumulative miss max/min was 1.277 (teammate, P8D8). First placement of very long
    new sessions is the suggested lever; it is untested.
  - The 1-prefill-worker code path `drain_prefill_early()` is also switched by R1; it was not read.

## Open directions

GLM-5.2 router results are priors, not rules; most are second-hand single runs.
- **Not tried or not isolated:** first placement of very long new sessions (the suggested fix for the 37.04 %
  instantaneous prefill imbalance); a prefill overlap weight of 40 (proposed, never run); R3 tiered directory perf run
  (shadow only: 0 of 1,139 decisions changed); the six-class miss taxonomy with oracles (planned, not executed); R1's
  `drain_prefill_early()` path; why R1 was neutral at 3P1D (decode-saturation reading, no isolating run).
- **When the conclusion could flip (inference):** with one prefill worker, affinity and R1 have nothing to choose; with
  decode KV slack, R2 was neutral (P8D8 -1.01 %); with decode KV events and real evictable decode headroom, the decode
  hit credit (-0.5 % here, prior-turn KV mostly evicted) could pay; a low prefix-reuse workload removes the case for
  weight 20 and pinning; a different engine version changes the request-weight fit (~180k vs ~1,046k tokens).
- **If router levers stall,** re-diagnose with `decode-bound-diagnosis`, then consider `shape-pd-ratio-instances`,
  `deployment-shape`, `decode-dpa-vs-dcp`, `decode-kv-capacity`, `prefill-spf` or `async-cpu-tier`.
- **Cheap analysis before a GPU run on a new model:**
  - Code (LSP/serena on the Infera Rust router): `policy.rs` cost and pick (`Policy::pick_at_rank`, `record_dispatch`,
    `on_request_started`), `ActiveGuard::take_first`, `routing_experiments.rs` (`drain_prefill_early`); Dynamo
    `mark_prefill_completed_if_booking` for a separate prefill-complete lifecycle.
  - PRs/issues: Infera #185 (R1), #186/#188 (session affinity, R2), #213 (decode request weight); Dynamo
    71eb001e / ff3ac59e and the published GLM-5.2 AgentX recipes (`gh search prs/issues` on the router repo).
  - Traces/metrics: router startup `Config` line, per-rank pick counts vs per-rank KV usage, shadow `decision_id`
    logs, miss tokens per turn, prefill queue and per-rank `decode_bootstrap` samples (per 2 s, not whole-hour CV).
  - Decisive / unnecessary: one prefill worker or a shadow log with ~0 changed decisions makes a prefill-policy run
    unnecessary; equal per-rank KV with equal counts makes R2 unnecessary; uneven per-rank KV and bootstrap waits at
    equal counts make the R2 A/B worth running.

## Sub-items

### router-kv-aware-recipe: what the KV-aware router actually does per leg

- **Cost model (teammate code-read of the Infera router `policy.rs`):**
  `cost(rank) = -overlap_weight x cached_prefix_blocks + distinct_active_blocks + recent_blocks`.
  - Prefix hits are the longest contiguous cached prefix.
  - Active blocks are deduplicated hashes in the router's own ledger, not physical KV.
  - `recent_blocks` decays x0.97 per pick, not per unit of wall-clock time.
  - A high-hit rank wins when W > dLoad / dHits.
  - The weights are in blocks, not time-calibrated. The bench defaults are P = 20, D = 2; without them the router
    global default is 1.0. A P weight of 40 was proposed but never run.
- **Decode leg without KV events (teammate code-read, Infera router 19a6c1d2):**
  - A decode started with `--no-enable-kv-events` has `kv_block_size=None`, so request blocks are empty.
    `on_request_started` returns early, and `record_dispatch` charges `UNKNOWN_COST_BLOCKS=1.0`, decayed per pick.
  - The decode pick is therefore effectively request-count round robin. In the teammate's P8D8 trace all 21,151
    decode picks had zero blocks.
  - P8D4 example: per-rank requests 2,004 / 1,979 / 2,002 / 2,005, while KV occupancy was 80 / 73 / 66 / 66 %.
  - The decode overlap weight of 2 had no effect. This is what R2 (child) replaces.
- **Prefill leg with one worker (our code-read):** R1 changes only load accounting. With one prefill worker it cannot
  change the prefill pick, and prefill session affinity has nothing to choose. This applies to our 1P1D PP4 shape.
  Their measured gains come from multi-worker shapes.
- **The best-stack router Config (our router startup line, llr24 run of the same stack family):**
  - `router_policy: "kv-aware"`, `pd_prefill_guard_release: Completion`, `session_affinity: Prefill`,
    `session_affinity_ttl_seconds: 3600`, `decode_input_demand: On`;
  - `kv_prefill_overlap_weight: Some(20.0)`, `kv_decode_overlap_weight: Some(2.0)`;
  - `breaker_failure_threshold: 3`, `request_max_retries: 1`;
  - no breaker-open events in the llr37 router logs.
- **A public recipe audit (teammate, official sources):** the published GLM-5.2 AgentX Dynamo + SGLang recipes use
  - `router-mode=kv` with router session affinity TTL 3600 s (TensorRT-LLM variant: no KV events, TTL 14400 s);
  - decode `disable-radix-cache=true`; decode overlap credit 0;
  - no overload thresholds.

  Session affinity was the piece missing from the comparison. This is a recipe read, not a run.
- **Two decisions, not one (teammate code-read):** the router picks which decode rank. Decode admission then decides
  whether that rank can accept now: request slots, metadata slots, a KV budget for the full input. A capacity
  shortfall parks the request in that rank's queue; it is not an error and not re-routed. Admission stays necessary
  because router state lags and arrivals are bursty.

### router-dp-rank-affinity: prefill rank i -> decode rank i

- **Why it existed (ours, 2026-09-18):** in a symmetric DPA deployment on rail-isolated NICs, the KV-aware router
  picked prefill and decode DP ranks independently. Cross-rank handoffs (e.g. P7 -> D0) then sent KV across rails and
  failed. Team issue log (second-hand): 48 real failures in 600 s, all cross-rank, 31 of them P7 -> D0, same-rank 0.
  After the first failure the whole Mooncake session was blacklisted.
- **The fix:**
  - Infera 99fa0406 adds `Policy::pick_at_rank`. Decode is constrained to the prefill's effective DP rank, and the
    router returns 503 rather than crossing.
  - Effective rank = target dp_rank, else worker dp_rank, else 0 when dp_size == 1. The prefill pick is unchanged.
  - We ported it as patch 01 (Rust) plus patch 02 (bench wiring with the 1/0 -> true/false translation).
  - Result: C32 and C40 ran with 0 affinity 503s and 0 cross-rail failures (1P1D P4D4; 20,711.1 tok/s/chip at C40,
    the campaign's starting point).
  - Router affinity and per-GPU NIC pinning were both required (`rail-pinning`).
- **Superseded:** the teammate's Mooncake cross-rank fix (dest-local rail, dest-pinned HCA, `MC_IB_TIMEOUT=18`) made
  affinity-off shapes work: transfer failures 51 -> 0, +5.6 % (`cross-rank-fix`). The 48k stack runs with affinity
  absent from the router Config.
- **Must be OFF for asymmetric layouts (our code-read):** PP prefill (one DP rank); DCP4 decode (DP1) or DP2 decode
  behind a DP4 prefill. Set `INFERA_PD_DP_RANK_AFFINITY=false` / `PD_DP_RANK_AFFINITY=0`. The decode is then picked
  by policy, and the request carries `disagg_prefill_dp_rank`.
- **Dead-knob history:**
  - The launcher passed no `-e` flags to the router container (fixed by patch 02).
  - A router image built from a branch without the patch ignored `PD_DP_RANK_AFFINITY=1`. The teammate found it with
    `docker inspect`, `ps` of the real router command, `--help` / `strings` on the binary, and pick logs showing
    P2 -> D3.

### router-prefill-session-affinity: pin sessions where reuse pays

- **Mechanism (teammate experiment):** the router binds each session (client session header) to a prefill worker/rank
  with an idle TTL of 3600 s; the first pick uses the legacy score.
  - 3P1D C144: kv-aware load scoring had drifted sessions across 12 prefill ranks. Cache share went from 88 % to
    94 % (theory 96.4 %), prefill new compute -42 %, TTFT p90 48.5 -> 24.4 s.
  - The cost was ITL p90 25.2 -> 30.2 ms.
- **ITL attribution (teammate, P8D8):** the ITL rise is explained by a larger decode batch.
  - Matched pairs at equal decode load: 12.88 vs 12.82 ms.
  - Within one run, by decode running count, for 32K-128K inputs: <= 16 -> 8.32 ms, 16-32 -> 11.15, 32-48 -> 13.97,
    48-64 -> 16.25, > 64 -> 18.44 ms.
- **Do not pin the decode:**
  - `both` chose the decode rank only at session start. Growing agentic contexts kept one rank saturated: P8D4 dp3 had
    696 blocked requests and a mean allocation wait of 43.1 s, while dp1 had 66.
  - Unpinning the decode plus more decode KV gave +9.5 % (21,081 vs 19,259). Two changes ran together, second-hand.
  - Ours: decode radix + `both` was -4.0 %.
- **Rule:** pin where cache reuse pays (prefill). Let the KV-capacity-bound leg rebalance per request.

### router-r1-guard-release: release prefill accounting at prefill completion

- **Implementation (patch read):** originally one `ActiveGuard` covered prefill and decode until the decode stream
  ended, so the prefill looked busy while the decode generated.
  - R1 adds `ActiveGuard::take_first` and moves the prefill entry into the prefill-drain task.
  - The guard is dropped after the prefill HTTP body (or NATS terminal frame) is fully drained; headers alone do not
    release it.
  - The env is read once (OnceLock), so both A/B arms use one binary. Default `decode` = old behaviour.
  - Without R1, P accounting stays until decode ends. Example from the source: prefill done at t = 3 s, guard released
    at t = 15 s.
- **Measured (teammate):**
  - P8D8 C80, prefill-bound: +5.44 % total, TTFT mean -23.13 %, P queue mean -44.89 %.
  - With prefill KV 3.4M: output +6.31 %, TTFT p90 -40.94 %.
  - 3P1D C144: -1.0 % (noise) with TTFT -6 to -8 %. The saved TTFT pushed more requests into an already near-saturated
    decode (ITL p50 12.4 -> 13.8 ms).
- **Rule:** accounting fixes help only when the accounted side binds. Judge by TTFT and decode concurrency, not by
  throughput alone.
- **Four different events (teammate code-read):**
  - P unlock: KV turns evictable, still resident and hittable.
  - Eviction: pages reclaimed.
  - Decode release: request KV freed at the end of output.
  - Router guard drop: routing accounting only.

  Capacity = non-evictable + evictable + free.

### router-rejected-scores: prefill scores that trade prefix for balance

| policy | what it scored | result | why it lost (as measured) |
|---|---|---|---|
| R4 effective work | in-flight effective input + this request's input - prefix hit tokens, replacing weight 20 | output -31.32 %, TTFT mean 7.58 -> 26.93 s, miss 4.55 % -> 10.92 % | 388 matched pairs (5.8 %) with > 32K extra miss made 77.7 % of new misses; 4,400 pairs with unchanged cache still queued 2.73 -> 19.68 s; token cost not time-calibrated; reservations do not shrink with chunk progress |
| Dynamo-style first score (B1) | Dynamo 71eb001e default prefill cost (GPU hit credit 1, host 0.75), first pick/rebind only | output -2.45 %, prefill queue +24.68 % | 1,548 first-request pairs carried 92.9 % of net new misses; 30 pairs with > 32K extra miss gave 71.1 %; avg -74 ms queue on first turn vs +522 ms on later turns |
| R3 tiered directory | per-tier (GPU/host) cache directory, host weight 0..1 | shadow: 0 of 1,139 decisions changed | host-only candidates up to 12,608 tokens never beat the GPU-hit rank; no perf run |
| decode hit credit 0.5 | with decode KV events, subtract 0.5 x cached prefix tokens on the decode | -0.5 % (23,051 -> 22,927) | decode evictable cache median 0.52M tokens (5.5 % of 9.51M): prior-turn KV mostly evicted before the next turn; 18.8 % hit blocks seen by the router, 11.5 % realized |

- **Rule (from these):** in high prefix-reuse traffic, a lost large prefix costs more than a short queue. Before
  accepting a score, check miss tokens. Judge prefill efficiency by completed work per miss token.
- **Planned, not executed (teammate):** a six-class miss taxonomy with oracles, to prove misses are avoidable before
  tuning affinity or capacity. Classes: first access, placement loss, retention loss, directory/hash mismatch, slow
  tier not redeemable, duplicate computation.
- **Not run (teammate judgement, inference):** reserving prefill share for short requests. It only moves the wait,
  and delayed long requests hold pre-allocated decode KV longer. (Shortest-prefill-first was later measured positive
  elsewhere: `prefill-spf`.)

### router-ab-method: how to A/B a router policy

- **Shadow mode:** every new mode was built as `off|shadow|on`. Shadow keeps the legacy dispatch and logs per-candidate
  costs with a `decision_id` (target `infera_router::routing_experiments`).
  - Shadow must not change I/O ordering. One R4 shadow bug early-drained prefill bodies and had to be fixed.
  - A high "would differ" rate is not a gain estimate: R2 shadow differed in 824 of 1,139 decisions (72.34 %).
  - Silence candidate logs in scored runs with `RUST_LOG=info,infera_router::routing_experiments=warn`.
- **Protocol (teammate plan, second-hand):**
  1. Screen with unit/lifecycle tests (exactly-once release on normal end, transport failure, decode drop before
     prefill completes), event replay, input-length reconciliation and shadow logs.
  2. Then one A/B per surviving candidate: same binary + switch, restart P/D each round, same nodes where possible,
     fixed capacity, chunk, concurrency, dataset revision, seed and warm-up.
  3. Primary metric declared beforehand: effective output tok/s/GPU, success rate, TTFT p50/p90/p99, ITL. Total tok/s
     includes hit input and is not the sole criterion.
  4. Gains from truncated output, more failures or preempted windows do not count. One run = a candidate conclusion
     only.
  5. Later the user accepted node-to-node error and stopped re-running baselines.
- **Cost of an arm (teammate, measured):** a reused-engine arm took 94 min 51 s; the window was 60 min. Releasing
  HiCache GPU memory took 29 min 44 s (later up to ~35 min). Engine reuse saves 30-35 min per switch, but a rollback
  arm costs 95-101 min.
- **Weight calibration:** fit decode step time `ms = a + b x busiest_requests + c x busiest_ctx(M) + ...`. The ratio
  b/c is the token-equivalent of one request.
  - SGLang v0.5.21 at C176: ~170-190k tokens.
  - v0.5.22 at C88 (R^2 0.863): ~1,046,000 tokens.

  Refit after an engine upgrade. This feeds the R2 request-weight extension (child).
- **Staging (teammate plan):** change one layer per stage and freeze the winner: router score -> engine cache ->
  routing affinity -> kernel backend -> topology.

## Mechanism (evidenced)

- **Lifecycle, second-hand code-read:**
  1. The router posts to both legs.
  2. The decode pre-allocates the full input KV after admission and returns bootstrap info.
  3. With `optimistic_prefill_attempts=0`, the prefill queues the request only after that bootstrap.
  4. The prefill sends KV per chunk; the decode commits it on transfer success.
  5. Without R1, the router guard is released only when the client stream ends.

  Every router lever acts on one of these waits.
- **What is not established:** why R1 was neutral at 3P1D beyond the decode-saturation reading. The source states that
  reading; there is no isolating experiment.

## Sources

- Pack-up 1p1d-samerail-c32-c40 (2026-09-18): README "the finding that mattered"; patches 01 (router DP-rank affinity) and
  02 (bench wiring) with notes.
- Patch inventory (2026-10-27): INDEX i01-i07.
- Pack-up ppda-pp4-dpa4-kf (2026-10-23): gap-vs-reference C80 analysis (1-worker router policies).
- Pack-ups dcp4-pd and dcpx-xnode-dcp4decode (2026-10-22): layout notes (affinity off for DCP).
- Pack-up ppdc-pp4-dcp4 (2026-10-23): harness config (affinity forced off for PP/DCP).
- Pack-up llrepro-c96-bottleneck (2026-10-26): llr24 router startup Config line.
- Teammate kit inside the teammate DCP kit pack-up (2026-10-22): kit README (router row, session header note), engine
  up script (router launch line).
- Team issue register §3.1 (cross-rank failures).
- Teammate reports (second-hand):
  - P8D8 tracing scheduling Q&A, hypotheses, recovery-and-findings, router A/B plan, cache-tier support (2026-09-22/24);
  - P8D8 adaptive R1 results, Dynamo source audit, time-cost comparison, R1 patch;
  - R1/R4 4K report and summary; router R2/R3/R4 branch README, review and observation;
  - router capacity campaign B1 result and P-score review; router follow-up recipe audit;
  - session-affinity performance, ITL analysis, capacity-and-cache, next-experiment plan (2026-09-28);
  - P8D4 optimization §2, §6, §8 (2026-10-10/12);
  - 3P1D RESULT §3 (2026-10-13); aggregated TP4 README b4 (2026-10-20);
  - 1P1D decode-balance RESULT (2026-10-22); experiment summary and dimension analysis (2026-10-08);
  - upstream PR notes for R1 and session affinity.
