# Levers catalog: every lever tried while tuning GLM-5.2 PD AgentX throughput

Current campaign procedure: [Hyperloom Forge and external AKLR KB](../../../../../forge-migration.md).
Use `agent-sys-kernel-forge` for new runs; historical tables retain original revisions.

This file lists every lever that was tried on GLM-5.2 PD-disaggregated serving for AgentX: kept, rejected,
neutral, void or still open. The campaign went from 20,711 tok/s/chip (C40, 2026-09-18) to 48,204 (mean of
3, C104, 2026-10-28). Use the catalog two ways:

1. **Priors for a new model.** First find your binding stage with `handoff:bottleneck-localization`. Then
   read only the rows whose "Applies when" matches that stage and your architecture. A lever that paid
   here paid at one bottleneck. When the bottleneck moved, the same lever was often neutral.
2. **Do not repeat dead ends blindly.** The rejected and void rows say what was measured and why the row failed;
   a row rejected at one bottleneck, shape or engine version can pay on yours. Re-open it when your evidence differs.

The catalog is a prior, not a rule book: it covers one model, one 8-GPU topology for most of the campaign and one
engine family. Rank from your own measured binding stage, and run the analysis gate (`references/tuning-flow.md`)
before a costly run. If about three kept-or-neutral one-knob rows in a row each gain less than ~2x the noise band (GLM-5.2: < ~2 %), and
every ~5 scored runs regardless, step back to a structural option
(`references/tuning-flow.md` "When progress stalls"). Structural options **not explored** on GLM-5.2:

| Option | Status on GLM-5.2 | Ref |
|---|---|---|
| P:D ratio > 1 or more instances on the 4+4 stack | never run (topology fixed at 4+4); teammate shape data second-hand | `handoff:shape-pd-ratio-instances` |
| DEP (expert-parallel) decode; EP4 vs TP4 MoE | never run; an external 12:8 DEP8 recipe on other hardware reached 63,647 (not comparable) | `handoff:shape-pd-ratio-instances`, `node:case-external-references` |
| N decode replicas of TP(4/N) behind the router | never run | `handoff:decode` |
| PP prefill vs a plain-TP prefill | never measured (PP4 compared only with an imbalanced DP-attention prefill) | `handoff:prefill-pp4-tp1` |
| Async CPU KV tier (separate-process store) | never run; HiCache load timing under PP not measured | `node:async-cpu-tier`, `handoff:hicache` |
| Decode prefix reuse with a non-DPA decode | never run (one DPA run -4.0 %) | `handoff:context-resend-decode-radix` |
| KV cache dtype / page size changes | closed on this image for GLM-5.2 architecture reasons (MLA/DSA/MTP); open for other models | section 8, `node:decode-capacity-closed-doors` |
| DCP decode with index-K sharding and the open DCP plan items | dropped after the DPA4 verdict | `node:dcp-memory-overheads`, `handoff:dcp-step-levers` |

Section 12 lists the remaining open knob-level items at machine release.

Each row cites the handoff (`handoff:<node_id>`, at `<handbook>/handoffs/<node_id>/`; `<handbook>` = the skill
directory, or `$AGENT_SYS_TASK_PACKAGE/assets/handbook` inside a task run) or a tree node without its own handoff
(`node:<node_id>`: find the row in `references/knowledge-map.md`; its content lives in the nearest ancestor
handoff). The detail, run tables and exact commands are in those files.

## Read this first (caveats that apply to every number)

- **Metric.** "tok/s/chip" is the AgentX score: total tokens (input including cache hits, plus output) per
  second, divided by all P and D GPUs. Teammate rows sometimes report *output* tok/s/GPU or node-total
  tok/s; those rows say so.
- **Simulated acceptance.** Almost every throughput number used `SGLANG_SIMULATE_ACC_LEN` (3.61 for EAGLE
  5/1/6, 2.99 for EAGLE 3/1/4). That forces the accept count, so it is timing-only and the output is
  garbled by design. The 48,204 stack **garbles under real acceptance** (`handoff:best-stack-garble`). No
  row here is a correctness result.
- **Noise.** Replicates on the same node pair (cross-node 4+4) spread ±0.8-1.6 % (C80) and ±1 % (C104). Warm runs spread ~2 % and
  fresh runs ~5 %. The same argv on another node differed by up to ~9-10 %. Most rows are single runs.
  Treat |delta| < ~1-2 % as unresolved (`node:noise-replicates`).
- **Closed loop.** The score behaves like qps x mean ISL, and the ISL mix moves with load and between
  runs (> 3 %). A lower score can hide a higher qps (`node:judge-beyond-score`).
- **Bundles.** Some steps changed several knobs at once. Those rows say "bundle" and the delta cannot be
  attributed to any one knob.

### Legend

| Field | Values |
|---|---|
| Status | **kept** (in the stack it was tested on) · **rejected** (measured worse, or worse trade-off) · **neutral** (inside noise; "neutral-kept" = left on) · **void** (run invalid: crash, no-op, confound) · **open** (prepared or not run, or result unresolved) · **fixed** (a fix that enables something; no throughput claim) · **info** |
| Evidence | **E** own experiment · **S** second-hand (teammate or another session, not re-run by us) · **O** official/external source (upstream PR table, InferenceX, ATOM) · **C** code read · **I** inference |
| Tag | `[agnostic]` · `[arch:<class>]` (MoE, MLA, DSA, MTP, DCP ...) · `[specific]` (GLM-5.2 / MI355X / SGLang-ROCm image / Mooncake-ionic) |
| Risk | **corr** correctness · **mem** memory headroom (HSA out-of-resources) · **stab** stability (hangs, faults, timeouts) · **pub** not allowed for publication (InferenceX rules: upstream image, DRAM budget) |

### Run-id glossary (internal labels; they are not hosts or people)

| Label | Meaning |
|---|---|
| `t2e` / `t2f` | v0.5.19 cross-node 1P1D P4D4, custom all-reduce on / off (09-19..20) |
| `e2g`, `q1`, `pf90`, `pf92`, `k1`, `X1`, `hc50`, `wts48`, `pc48*`, `of*` | v0.5.21 same-node 1P1D P4D4 rounds (10-10..10-18) |
| `x8p`, `x8pc`, `x8d2`, `x128p` | synthetic expert-truncation capacity probes (non-faithful model) |
| `g4x1`, `g4x2`, `g3x1` | v0.5.21 cross-node 1P1D P4D4 (OffloaderV2 group 4 / group 3), C56 |
| `dcpxN` | cross-node, TP4/DPA4 prefill -> DCP4 decode |
| `ppdcN` / `ppdaN` | PP4xTP1 prefill -> DCP4 / DPA4 decode |
| `llrN` | reproduction of a teammate's 4+4 kit plus one change per run; `llr37` = best stack (48,204 mean of 3, C104) |
| `48,713` / `48,408` | best single llr37 run / mean of the first two llr37 runs (48,713 and 48,103). Several C104 one-variable rows compare against 48,408; later rows against the 3-run mean 48,204 |
| `S1`, `S2`, `S2n` | another session's same-node kit runs (second-hand) |
| `A1` / `A2` | first (fresh) run / second (warm, scored) run on one deployment (`handoff:warm-stack-protocol`) |

---

## 0. Biggest levers at a glance

All rows are simulated acceptance. Deltas are against the immediate reference named in the detail row.
Check the Tag before ranking: an `[arch:...]` row cannot apply to a model without that architecture.

| Lever | Delta (GLM-5.2) | Where it applied | Tag | Ev | Detail |
|---|---|---|---|---|---|
| DCP KV pack fix (cached device metadata + priority stream) | +23.8 % | only with a DCP decode (pack was 91 % of send time) | [layout:DCP under PD]; mechanism [agnostic] | E | §4 |
| Prefill HiCache write_back (vs write_through) | +19.3 % | 2P1D, prefill-bound | [agnostic] | S | §3.5 |
| Custom decode kernel overlay (sparse MLA, indexer, MoE) | +18.9 % / +8.0 % | decode-step-bound DPA4 decode | [specific gfx950/GLM], pattern [agnostic] | E | §7 |
| Cross-node legs instead of same-node | +14.4 to +19.2 % (A2 vs A2 band mean) | same-node KV path slow (HIP IPC) | [agnostic] principle; numbers [specific] | E | §1 |
| Shortest-prefill-first scheduling | +15.4 % | prefill queue-bound, heavy-tail ISL | [agnostic] | S | §3.2 |
| Decode tokenizer workers 4 | +13.6 % | decode frontend CPU at 100 % | [agnostic] | S | §5.5 |
| Prefill session affinity | +12.1 % | multi-prefill, high prefix reuse | [agnostic] | S | §2 |
| PP4xTP1 prefill instead of TP4/DPA4 | +8.8 % (bundle) / +17.3 % (2 vars, S) | prefill queue and rank imbalance | [agnostic] mechanism; evidence only vs an imbalanced DP-attention prefill (PP vs plain-TP prefill never measured: an A/B lever, not a default) | E/S | §3.1 |
| Router R2 (decode pick by KV demand) | +6.6 % | decode prealloc-wait, count-based picks; needs > 1 decode DP rank / instance (no-op on a single TP decode) | [agnostic] when decode has > 1 DP rank / instance | E | §2 |
| Sender transfer-queue hashed shard | +8.2 % (DCP) / +7.5 % (same-node, not adopted) | one sender worker per DP | [agnostic SGLang PD] | E | §4 |
| MTP depth K3 instead of K5 | +4.8 % | decode step-bound; rests on simulated acceptance | [arch:MTP] | E | §6 |
| Eviction headroom E1 | +2.8 % (mean of 2) | HiCache write_back, PP0 blocked in evict | [agnostic SGLang HiCache] | S | §3.5 |
| pp-async-batch-depth 1 | +2.5 % (+7.2 % S) | PP prefill inter-step gaps | [agnostic SGLang PP] | E/S | §3.1 |

---

## 0b. Concurrency (the first-class knob)

| Lever / knob | Applies when | GLM-5.2 result (value vs ref, delta, C) | Status · Ev | Tag | Risk | Ref |
|---|---|---|---|---|---|---|
| Client concurrency `CONC` (closed-loop lanes); re-sweep after a structural win or a large capacity / step-time change | Always. The peak moved with large capacity or step-time changes; after small knobs probe one point above the peak periodically. | Peak moved C40 -> C48 -> C52 -> C56 -> C72 -> C96 -> C104. v0.5.19 P4D4: C40 19,799, C56 14,676 (-25.9 %), C96 3,028. q1: C44 21,862 / **C48 22,306** (+2.0 %) / C52 21,418 (-4.0 %). Same-node C52 23,367 vs C56 mean 21,289 (+9.8 %). g3x1: **C56 25,524** / C60 23,905 / C64 22,860. PP4+DCP4: C56 27,426 -> **C72 31,128** (+13.5 %) / C80 31,076. llr21 config: C80 43,399 (mean of 3) -> C88 44,233 (+1.9 %) -> C96 44,432 (+2.4 %). K3 stack: C96 mean 47,897 -> **C104 mean of 3 48,204** (+0.6 %; single +1.7 %) -> C108 47,322 (-1.8 % vs the C104 mean, computed) -> C112 45,668 (-6.3 % vs the 48,713 single run). Garble-free settings peak at C88 44,245. | kept (method) · E | [agnostic] | Past the knee the drop is a cliff: prefix hit collapses (93.9 % -> 11.5 %), 1800 s KV-wait timeouts, failures skew to long ISL, and ITL *improves*. C88 vs C80: TTFT p90 +75 %. | `handoff:concurrency-sweep`, `node:saturation-signatures` |
| Concurrency on a teammate P8D8 (C80 -> C112) | prefill-queue-bound | 20,116 -> 18,204 (-9.51 %); prefill queue 5.6 -> 22.4 s, decode alloc wait 0.034 -> 0.793 s | rejected · S | [agnostic] | — | `node:saturation-signatures` |

---

## 1. Deployment shape and topology

| Lever / knob | Applies when | GLM-5.2 result | Status · Ev | Tag | Risk | Ref |
|---|---|---|---|---|---|---|
| Put P and D on different nodes (RDMA rail i <-> i) instead of the same node (HIP IPC/XGMI) | The KV path decides. Same-node KV ran ~7x slower in production (transfer_kv p50 6.2-7.5 s vs 1.08-1.11 s). | C56 A2: same-node mean of 3 21,289 -> cross-node g4x1 24,362 (+14.4 %), g4x2 24,896 (+16.9 %); g3x1 25,376 (+19.2 %, bundled with OffloaderV2 G3); all confounded by node pair, decode NUMA placement and 4-7 % lower cross-node ISL. TPOT rose 12.5 -> 15.7 ms (load, not a slower step; `node:matched-load-step-time`). | kept · E | [agnostic] principle; numbers [specific] | Needs rail-correct NIC config (§4) | `handoff:shape-same-vs-cross-node` |
| Wider TP per leg (P8D8 vs P4D4) | — | P8D8 C80 19,513 vs P4D4 C40 19,799 / 20,711: no per-chip gain (uncontrolled comparison). Aggregated TP8/DP8 23,366 vs TP4 31,221 (-25.2 %, S). | rejected · I/S | [agnostic] | — | `node:shape-tp-width` |
| Narrower decode (P8D4 vs P8D8, 12 vs 16 GPUs) | Decode KV capacity has slack | Untuned 19,259 vs 22,521 (-14.5 %, decode KV-bound). Plus P-only affinity, decode graph max bs 64 and decode mem 0.90: 21,081 (+9.5 %, 2 changes). Plus R2: 23,051, +2.4 % over P8D8 on fewer GPUs (node-confounded). | kept · S | [agnostic] | Decode KV binds first | `node:shape-tp-width` |
| P:D ratio and instance count | Prefill vs decode share of the binding stage | 1P(TP4/DPA)+1D(TP8) C64 23,241 vs 2P1D C64 18,202 (+27.7 %). 1P1D C88 27,453 vs 2P1D C128 26,592 (+3.2 %). 2P1D C176 35,637. 2P(PP4)+1D C176 38,392 (+7.7 %; PP4 and prefill MTP not separated); C192 36,781 (-4.2 %). v0.5.21: 3P1D C176 30,562 vs 2P1D 28,900 (2P -5.4 %). A single PP4 prefill tops out at ~3.0 req/s. | kept/info · S | [agnostic] | — | `handoff:shape-pd-ratio-instances` |
| P:D > 1 or DEP (expert-parallel) decode on our 4+4 | Decode-bound at high C | Not run: topology fixed at 4+4 by the user. External GB300 3xPP4 prefill + DEP8 decode (12:8) reaches 63,647 at C264. | open · O | [agnostic] | — | `handoff:shape-pd-ratio-instances`, `node:case-external-references` |
| 4+4: one PP4xTP1 prefill + one TP4/DPA4 EAGLE decode, cross-node | 8 GPUs, high prefix reuse | Teammate C80 37,310 vs 2P1D C176 35,637 on 16 GPUs (+4.7 %, S). Reproduced at 37,392 (llr1). One variable at a time it reached 48,204 (+28.9 %). | kept · E/S | [specific] shape, [agnostic] recipe | The stack garbles (§9) | `handoff:shape-4plus4-pp4-dpa4` |
| Aggregated (non-PD) TP4+DPA4 instead of PD | Agentic traffic, no transfer budget | 31,605-32,228 tok/s/GPU (C48/C64, S). A prefill on one rank stalls the others (1,606 eager steps vs 984 if aligned). | info · S | [agnostic] | Session affinity off in aggregated mode -70 % (S) | `node:shape-pd-vs-aggregated` |
| Aggregated: write_back + mem 0.92 | aggregated | 30,027 -> 31,221 (+4.0 %) | kept · S | [agnostic] | — | `node:shape-pd-vs-aggregated` |
| Prefill delayer max-delay-passes (aggregated) | aggregated DPA | cap 20: -4.5 % (29,810 vs 31,221). Cap 120 + mem 0.90: 32,228 (+3.2 %, partly noise). | kept (120) / rejected (20) · S | [agnostic] | — | `node:prefill-delayer-agg` |
| `SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=1` (aggregated) | aggregated DPA | 29,307 vs 32,228 (-9.1 %); out-of-resources crashes | rejected · S | [agnostic] | mem | `node:prefill-delayer-agg` |
| Delayer piggyback patch (aggregated) | aggregated DPA | 31,004 vs 31,605 on the same node (-1.9 %). The cross-node "+6.6 %" was mostly node difference. | rejected · S | [agnostic] | — | `node:prefill-delayer-agg` |
| Prefill `--max-running-requests 16` (from an InferenceX GB300 recipe) | PD prefill | Not run (ranked "no") | open · O | [agnostic] | — | `node:prefill-delayer-agg` |
| Single-NUMA GPU quad + its NUMA-local NICs; route around node defects | Any PD node | Rule (GPU_n <-> NIC_n is NUMA-local); map GPUs by PCI address, not SMI index | info · E | [agnostic] rule, [specific] map | stab | `node:gpu-nic-numa-selection` |

---

## 2. Router and request placement

The 48,204 stack used: kv-aware routing (prefill overlap weight 20, decode 2), prefill session affinity, R1, R2,
and DP-rank affinity off (`node:router-kv-aware-recipe`).

| Lever / knob | Applies when | GLM-5.2 result | Status · Ev | Tag | Risk | Ref |
|---|---|---|---|---|---|---|
| `--router-policy kv-aware`, `--kv-prefill-overlap-weight 20 --kv-decode-overlap-weight 2` | High prefix reuse | Recipe, not A/B'd here. Without decode KV events the decode pick is a request-count round robin (all 21,151 decode picks had zero blocks). | kept · E/C | [agnostic] | — | `node:router-kv-aware-recipe` |
| PD DP-rank affinity (prefill rank i -> decode rank i; `INFERA_PD_DP_RANK_AFFINITY`) | Rail-isolated fabric *before* the cross-rank Mooncake fix | Before: 48 cross-rank failures in 600 s (S). With pinning + affinity: 0 affinity 503s and 0 cross-rail failures at C32/C40. Must be **off** for asymmetric layouts (PP prefill with one DP rank, DCP decode). The best stack runs with it off (cross-rank fix). | fixed, later superseded · E/S | [agnostic] | Silent no-op in one router build: verify from the startup Config line | `node:router-dp-rank-affinity` |
| Prefill session affinity `--session-affinity prefill` | Sessions re-use a prefix on one prefill instance | P8D8: output +2.15 %, TTFT -14 % (decode node differed). 3P1D C144: 19,308 -> 21,639 (+12.1 %). With one prefill worker it cannot change the pick. | kept · S | [agnostic] | Needs a client session header | `node:router-prefill-session-affinity` |
| Decode session pinning (`--session-affinity both`) | — | Creates persistent hot DP ranks: with decode radix, -4.0 % (llr12, §4) | rejected · E | [agnostic] | — | `node:router-prefill-session-affinity`, `handoff:context-resend-decode-radix` |
| R1: release prefill routing accounting at prefill completion (`--pd-prefill-guard-release completion`, Infera PR #185) | Prefill-bound, guard held too long | P8D8 C80: 20,166 -> 21,264 (+5.44 %; prefill queue 4.9 -> 2.7 s). 3P1D C144: -1.0 % (noise). | kept · S | [agnostic] | — | `node:router-r1-guard-release` |
| R2: decode DP rank by in-flight input/KV demand (`--decode-input-demand on`, Infera PR #188) | Decode pre-allocation wait from count-based picks; per-rank KV imbalance | Ours (C80): 34,288 -> 36,543 (+6.6 %); TTFT p90 22.95 -> 10.04 s; 8,437 of 10,056 picks changed. P8D4: +9.3 % (S, node-confounded). 3P1D C144: +3.2 % (S). P8D8 C80 (decode KV slack): -1.01 % output (S). | kept · E/S | [agnostic] when decode has > 1 DP rank / instance; no-op on a single TP decode | stab: steers load to a fast-failing decode rank (S: 37.5 % no-content, TTFT 232 s until restart) | `handoff:router-r2-decode-demand` |
| Decode request weight (`--decode-request-weight 1000000`, Infera PR #213) | DPA lockstep, imbalance in running counts | 1P1D C88: 26,462 -> 27,186 (+2.7 %), interactivity p90 +43 %. 4+8 C88: +6.9 % (not a same-deployment A/B). Not on our stack. | kept (teammate) · S | [agnostic] | Not for KV-full points (context imbalance 1.23 -> 1.52) | `handoff:router-r2-decode-demand`, `node:decode-dp-balance` |
| R2 decode hit credit 0.5 (with decode KV events) | Decode radix on | 22,927 vs 23,051 (-0.5 %) | neutral · S | [agnostic] | — | `node:router-rejected-scores` |
| R4 effective-work prefill score | — | Output 168.70 -> 115.87 tok/s/GPU (-31.3 %); misses 4.55 -> 10.92 % | rejected · S | [agnostic] | Trades a large cached prefix for a small queue gain | `node:router-rejected-scores` |
| Dynamo-style first-pick prefill score | — | -2.45 % output, TTFT +9.8 % | rejected · S | [agnostic] | — | `node:router-rejected-scores` |
| R3 GPU/host tiered-cache directory (shadow mode) | — | 0 of 1,139 decisions changed; no perf run | open · S | [agnostic] | — | `node:router-rejected-scores` |
| Router `--breaker-failure-threshold 0` | — | Not run (ranked "no") | open · C | [agnostic] | — | `node:case-rejected-ledger` |

---

## 3. Prefill leg

In PD AgentX the prefill mostly serves cached prefixes (17.9M new vs 510.8M cached tokens per hour). Its
device KV, prefix capacity and scheduling bound throughput until the decode binds (`node:prefill`).

### 3.1 Prefill parallelism (PP)

| Lever / knob | Applies when | GLM-5.2 result | Status · Ev | Tag | Risk | Ref |
|---|---|---|---|---|---|---|
| PP4 x TP1 prefill (`--tp-size 1 --pp-size 4 --disable-overlap-schedule`, `SGLANG_PP_LAYER_PARTITION=20,20,20,18`, chunk 8192) instead of TP4/DPA4 | Prefill queue-bound with DP-rank imbalance; long context | ppdc1 27,426 vs dcpx11 25,197 (+8.8 %, 7-item bundle); prefill queue p90 13.74 s (dcpx11) -> 0.14 s (ppdc1, C56). Teammate PP4 + prefill MTP C64: 23,241 -> 27,253 (+17.3 %, 2 variables). PP4 C88 29,071 vs TP4/DPA 27,453 (+5.9 %, S). The base of every 37-48k run. | kept · E/S | [agnostic] mechanism; evidence only vs an imbalanced DP-attention prefill (PP vs plain-TP prefill never measured) | One request's chunks are not pipelined; ~3 req/s per PP4 instance | `handoff:prefill-pp4-tp1` |
| PP integration fixes (non-first stage reads `config.hidden_size`; DP-rank affinity off; count TP*PP in per-GPU score) | Any SGLang PP prefill | Startup AttributeError -> PP4 starts | fixed · E | [agnostic SGLang PP] | Result JSON mislabels the topology | `node:pp-integration-pitfalls` |
| Layer split 19/19/20/20 (vs 20/20/20/18) | PP4 | 29,758 vs 30,071 (-1.0 %) | rejected · S | [specific] | — | `node:pp-lockstep-bubbles` |
| `--pp-async-batch-depth 1` | PP prefill with inter-step CPU gaps | llr10 41,453 -> llr11 42,506 (+2.5 %); PP0 1.74 -> 1.99 batch/s; TTFT p90 -16 %. Teammate prefill-bound 4+8 C112: 30,071 -> 32,235 (+7.2 %). | kept · E/S | [agnostic SGLang PP] | corr: exposes the same PP chunk-KV race as comm overlap (long-context garble); needs the teammate chunk-wait patch v3 | `node:pp-async-batch-depth` |
| `--pp-async-batch-depth 2` | — | 42,411 vs 43,043 (-1.5 %); prefill_forward p50 +22 % | rejected · E | [agnostic SGLang PP] | — | `node:pp-async-batch-depth` |
| `SGLANG_PP_COMM_OVERLAP=1` (PP tensor comm on a dedicated stream) | PP prefill | Mean of 3 at C80: 42,689 -> 43,399 (+1.7 %); TTFT p90 9-10 -> 6.6-7.2 s. Removing it at C104: 48,408 -> 41,457 (-14.4 %). | kept (unsafe) · E | [agnostic SGLang PP] | corr: **main garble cause** under real acceptance (a non-final chunk's KV is RDMA-read before the stage finishes). Patch v3: 48,360 at equal perf, 0 garbled (S). | `handoff:pp-comm-overlap`, `handoff:best-stack-garble` |
| `SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM=1` | PP + prefill MTP | AssertionError in prefill with prefill MTP (llr20b) | rejected · E | [agnostic SGLang PP] | stab | `handoff:pp-comm-overlap` |
| E4: no early send (decouple the PP ring) | PP stages 52-76 % busy, ~155-222 ms idle per step | Not measured | open · E | [agnostic SGLang PP] | — | `node:pp-lockstep-bubbles` |

### 3.2 Prefill scheduling and chunking

| Lever / knob | Applies when | GLM-5.2 result | Status · Ev | Tag | Risk | Ref |
|---|---|---|---|---|---|---|
| `--schedule-policy shortest-prefill-first` (SPF) | Prefill queue-bound; heavy-tail cold requests (one can own 49 % of busy time) | Teammate 2P1D C176: 30,659 -> 35,377 (+15.4 %); queue 10.9 -> 3.25 s. At C192: -4.7 %. In our ppdc1 7-item bundle; never ablated on llr37. | kept · S/E | [agnostic] | Starvation: TTFT max 685 s (C176), 1,182 s (C192); `hrrn` is the fallback. The +15.4 % baseline ran without prefill MTP and was later retired (`handoff:prefill-mtp-seed`). | `handoff:prefill-spf` |
| PP4 chunk 16384 -> 8192 | PP4 prefill | Teammate: 28,202 -> 29,071 (+3.1 %) | kept · S | [agnostic], values [specific] | Long cold >= 32k TTFT p90 224 s under SPF | `node:prefill-chunk-size` |
| PP4 chunk 8192 -> 16384 | — | 46,862 vs C96 mean 47,897 (-2.2 %) | rejected · E | [specific] | — | `node:prefill-chunk-size` |
| PP4 chunk 8192 -> 4096 | — | 42,225 vs 43,043 (-1.9 %; decode mem 0.92 vs 0.93). Iteration period -37 %, KV latency p50 -23 %, prefill queue grows. At decode mem 0.93 it was void (decode out-of-resources). | rejected · E | [specific] | mem | `node:prefill-chunk-size` |
| DPA prefill chunk 4K -> 8K per rank | TP/DPA prefill | 20,602 -> 19,681 (-4.47 %); TTFT p50 +25 % | rejected · S | [specific] | — | `node:prefill-chunk-size` |
| DPA prefill chunk 32768 -> 65536 (8192 -> 16384 per rank) | Hypothesis: hide offload weight loads | A1 21,092 (~-1 %); A2 crashed (HSA out-of-resources). The earlier "-9.8 %" attribution was withdrawn. | void · E | [specific] | mem | `node:prefill-chunk-size` |
| (fact) `--chunked-prefill-size` is global and divided by the DP size | DPA prefill | 32768 -> 4096 per rank at DP8 | info · E | [agnostic SGLang] | — | `node:prefill-chunk-size` |

### 3.3 Prefill device KV / prefix capacity

| Lever / knob | Applies when | GLM-5.2 result | Status · Ev | Tag | Risk | Ref |
|---|---|---|---|---|---|---|
| (diagnosis) Prefill device KV per DP rank orders the score | High prefix reuse, prefill KV-capacity bound (same-node C48) | 2.43M -> 22.3k, 2.54M -> 23.1k, 3.3-3.7M (synthetic) -> 25-26k; GPU hit 0.84 -> 0.95, TTFT 12 -> 5-6 s | info · E | [agnostic] for high prefix reuse | Regime-specific (next row) | `handoff:prefill-kv-capacity` |
| Expand prefill GPU KV 3.14M -> 3.40M tokens/rank (P8D8) | Prefill KV not binding | Output 161.66 -> 161.86 tok/s/GPU (+0.12 %) | neutral · S | [agnostic] | — | `handoff:prefill-kv-capacity` |
| Prefill `--mem-fraction-static` 0.85 -> 0.88 | Prefill KV-bound | +7.4 % KV. Bundled with decode max-running 96 (q1): 21,862 vs 21,773 (+0.4 %, other node). | kept · E | [agnostic] method | mem | `node:prefill-mem-fraction` |
| Prefill mem 0.88 -> 0.90 (pf90) | Prefill KV-bound, same-node C48 | 22,306 -> 23,127 (+3.7 %; nodes differ). Best real-model score of that phase. | kept · E | [agnostic] method | mem | `node:prefill-mem-fraction` |
| Prefill mem 0.92 (pf92) | — | A1 (fresh) 23,003 vs pf90 A1 21,859 (+5.2 %, other node); A2 lost to a node failure | open · E | [specific] | mem | `node:prefill-mem-fraction` |
| Prefill mem 0.91 on the 48k stack | — | Prepared, not run | open · I | [specific] | — | `node:prefill-mem-fraction`, `node:case-open-items` |
| Teammate: prefill mem 0.88 + HiCache 400/200 GB | 3P1D C160 | 21,161 -> 22,279 (+5.3 %) | kept · S | [agnostic] | The DSA indexer host pool adds ~23 % on top of `--hicache-size` | `handoff:prefill-kv-capacity` |
| (probe) Free weight HBM on one leg with synthetic expert truncation, plus a KV-capped control | Decide which leg's KV binds | x8p (prefill 8 experts, KV +50.8 %) 25,905 (+16.1 %); x8pc (same, KV capped back) 22,489 (+0.8 % = baseline); x128p 25,297 (+13.4 %); x8d2 (decode 8 experts, KV +32.9 %) 23,591 (+5.8 %). Verdict: prefill KV capacity, not MoE compute. | info (probe, not deployable) · E | [arch:MoE] probe, [agnostic] logic | Output is invalid by design | `handoff:capacity-probe-truncation` |

### 3.4 OffloaderV2 (stream MoE expert weights from host to buy prefill KV)

| Lever / knob | Applies when | GLM-5.2 result | Status · Ev | Tag | Risk | Ref |
|---|---|---|---|---|---|---|
| `--offload-group-size G --offload-num-in-group 1 --offload-prefetch-step 1 --offload-mode cpu` (prefill) | Prefill KV-bound MoE; spare H2D bandwidth | Each offloaded layer freed ~1.0-1.15 GB per rank, all of it to KV: G8 +6.9 %, G4 +15.6 %, G3 +21.7 %, G2 +32.9 % KV. Same-node C48 A2 vs pf90 23,127: G8 22,825 (-1.3 %; A1 +2.4 %), **G4 23,771 (+2.8 %, other node)**, G3 23,200 (+0.3 %), G2 A1 21,157 (-3.2 %). No gain vs no-offload was isolated beyond noise. | neutral (same-node) · E | [arch:MoE] | mem: transient onload buffers sit outside mem-fraction. Only cpu mode at TP>1. TBO bypasses the hook. | `handoff:offloaderv2` |
| OffloaderV2 group 3 vs group 4, cross-node C56 | — | g3x1 A1 25,524 / A2 25,376 vs G4 A1 24,976 / 24,398 and A2 24,362 / 24,896 (+2 to +4.6 %); one G3 bring-up | kept · E | [arch:MoE] | — | `handoff:offloaderv2` |
| `--offload-prefetch-step 2` | — | 21,342 vs band mean 21,289 (+0.2 %) | neutral · E | [arch:MoE] | — | `node:offload-ratio-h2d` |
| `--offload-num-in-group K>1` | — | Not used: K>1 leaves no copy-hiding window (code read) | rejected · C | [arch:MoE] | — | `node:offload-ratio-h2d` |
| Keep OffloaderV2 on the PP4 prefill | PP prefill | Dropped with the move to PP4 (not paired). Another session saw -19 % with it (S, unpaired). | rejected · S/I | [arch:MoE] | — | `handoff:offloaderv2` |
| `is_shuffled` attribute carried onto onloaded device tensors (sglang PR #45484) | aiter preshuffled MXFP4 MoE + any weight reload path | Correctness suite 23/23 at 1/8, 1/3, 1/2 and 22/23 at 1/4 with the patch. No unpatched round was run. | fixed · C/E | [arch:MoE, aiter] | corr | `node:offload-is-shuffled` |

### 3.5 Prefill HiCache (host KV tier)

| Lever / knob | Applies when | GLM-5.2 result | Status · Ev | Tag | Risk | Ref |
|---|---|---|---|---|---|---|
| `--enable-hierarchical-cache` on the prefill | Prefix working set > device KV | On vs off, P8D8 C80 1200 s: 15,519 -> 16,891 total tok/s/GPU; output +0.99 %, TTFT p90 -25.9 % (unaligned single run) | kept · S | [agnostic] | Host hits are not free (load-back) | `handoff:hicache` |
| `--hicache-size` 450 -> 360 GB/rank | — | C44: 21,773 -> 21,342 (-2.0 %); qps -1.7 % at equal ISL | rejected · E | [agnostic] | — | `node:hicache-size` |
| `--hicache-size` 450 -> 50 GB/rank | — | C40: 22,114 -> 20,112 (-9.1 %; node and build differ); computed prompt tokens +21.6 % | info · E | [agnostic] | — | `node:hicache-size` |
| `--hicache-size` 250 -> 500 GB/rank (teammate, 48k stack) | — | 48,360 -> 49,909 (+3.2 %); gain from host hits, beat unchanged | rejected · S | [agnostic] | pub: ~2.46 TB pinned = 1.64x the InferenceX host-DRAM budget | `node:hicache-size`, `handoff:hicache-evict-headroom` |
| HC300 + E1 vs E1 at 250 GB | — | 49,583 vs 49,807 (-0.4 %); largest in-budget size | neutral · S | [agnostic] | — | `handoff:hicache-evict-headroom` |
| Host size on a synthetic 8-expert model (v0.5.19) | — | 154 -> 274 GB: 23,892 -> 26,462 (+10.8 %); 450 GB 26,071 (not monotonic) | info · E | [specific] | — | `handoff:hicache` |
| `--hicache-write-policy write_back` (vs write_through) | Prefill-bound, write traffic on the critical path | Teammate 2P1D C176: 25,695 -> 30,659 (+19.3 %; new compute -21 %). Ours, PP4 + DCP4 at C56 where the prefill had slack: write_back 27,426 vs write_through 27,457 (-0.1 %, neutral). | kept · S/E | [agnostic] | `prefill_complete` forces write_back | `node:hicache-write-policy` |
| `write_through_selective` | — | C48: 21,226 vs 22,306 (-4.8 %, node/build differ). C64: collapse to 8,681 (TTFT mean 107 s). | rejected · E | [agnostic] | stab past the knee | `node:hicache-write-policy` |
| `--hicache-io-backend direct` / `--hicache-mem-layout page_first_direct` | MI355X | Prefill PP0 0.21 batch/s vs ~2.0 (queue 38); stopped early | rejected · E | [specific] | — | `node:hicache-write-policy` |
| E1: `SGLANG_EVICT_HEADROOM_TOKENS=524288` (evict with headroom; patch) | write_back with a saturated device pool; PP0 blocked ~35 % in hipEventSynchronize inside evict_for_alloc | 48,360 -> 49,807 / 49,631 (+3.0 / +2.6 %, mean +2.8 %); evictions 1.16 -> 0.11 per step; beat 381 -> 328 ms. Not on llr37. | kept · S | [agnostic SGLang HiCache] | A capped-pool gate (300K tokens) showed 4/200 garbled in both E1 and control: a pre-existing bug, not E1 | `handoff:hicache-evict-headroom` |
| E2: `SGLANG_HICACHE_NO_WRITE_FENCE=1` (D->H backup does not wait for the running forward) | — | Prepared, never run; teammate later dropped it (fence wait ~13 % of one eviction) | open · S | [agnostic], non-SWA only | corr (stream ordering) | `handoff:hicache-evict-headroom` |
| `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` | Host pool > 256 GiB per rank | Fixes a prefill memory access fault (JIT kernels translate only the base pointer of a chunked registration); pool to ~100 % with 0 faults | fixed · E | [specific ROCm/SGLang] | stab | `node:hicache-host-pool` |
| GTT host pool (sglang PR #42553) | Large pinned host pool | Fits <= 280 GB/rank (node-wide MemTotal/2); used at 260 GB/rank. Throughput benefit unverified here (+5.1 % at C8 is second-hand). | open · E/S | [specific] | — | `node:hicache-host-pool` |
| sglang PR #37152 (ROCm HiCache JIT copy widening, K-only host pool) | — | In the P8D8 image, never A/B-measured | open · E | [specific] | — | `node:hicache-host-pool` |
| Async CPU KV tier (Mooncake Store) / HiCache load timing under PP (P26) | Host tier on the critical path | Not run. ATOM: LMCache 23.3K vs Mooncake Store 48.2K at C112 (O). Store reads into HBM land as zeros on some hosts (S). | open · O/S | [agnostic] idea | corr | `node:async-cpu-tier` |

---

## 4. KV transfer (Mooncake over RDMA / HIP IPC)

On GLM-5.2 (MLA latent + fp8, ~55 KB/token, ~5-8 GB per request) the wire never bound: RDMA averaged ~8 % of
line rate. For your model, compute qps x bytes/request against the per-rail line rate before assuming the
same; a larger per-token KV cell (e.g. a bf16 GQA cache) scales the demand linearly (arithmetic, not measured
here). What bound on GLM-5.2 was sender queueing, packing, event
gating, NIC routing and same-node copy paths. Diagnose at the send boundary (`node:kv-transfer`).

| Lever / knob | Applies when | GLM-5.2 result | Status · Ev | Tag | Risk | Ref |
|---|---|---|---|---|---|---|
| Same-rail NIC pinning: per-GPU JSON `--disaggregation-ib-device` keyed by container-local index, `MC_TE_FILTERS`, `MC_GID_INDEX=1` (IPv6-only rails), router DP-rank affinity | Rail-isolated fabric (NIC_k reaches only NIC_k) | Preflight 8/16 -> 16/16 byte-verified per rail. 0 cross-rail failures at C32 / C40 and across a 13.5 h P8D8 sweep. Superseded on the final stack by the cross-rank fix. | fixed · E | [agnostic] for rail-isolated RDMA | — | `handoff:rail-pinning` |
| Cross-rank fix: Mooncake dest-local rail + dest-pinned HCA patches, `MC_ENABLE_DEST_DEVICE_AFFINITY=1 MC_ENABLE_DEST_LOCAL_RAIL=1 MC_IB_TIMEOUT=18` (Infera PR #187, Mooncake PRs #4540/#4541) | Affinity-off shapes; receive-NIC drops under PCIe write back-pressure | P8D8 C80: failures 51 -> 0; 256,452 -> 270,759 node tok/s (+5.6 %). v1 (dest-local only) 268,402 with 1,245 ACK timeouts (superseded). Enabled every affinity-off shape. | fixed · S | [agnostic] rule, [specific] patches | ~20 residual ACK timeouts per 1200 s | `handoff:cross-rank-fix` |
| `MC_IB_TIMEOUT` 18 -> 20 / 24 | — | 20: 264,555 (-2.3 %), residual timeouts unchanged. 24: stalls hit the 30 s sync timeout, 3 failures. | rejected · S | [specific] | stab | `handoff:cross-rank-fix` |
| `SGLANG_ENABLE_FAILED_SESSION_PROBE=1` (interval 30 s) | A failed session blacklists a peer and cascades | Cascade mitigation only; not measured | info · E/S | [agnostic SGLang/Mooncake] | — | `handoff:cross-rank-fix` |
| `MC_MAX_MR_SIZE=1073741824` | ionic NICs; 8-GPU decode KV buffers > 2 GiB | ionic rejects 2 GiB MRs (EINVAL); 1 GiB works | fixed · E/S | [specific Mooncake/ionic] | stab | `node:mooncake-ionic-limits` |
| `MC_NUM_QP_PER_EP=1` (one QP per endpoint) | — | Not run (two QPs hung, second-hand) | open · C/S | [specific] | — | `node:mooncake-ionic-limits` |
| `MC_DISABLE_HIP_TRANSPORT`, `MOONCAKE_DISABLE_HIP_DMABUF`, `MC_HIP_STREAM_PRIORITY` | — | Read nowhere in the built engine: their results are void | void · C | [specific] | — | `node:mooncake-ionic-limits` |
| Force same-node HIP IPC transport (`MC_TE_FILTERS=<non-existent device>`; never `MC_DISABLE_HIP=1` or `MC_USE_HIP_IPC=0`) | Same-node P and D | Works (cross-device RDMA on one host moves nothing). Production transfers ran 2.62 GiB/s per Mooncake call (4.89 GiB/s median per copy on the GPU, clean batches) vs 57-63 GB/s idle microbench. Cause open. | info · E | [specific ROCm/Mooncake] | `MC_USE_HIP_IPC=0` segfaults register_memory | `handoff:same-node-hip-ipc` |
| High-priority / more HW queues for HIP copy streams (`MC_HIP_STREAM_PRIORITY=high` patch; `GPU_MAX_HW_QUEUES=16` + `MC_HIP_NUM_STREAMS=8`) | Same-node; peer copies stall behind long kernels | Microbench: copy under a 200 ms kernel 200.6 -> 11.0 / 13.4 ms. Never run end to end. | open · E | [specific ROCm] | — | `handoff:same-node-hip-ipc` |
| Mooncake PR #4340 (HIP IPC interior registration) | Sub-allocated buffers | Interior region byte-correct; production interior registrations = 0 (latent) | fixed · E | [specific] | corr | `handoff:same-node-hip-ipc` |
| hipMemcpyAsync shim (log-only) | Diagnosis | 21,280 vs 21,289 (neutral, as intended) | neutral · E | [agnostic] tool | — | `handoff:same-node-hip-ipc` |
| Hashed-room sender transfer-queue shard (`SGLANG_DISAGGREGATION_QUEUE_SIZE=4`; local conn.py patch; upstream draft sglang PR #42163) | Each prefill DP used ONE of 4 sender workers (constant shard key under affinity or a DP1/DCP decode) | Same-node C56: 21,262 -> 22,854 (+7.5 %; transfer avg 9.98 -> 2.16 s) but TPOT +1.7 ms. Not adopted (user decision). Another node: 22,495, +5.8 % (computed across nodes, supporting only). DCP decode: 19,691 -> 21,302 (+8.2 %; KV transfer p50 21.29 -> 11.29 s), kept. Plain `room % 4`: void (stopped in A1; under 4-way DP routing it equals the DP rank, so the shard key stays constant). | kept (DCP) / rejected (DPA, user) · E | [agnostic SGLang PD] | — | `handoff:sender-queue-shard` |
| Record the non-final chunk event at launch, not after the next batch (local patch, `<OWNER>_NONFINAL_EVENT`) | Over-wait in the transfer queue | TTFT improved, no score gain (decode-bound). e2f 19,864 vs e2e 19,565 (+1.5 %; two variables; void). | neutral · E | [agnostic SGLang PD] | corr under PP (next row) | `node:transfer-event-gating` |
| Layer-group parallel transfer per chunk (`<OWNER>_XFER_PAR=k`) | — | No meaningful gain | rejected · E | [agnostic] | — | `node:transfer-event-gating` |
| D17: gate non-final PP chunk sends on the forward stream | PP prefill | Prepared, no GPU validation. The same hazard as the PP comm-overlap race. | open · C | [agnostic SGLang PP] | corr | `node:transfer-event-gating` |
| Fan-out rails for a DCP decode (both legs register all 4 NICs; sender posts on the receiver-pinned HCA; rebuilt Mooncake) | One prefill rank sends to all decode ranks (3 of 4 off-rail) | 0 transfer failures | kept · E | [agnostic] for fan-out | Without the patches, auto NIC choice failed with retry errors | `node:dcp-fanout-rails` |
| DCP pack fix: cached device metadata + priority -1 gather stream + no default-stream wait (replacement `dcp_pack.py`) | DCP decode; GPU pack was 91 % of send time (pageable H2D + default-stream wait) | 19,997 -> 24,753 (+23.8 %); 77.6 -> 0.6 ms/pack; KV transfer p50 12.29 -> 0.93 s. No-wait only: 40.9 ms/pack (void). The upstream revision (sglang PR #46819) keeps the producer wait (microbench 130.4 -> 107.5 us/call), so the e2e gain does not carry over. | kept · E | [layout:DCP under PD]; mechanism [agnostic] | corr: no-wait ordering under a PP prefill is open | `handoff:dcp-pack-fix` |
| Decode radix cache + `--session-affinity both` (send only the new suffix) | Whole context re-sent every turn | llr12: 42,506 -> 40,814 (-4.0 %); transfer MB p50 864 -> 45, but sticky sessions unbalanced the DP ranks | rejected · E | [agnostic] idea | No correctness check; DSA indexer state still sent in full | `handoff:context-resend-decode-radix` |
| Decode radix under MTP (`SGLANG_EXPERIMENTAL_DECODE_RADIX_SPEC=1`, teammate opt-in patch, EAGLE topk 1 only) | — | P4D4 C40: 166,229 -> 171,279 node tok/s (+3.0 %, neutral); GSM8K gate passed. P8D8: radix only -1.04 % output; + decode affinity +3.06 % (confounded by +2.93 % output length). | neutral · S | [arch:MTP] | Stock v0.5.19 / v0.5.21 reject decode radix with any spec algorithm; upstream main allows EAGLE/EAGLE3 since sglang #40857 (merged 2026-10-14), so on newer bases the opt-in patch is not needed (not re-tested here) | `handoff:context-resend-decode-radix`, `node:spec-cache-interactions` |
| Unpin decode sessions (prefill-only affinity) + more decode KV (P8D4) | — | 19,259 -> 21,081 (+9.5 %; 2 changes); decode reuse 35.3 -> 14.0 % | kept · S | [agnostic] | — | `handoff:context-resend-decode-radix` |
| Decode HiCache (write_through) on top of decode radix | — | 171,279 -> 163,539 (-4.5 %); ITL +6.2 % | rejected · S | [agnostic] | Rejected with MTP in stock SGLang | `node:spec-cache-interactions` |
| `--disaggregation-enable-kv-checksum` | Validation only | 13.2 s JIT on first call; 2-5 ms/request idle, up to ~200 ms behind long kernels. Keep off for perf runs. | info · E | [agnostic SGLang PD] | — | `handoff:correctness-gates` |

---

## 5. Decode leg

At C96+ the final stack is decode-bound: GPU 100 %, VRAM 287/288 GiB, KV ~0.90, prealloc-wait ~0.59
(`node:decode-bound-diagnosis`). KV capacity levers are in §8, step kernels in §7.

### 5.1 Decode layout: DP-attention (DPA4) vs decode context parallel (DCP4)

| Lever / knob | Applies when | GLM-5.2 result | Status · Ev | Tag | Risk | Ref |
|---|---|---|---|---|---|---|
| DCP4 decode (`--tp-size 4 --ep-size 4 --dcp-size 4`, no DPA; router DP-rank affinity off) instead of DPA4 | MLA/DSA decode; considered for KV capacity and long context | Same v0.5.22 stack, C56: DPA4 dpax1 26,321 vs DCP4 dcpx11 25,197 (DPA +4.5 %; DPA arm also had other decode settings). With PP4 prefill, C80: ppda1 34,288 vs ppdc4 31,076 (DPA +10.3 %; TPOT 20.0 vs 23.5 ms; one A1 each; decode mem 0.95 vs 0.88 also differ). Teammate DCP4 "plan A" 30,903 vs 37,310 (-17.2 %, S). Same-node r4 18,321 vs 22,114 (-17.2 %). DCP step ~30 % slower at equal load (55.5 vs 41.9 ms at N=24, ~180K context, mixed-mode fixed-N A/B, not PD). | rejected · E/S | [layout:DCP] (measured on MLA) | In PD the decode radix is off, so DCP's mixed-mode capacity win (non-PD: 26,277 vs 5,130) does not apply. Choose by decode output rate, not TPOT. | `handoff:decode-dpa-vs-dcp`, `handoff:case-dcp-decode-leg` |
| Port DCP to PD for a DSA/MLA model (draft-KV relayout, scoped guard relaxation) | Upstream rejects DSA DCP + PD; ROCm main with `--dcp-size>1` crashes or garbles | Correctness gate PASS eager and graph (5 requests); 27 CPU tests pass. Sharded-draft GPU path and 40-concurrent sim-off gate never run. | fixed (enablement) / open · E | [layout:DCP]; port specifics [arch:DSA] | corr | `handoff:dcp-on-pd-enablement` |
| DCP decode custom all-reduce on | attn-TP4 (DCP) decode | Decodebench: -3.5..-3.9 ms/step (33.05/43.6/53.0/59.15 vs 36.9/47.1/56.75/62.75 ms at N 8/16/24/32). PD r2 -> r4: 17,053 -> 18,321 (+7.4 %; NCCL_DEBUG also turned off). Costs 14.03 GiB/GPU: KV 9,764,352 -> 8,894,208 (-8.9 %). | kept · E | [arch:MLA/DSA] | corr (custom AR garbles elsewhere); mem. A 600 s smoke read -18.4 % (void, contradicted by the decodebench). | `handoff:dcp-step-levers` |
| `SGLANG_DSA_DCP_KEEP_KV_B_BF16=1` (q-proj replication) | DCP decode | -1.6..-1.7 ms/step at N >= 16; weights +0.34 GB/GPU; mixed AgentX 26,152 vs 26,277 (neutral) | kept · E | [layout:DCP]; GLM numbers MLA/DSA | mem | `handoff:dcp-step-levers` |
| Split DCP decode indexer, torch merge | DCP decode | +6 ms/step at 34K (N >= 16), parity at 150K | rejected · E | [arch:DSA] | — | `handoff:dcp-step-levers` |
| Split indexer with Triton sort merge | — | +2.0..+2.6 ms at 34K; -1.1 / -2.9 ms at 150K. Superseded by the radix merge. | neutral · E | [arch:DSA] | — | `handoff:dcp-step-levers` |
| Split indexer with Triton radix-select merge (`SGLANG_DSA_DCP_SPLIT_DECODE_INDEXER=1 SGLANG_DSA_DCP_SPLIT_INDEXER_TRITON=1`) | Long decode context (PD AgentX ~180-216K per request) | 200K: 50.1/62.65/72.45 -> 45.7/56.0/63.3 ms (N 16/24/32; -4.4/-6.6/-9.1 ms). 34K: +0.5..+1.5 ms. With kv_b BF16 at 180K: -13.3 %. Sim-off gate 40/40. | kept · E | [arch:DSA] | Gain only at long context | `handoff:dcp-step-levers` |
| `--dcp-comm-backend a2a` (vs ag_rs) | DCP | One collective per layer vs LSE all-gather + fp32 reduce-scatter (code read); latency not measured | kept · C | [layout:DCP] | — | `handoff:dcp-step-levers` |
| MoE EP1 vs EP4 under DCP | DCP decode | Decodebench EP1 42.2/52.9/59.8 vs EP4 45.1/54.7/61.6 ms (one pair, halves not swapped); not run e2e | open · E | [arch:MoE] | — | `handoff:dcp-step-levers`, `node:moe-kernel-roofline` |
| Infera PR #209 (ATOM recipe analysis, second-hand) DCP decode patches | — | Published step 42.77 -> ~40 ms at B40 (other engine); not reproduced on SGLang | info · O | [arch:DSA] | — | `handoff:dcp-step-levers` |
| DP2 x DCP2 hybrid decode | — | Step parity at 34K; at 131K 45.2/56.0 vs DCP4 48.1/59.6 ms (-6 %). Three DP-padding bugs fixed. Mixed-mode cache collapse and PD graph-mode garbling remain (3/200, 13/240, 27/320; eager 0/40). | rejected · E | [layout:DCP] | corr | `node:dp2-dcp2-hybrid` |
| Index-K sharding under DCP | DCP decode, index-K replicated per rank | Would save ~17 GiB/GPU (estimate); prepared, not built | open · C | [arch:DSA] | — | `node:dcp-memory-overheads` |

### 5.2 Decode collectives (DP attention)

DPA pays one all-gather and one reduce-scatter per layer: 13.4-13.7 % of verify time with custom AR off
(`node:decode-collectives`).

| Lever / knob | Applies when | GLM-5.2 result | Status · Ev | Tag | Risk | Ref |
|---|---|---|---|---|---|---|
| Decode custom all-reduce on (drop `--disable-custom-all-reduce`) | DPA4 decode, step-bound. Gain measured on DPA4 (+0.4 %) and on attn-TP4 DCP (-3.5..-3.9 ms/step); a TP decode's all-reduce share is model-specific: read it from your step profile (model-intake I6) before ranking | llr5 40,777 -> llr6 40,937 (+0.4 %); TPOT 16.5 -> 15.7 ms (-4.8 %). v0.5.19: custom AR off vs on +0.65 % at C40, -4.2 % at C56. Teammate 4+4: +0.2 % (S). With PP overlap off, turning AR off gave +1.8 % then a replicate at 37,919 (spread). | kept (unsafe) · E/S | [agnostic] idea, [specific] ROCm | corr: garbled the MTP path on v0.5.19 (0/16 coherent, accept 1.00); adds short-prompt garbles on the 48k stack. Root cause: aiter CustomAllreduce registers graph-pool tensors at capture; a copy-in fix exists (S). | `handoff:custom-ar-garble` |
| All-reduce capture copy-in (`SGLANG_AITER_CAPTURE_COPY_IN=1` + patch) | Custom AR under CUDA graphs | Aggregated DPA: 50 -> 0 garbled per 200; GSM8K 0.745 -> 0.985 | fixed · S | [specific ROCm/aiter] | — | `handoff:custom-ar-garble` |
| `--enable-aiter-allreduce-fusion`, `--enable-fused-qk-norm-rope` (kit defaults) | — | Single-server real-acceptance check: garbage together with custom AR; the responsible flag was not isolated | open · E | [specific] | corr | `handoff:sim-acceptance-waiver` |
| `ROCM_QUICK_REDUCE_QUANTIZATION=INT4` (decode) | — | 48,010 vs 48,204 (-0.4 %); activation not logged | neutral · E | [specific ROCm] | corr (accuracy unmeasured); the base image sets lossy INT8 | `node:decode-collectives` |
| QuickReduce off (prefill) | Prefill hang: ranks in different all-reduce backends | Hang fixed; prefill full chunk 1,505 -> 1,699 ms (+13 %) | fixed · S | [agnostic] rule | stab | `node:collective-backend-hazards` |
| `--enable-dp-lm-head` | — | 46,898 vs 48,408 (-3.1 %) | rejected · E | [agnostic SGLang] | — | `node:decode-collectives` |
| `--enable-dp-attention-local-control-broadcast` | — | 48,027 vs 48,408 (-0.8 %) | neutral · E | [agnostic SGLang] | — | `node:decode-collectives` |
| C4: DPA gather/reduce kernel (aiter IPC vs RCCL) | — | Not run | open · I | [specific] | — | `node:case-open-items` |

### 5.3 Decode max-running and CUDA-graph capture set

| Lever / knob | Applies when | GLM-5.2 result | Status · Ev | Tag | Risk | Ref |
|---|---|---|---|---|---|---|
| `--max-running-requests` 64 -> 96 (16 -> 24 per DP rank) | Per-rank cap binds (DP3 hit cap 16 at C44 with ~20 s waits; ran 18 at C48) | Bundled with prefill mem 0.88 (q1): 21,862 vs 21,773 (+0.4 %); enabler for C48 | kept · E | [agnostic SGLang] | The value is global / DP size and also clamps per-rank graph capture | `handoff:decode-max-running-graph-bs` |
| P8D8: raise max-running and graph max 128 -> 256 | Capture was clipped to bs 1..16 = 128/8 | Fixed coverage (code read + log) | fixed · E | [agnostic SGLang] | — | `handoff:decode-max-running-graph-bs` |
| Set max-running = graph max bs | Avoid eager full-width DSA buffers | In the DCP and later kits; not isolated | kept · S | [agnostic SGLang] | mem | `handoff:decode-max-running-graph-bs` |
| Coarse capture list (11 sizes, `--cuda-graph-bs-decode`) | Free graph memory | llr7 41,679 -> llr9c 37,990 (-8.9 %); step p50 50.5 -> 60.1 ms (padding); freed only ~0.9 GB | rejected · E | [agnostic] | — | `handoff:decode-max-running-graph-bs` |
| DCP decode graph max 128 -> 96, 13 capture sizes | DP1 (DCP) decode holds the whole batch in one group | 24,753 -> 25,197 (+1.8 %, inside ~3 % spread); +4.35 GB free; TPOT 17.7 -> 18.4 ms | neutral · E | [agnostic] | — | `handoff:decode-max-running-graph-bs` |
| Per-rank graph cap 64 -> 80 | — | K5: void (HSA out-of-resources 28 min in; 5.85 GB free after capture). K3: 46,406 vs 46,565 (-0.3 %); cap never binds (per-rank running p90 18). | neutral / void · E | [agnostic] | mem | `handoff:decode-max-running-graph-bs` |
| Graph bs 1..16 + host-side DSA graph-variant choice (skip `seq_lens.max().item()`) | — | 21,681 vs warm band mean 21,853 (inside spread) | neutral · E | [agnostic] | — | `handoff:decode-max-running-graph-bs`, `node:decode-frontend-cpu` |

### 5.4 Decode admission / allocation policy

| Lever / knob | Applies when | GLM-5.2 result | Status · Ev | Tag | Risk | Ref |
|---|---|---|---|---|---|---|
| `--disaggregation-decode-allocation-policy prefill_complete` (late decode allocation; both legs; forces prefill write_back) | Decode KV pinned during prefill queue + compute + transfer | Same-node C48 vs `early`: A1 18,225 vs 19,313 (-5.6 %), A2 20,002 vs 19,158 (+4.4 %): the sign flips. Both arms >10 % below q1 (vs q1 -10.3 %, multi-variable). C64: 10,480 (TTFT mean 82.8 s); path abandoned. Teammate C192: 32,339 vs 33,698 (-4.0 %). The upstream +26.8 % claim holds only on a decode-KV-capped mixed workload (O). | rejected · E/S | [agnostic SGLang PD] | The v0.5.21 validator rejects DP attention (one-line fix); not allowed with DCP/PP | `handoff:prefill-complete-policy` |
| "runshare" v1: cap non-running decode KV at 50 % of the pool (FIFO break) | — | C40 warm: 22,114 -> 21,271 (-3.8 %, head-of-line blocking) | rejected · E | [agnostic SGLang PD] | — | `node:runshare-inflight-cap` |
| runshare v2: skip non-fitting requests + 5 s anti-starvation | — | C56: 18,016 -> 17,611 (-2.2 %); C64: 15,108 -> 15,070 (-0.3 %) | rejected · E | [agnostic SGLang PD] | The cap fires constantly during AgentX warm-up | `node:runshare-inflight-cap` |
| `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8` | — | 42,892 -> 43,043 (+0.35 %); config mean of 3 = 42,689 | neutral-kept · E | [agnostic SGLang] | — | `handoff:decode-admission-policy` |
| Cut `num_reserved_decode_tokens` (512) / clip-max-new-tokens 4096 | — | Not worth cutting (arithmetic from measured counts) | rejected · I | [agnostic] | — | `node:decode-capacity-closed-doors` |
| Decode chunked-prefill 64 (P5) | — | Not run | open · I | [agnostic] | — | `node:prefill-chunk-size` |

### 5.5 Decode frontend and host CPU

| Lever / knob | Applies when | GLM-5.2 result | Status · Ev | Tag | Risk | Ref |
|---|---|---|---|---|---|---|
| `--tokenizer-worker-num 4` (decode) | Decode TokenizerManager at ~100 % CPU (the 3P1D plateau) | Teammate 3P1D C144: 22,238 -> 25,269 (+13.6 %). Ours (not CPU-bound), tw90 C48: A2 22,597 vs 23,127 (-2.3 %), A1 +1.7 % (opposite signs). Kept as a standing rule. | kept · S / neutral · E | [agnostic] | Not applicable when a separate frontend does tokenization (skip-tokenizer-init) | `node:decode-frontend-cpu` |
| `--detokenizer-worker-num 4` | — | 37,743 -> 37,601 (-0.4 %) | neutral · E | [agnostic] | — | `node:decode-frontend-cpu` |
| `--stream-interval 30` | Frontend CPU | 42,506 -> 42,892 (+0.9 %, inside noise) | neutral-kept · E | [agnostic] | Changes client-visible ITL granularity | `node:decode-frontend-cpu` |
| Blocking poll in the DP controller (it busy-polls at ~100 % CPU) | — | 47,402 vs 48,204 (-1.7 %; logged neutral) | neutral · E | [agnostic SGLang] | — | `node:decode-frontend-cpu` |
| Avoid decode re-tokenization (P17); API GC tuning | — | Not run. ATOM: GC +1.9 %, token ids +0.5 % at C64 (O). | open · O | [agnostic] | — | `node:decode-frontend-cpu` |
| Remove per-step `.item()` D2H syncs in EAGLE verify prep (>= 0.86 ms) | — | Not run | open · E | [agnostic SGLang] | — | `node:decode-frontend-cpu` |

---

## 6. Speculative decoding (EAGLE / NextN MTP)

Every perf number here rests on simulated acceptance. Real AgentX-like acceptance is lower: K5 2.81 greedy
/ 2.67 sampled, K3 2.61 / 2.32, against simulated 3.61 / 2.99 (`handoff:acceptance-measurement`).

| Lever / knob | Applies when | GLM-5.2 result | Status · Ev | Tag | Risk | Ref |
|---|---|---|---|---|---|---|
| MTP depth K3 (`--speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`, both legs) instead of K5 (5/1/6) | Decode step-bound | llr24 44,432 -> llr27 46,565 (+4.8 %, C96); step p50 55.3 -> 44.6 ms; verify graph 10.5 -> 7.5 GB, which later let decode mem reach 0.95 | kept · E | [arch:MTP] | corr: the gain depends on the simulated pair 2.99 / 3.61; no real-acceptance e2e comparison | `handoff:mtp-depth` |
| Draft (NextN) MoE online FP8 (`SGLANG_GLM_NEXTN_MOE_PTPC=1`) | MTP + MoE draft | K5: 44,432 -> 45,066 (+1.4 %). K3: 46,565 -> 47,014 (+1.0 %). Disables draft shared-expert fusion. | kept · E | [arch:MTP+MoE] | Quantizing the draft can lower real acceptance; publication rule for a quantized draft unknown. Re-collect untuned GEMM shapes after the change. | `node:draft-quantization` |
| Draft MoE online MXFP4 | — | 47,282 vs FP8 47,447 (-0.3 %); real acceptance 3.16-3.42 vs bf16 draft 3.55 (12 prompts); draft weights 6.92 -> 5.07 GB | neutral · E | [arch:MTP+MoE] | pub: InferenceX disallows an MXFP4 draft | `node:draft-quantization` |
| BF16 draft MoE tuning | — | aiter fused-MoE tuner has no candidate kernels (E=257) | rejected · E | [specific aiter] | — | `handoff:aiter-gemm-retune` |
| NextN draft shared-experts fusion fix (fork commit) | Draft class silently lost the fusion | Real acceptance min 2.86 vs 2.55 (one sample each, overlapping ranges); ITL ratio p50 0.997 (S): no gain claimed | neutral · E/S | [arch:MTP+MoE] | — | `handoff:model-intake` |
| `index_share_for_mtp_iteration=true` (reuse DSA top-k across draft steps; both legs) | DSA + MTP, EAGLE topk 1 | 4+4 kit: 37,392 -> 37,743 (+0.9 %), TPOT -3.4 %. Same-node C56 with the idle fix: A2 21,814 vs false 22,045 (-1.0 %), A1 +1.0 % (neutral). Same-node C40 (fresh true vs warm false): 21,383 vs 21,696 (-1.4 %), first logged "rejected", later ruled protocol-mismatched (open). v0.5.19 workaround `false` cost <= 0.3 % (bound). DCP decodebench <= 0.3 ms. Teammate aggregated -1.3 % (S). | kept · E/S | [arch:DSA+MTP] | stab: decode memory access fault without the idle-batch fix (sglang PR #45483, closed as duplicate of open #45156). Must match on both legs. The model default is already true. | `handoff:index-share-for-mtp`, `handoff:index-share-maf` |
| Prefill carries the decode's EAGLE flags (draft KV seed) | PD + MTP | Teammate cold decode: 33,793 -> 34,582 (+2.3 %); -0.8 % vs warm; k_scatter 887-3,188 -> 19-24 us per call; decode step 48.7 -> 36.5 ms. Ours (DCP, bundled with log-only stats): 21,302 -> 19,997 (-6.1 %), kept for draft-input correctness. | fixed/kept · S/E | [arch:MTP under PD] | corr: without it the decode draft reads uninitialized KV, hidden by simulated acceptance; under DCP the seed is not remapped (open) | `handoff:prefill-mtp-seed` |
| `SGLANG_SIMULATE_ACC_LEN` (3.61 K5 / 2.99 K3) | Perf runs only | Not a lever: forces the accept count. Realized gauge echoes the forced value (3.43-3.73 per rank). | info · E | [arch:MTP] | corr: hides garbling | `handoff:sim-acceptance-waiver` |

---

## 7. Kernels and kernel configs

The method behind these rows for a new model - choosing / building decode bench tools, profiling at the live batch
(time from graph ON, shapes from an eager twin, kernels counted per graph launch), operator worksets, KernelForge
campaigns, overlay integration with an engagement audit and the one-variable e2e A/B - is in
`references/kernel-profiling-and-optimization.md`; the GEMM retune procedure (harvest -> tune -> merge / mount ->
verify -> A/B, decode exact-M vs prefill bucketed, aiter merge / lookup facts) is in `references/gemm-retune.md`.
Refs below with kernel-level ids (`handoff:kf-campaign-*`, `handoff:kf-overlay-integration`,
`handoff:gemm-retune-*`) are kbk example handoffs, published as `kbk-<id>` (not under `<handbook>/handoffs/`).

| Lever / knob | Applies when | GLM-5.2 result | Status · Ev | Tag | Risk | Ref |
|---|---|---|---|---|---|---|
| Custom decode kernel overlay (sparse MLA, DSA indexer logits/top-k, MoE; sitecustomize import hooks, shape-gated, `INFERA_KERNEL_SPARSE/_INDEXER/_MOE=1`; older PD-AgentX handoffs spell them `<OWNER>_KF_*` / `LOCAL_KF_*`, which the shipped overlay does not read - confirm with its decision log lines) | Decode step-bound; non-DCP EP1 decode with TARGET_VERIFY <= 128 rows | ppda1 34,288 -> ppda2 40,780 (+18.9 %; TPOT 20.0 -> 14.2 ms). On the kit: llr3 37,743 -> llr5 40,777 (+8.0 %; step p50 70.1 -> 55.3 ms). Same-node DPA: +1..+8 % (TPOT -24 %, 4 runs each). DCP decode: 27,077 vs 27,062 (no engagement). | kept · E | [specific gfx950/GLM], pattern [agnostic] | corr: e2e real-acceptance not run; a kernel reached from a non-verify mode faulted the GPU. pub: not allowed for InferenceX. | `handoff:kf-decode-overlay`, `handoff:kf-overlay-integration` |
| DCP indexer overlay (alone, and bundled with DCP sparse) | DCP decode | sparse + indexer 25.6k vs 27.06k (-5 %); indexer-only TPOT 21.51 vs 19.44 ms. Real inputs overflow the 8,192 selector cap. | rejected · E | [specific] | corr (1-3 rows differ in 10/24 calls) | `handoff:kf-decode-overlay`, `handoff:kf-campaign-dcp-indexer` |
| DCP sparse MLA overlay (split-K + LSE, alone) | DCP decode | kdg1 27,306 / 27,400 vs kda1 27,062 / 27,051 (+0.9 % A1); TPOT -2.7 / -2.3 %, but the base ran on another node and the delta sits inside the ~3 % node spread. Kernel exact on synthetic inputs. | open (needs a same-node A/B) · E | [specific] | e2e unproven | `handoff:kf-campaign-dcp-sparse` |
| `SGLANG_OPT_USE_TOPK_V2=false` (decode) | The kit default routed top-k away from the overlay | llr6 40,937 -> llr7 41,679 (+1.8 %); step p50 52.9 -> 50.5 ms | kept · E | [specific] | Assert the live value; inert on the DCP split-indexer path | `node:topk-v2-gating` |
| `SGLANG_OPT_USE_TOPK_V2=true` (no overlay) | Aggregated, no overlay | 31,931 -> 34,662 (+8.6 %); GSM8K 0.980 | kept (teammate) · S | [specific] | Conflicts with the overlay top-k | `node:topk-v2-gating` |
| `TOPK_FORCE_PATH=one` (aiter single-block top-k) | — | Not run (ranked "no") | open · C | [specific] | — | `node:topk-v2-gating` |
| v0.5.21 built-in gfx950 fused DSA indexer | — | 162,774 -> 164,194 node tok/s (+0.9 %); decode KV -0.4 % | kept · E | [arch:DSA, gfx950] | An earlier image's fused indexer faulted (S, open) | `node:fused-indexer` |
| Overlay fused decode indexer (rows <= 48) | — | First a no-op (target module absent; llr22 void). Engaged on rows 4..48, warm-up CHECK identical slot sets 48/48 (rows=48 only): 47,674 vs 48,408 (-1.5 %) despite 1.36-1.40x op speedup. | neutral · E (live run llr42 -1.5 % rejected; campaign kept as a kernel result) | [arch:DSA, gfx950] | — | `node:fused-indexer`, `handoff:kf-campaign-fused-indexer` |
| `SGLANG_DSA_FUSE_TOPK=0` | — | MI355X TP2 p50 TPOT 7.94 -> 23.16 ms (2.92x) | rejected · O | [arch:DSA] | — | `node:fused-indexer` |
| DSA backend TileLang -> Triton (`--dsa-prefill-backend triton --dsa-decode-backend triton`) | MI355X MXFP4 TP4 (TileLang is the TP8 recipe) | Teammate P8D8: 21,481 -> 22,756 (+5.94 %); TTFT p50 -24 %, p90 -32 % (P and D switched together). Ours same-node: triton + index_share 21,032 vs ~18,700 tilelang/false (~+12.5 %; the 18,700 is self-computed from an 89 % window; two variables). | kept · S/E | [arch:DSA, MI355X] | TileLang JIT stalls ~11 s per new bucket on all DP ranks | `node:dsa-backend-choice` |
| aiter DSA prefill backend | Long prompts | 0/128 long-context (64 GiB logits allocation OOM) vs 64/64 triton | rejected · S | [arch:DSA] | mem | `node:dsa-backend-choice` |
| aiter BF16 GEMM retune from the live log (grep "not found tuned config" -> tune -> mount into model_configs) | Decode step-bound; untuned shapes in the log | csv #1 (75 decode shapes): 47,014 -> 47,447 (+0.9 %; step p50 43.3 -> 42.1 ms). csv #2 (49 FP8-draft shapes): 47,957 -> 47,843 (-0.2 %, kept in stack). | kept / neutral · E | [specific aiter], workflow [agnostic] | pub (mounted csvs) | `handoff:aiter-gemm-retune`, `handoff:gemm-retune-decode`, `references/gemm-retune.md` |
| Prefill BF16 GEMM tuning | PP4 prefill | Exact tuning of the main TP1 shapes: < 1 ms per stage per step (< 0.3 %, S). Bucketed retune of the 3,523 arbitrary-M shapes: not run. | rejected (exact) / open (bucketed) · S/E | [specific] | — | `handoff:aiter-gemm-retune`, `handoff:gemm-retune-prefill-bucketed`, `references/gemm-retune.md` |
| MLA absorbed-bmm per-M Triton configs (Infera PR #209 (ATOM recipe analysis, second-hand)) | — | 44,432 -> 44,847 (+0.9 %, inside noise); microbench faster, step unchanged; not carried | neutral · E | [arch:MLA] | — | `node:triton-config-pitfalls` |
| `_absorb_bmm_config -> None` (drop a hand-built config) | v0.5.21 | Fixes a Triton LLVM abort at M=256 | fixed · E | [specific] | stab | `node:triton-config-pitfalls` |
| `SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=1` | — | Never isolated for perf; garbled the KV gate on v0.5.21 (0/48, S), fixed by setting 0 | rejected · S | [specific] | corr | `node:triton-config-pitfalls`, `handoff:correctness-gates` |
| Sparse MLA when the KV pool tensor > 2 GiB (Triton slow path) | DSA prefill with a production-size pool | Microbench: 3.71 ms (pool 0.3 GB) vs 5.12 ms (6.2 GB), +38 %. Config sweep: none beats autotune. Chunked views 5.977 ms (slower). Tile-base: wrong, or 4.986 + 0.303 ms sort = no gain. Per-segment launches + LSE combine (est. ~4.5 ms/layer, 4-5 % of prefill compute): not built. | open · S | [arch:DSA], cause [specific Triton/ROCm] | — | `handoff:sparse-mla-2gib` |
| MoE kernel work | Routed MoE ~35 % of verify | MXFP4 MoE is bytes-bound at ~6.7 TB/s with <= 1.10x headroom (roofline); no lever run | info · E | [arch:MoE] | — | `node:moe-kernel-roofline`, `handoff:kf-campaign-moe-mxfp4` |
| FlyDSL sparse MLA port; aiter fused DSA top-k + page-table transform; overlay update (fused-indexer build B) | — | Not run | open · S | [specific] | — | `handoff:kf-decode-overlay`, `node:case-open-items` |

---

## 8. GPU memory budget and KV capacity

| Lever / knob | Applies when | GLM-5.2 result | Status · Ev | Tag | Risk | Ref |
|---|---|---|---|---|---|---|
| Decode `--mem-fraction-static` (capacity is linear: ~54,700 tokens, ~2.86 GB, per 0.01) | Decode KV-bound (prealloc-wait high, usage >= 0.95 much of the time) | 0.92 -> 0.95 on the kit (no AR, no overlay): 37,392 -> 35,997 (-3.7 %) but qps +2.4 %, TTFT p90 -36 %, ISL -6 % (not a bad point; user ruling). 0.93: 41,679 -> 41,453 (-0.5 %), aborted later under heavier load (llr17). 0.95 at K5 + overlay + AR: void (out-of-resources, 2.22 GB free). **0.93 -> 0.95 at K3 + FP8 draft: 47,447 -> 47,957 (+1.1 %; KV +4.2 %)**. 0.96 at C96: +0.04 %. 0.96 at C104: 48,806 vs 48,204 (+1.2 %; qps 3.208 flat, ISL 120.8k vs 118.8-120.5k; unreplicated). | kept (0.95) / open (0.96) · E | [agnostic] rule, [specific] values | mem: re-validate after every memory-moving change (MTP depth, custom AR, graph set, overlay) | `handoff:decode-mem-fraction` |
| Teammate decode mem 0.85 -> 0.92 (3P1D TP8 decode) | — | C176: 30,562 -> 30,291 (-0.9 %). C192: 31,829 (+4.1 % vs C176; concurrency also changed). | neutral / kept · S | [agnostic] | — | `handoff:decode-mem-fraction` |
| DCP decode mem 0.85 -> 0.87 | DCP decode, KV not binding at C56 | 25,197 -> 24,651 (-2.2 %); KV 8.87M -> 9.26M | neutral · E | [specific] | — | `handoff:decode-mem-fraction` |
| All-rank `torch.cuda.empty_cache()` when free < 6 GiB (every 8 decode iterations; patch) + DCP decode mem 0.88 | Caching-allocator reserve grows (reserved +15.7 GiB vs allocated +0.8 GiB) | Same-node DCP4: 25,941 (0.85, no patch) -> 27,685 (+6.7 %; other node). At 0.92 + patch: 22,540 (stable, slower, cause not measured). Release on TP0 only: other ranks aborted. Without the patch, 0.87/0.88/0.92 aborted. DPA port never run. | kept · E/S | [agnostic PyTorch] | mem | `handoff:allocator-empty-cache` |
| `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` / `garbage_collection_threshold:0.9` | Same symptom | Reserve gap 16.6 / 15.4 GiB; still aborted | rejected · E | [agnostic PyTorch] | mem | `handoff:allocator-empty-cache` |
| MTP off (capacity) | — | +7.3 % decode KV (2,226,368 -> 2,389,504 at 0.85); throughput trade not measured | neutral · E | [arch:MTP] | Loses speculation | `node:decode-capacity-closed-doors` |
| DSA index-K elision under PD | — | Version-dependent: off under PD on v0.5.19/v0.5.21 (gate requires `disaggregation_mode == "null"`; PD transfer matches buffer lists by length, so a decode-only change would corrupt transfers). The v0.5.22-based stack logs the elided 47,700 B cell under PD (gain never isolated). Check your engine's KV log line. Cell 55,224 -> 47,700 B: +15.8 % tokens at equal pool bytes (cell -13.6 %); +15.5 % incl. the draft pool (55,932 -> 48,408 B) | info (version-dependent) · C/E | [arch:DSA] | — | `node:decode-capacity-closed-doors`, model-intake I3 |
| Decode HiCache, FP4 KV, page size, `--max-total-tokens` | Decode KV-bound | Closed on this image (rejected with MTP, or not supported) | rejected · C/E | [arch:MLA/DSA/MTP] | — | `node:decode-capacity-closed-doors` |
| ATOM-style decode memory (util 0.94 + max-num-batched-tokens 2048 + shared comm groups) | — | ATOM: ~160K -> ~198.5K blocks (O); not reproduced | info · O | [agnostic] idea | — | `node:decode-capacity-closed-doors` |
| Non-expert layers FP8 | — | Not adopted (precision, rules) | open · I | [agnostic] | corr, pub | `node:decode-capacity-closed-doors` |
| Guard metric: free memory after graph capture | Before raising any fraction | Aborts (HSA out-of-resources) at 2.22-7.66 GB free after capture on DPA4 and 5.87-12 GB on DCP4. Runs survived at 2.65-13.27 GB. A necessary guard, not a threshold. | info · E | [specific ROCm], rule [agnostic] | mem | `node:hsa-oor-headroom` |
| `HSA_NO_SCRATCH_RECLAIM` role-scoped (prefill 0, decode 1) | Prefill out-of-resources from scratch allocations outside the PyTorch allocator | Code read only, no A/B | info · C | [specific ROCm] | mem | `node:hsa-oor-headroom` |
| Custom AR buffers (DCP decode) | — | 14.03 GiB/GPU charged before KV sizing (KV -8.9 %) | info · E | [specific] | mem | `handoff:dcp-step-levers` |

---

## 9. Levers with a correctness cost

These levers were kept for throughput while correctness was waived. A new model must pass the real-acceptance
gate with them before keeping them (`handoff:correctness-gates`).

| Lever | Throughput value | Correctness evidence | Ref |
|---|---|---|---|
| `SGLANG_PP_COMM_OVERLAP=1` | +1.7 % at C80; removing it costs -14.4 % at C104 | Main cause of the 48k-stack garble (teammate bisect: 200-prompt probe 10 garbled; needle 13/64 at 16k). Patch v3: 0 garbled, 48,360 (S). | `handoff:pp-comm-overlap`, `handoff:best-stack-garble` |
| `--pp-async-batch-depth 1` | +2.5 % | Same race; long context recovered only with it removed or with v3 (S) | `node:pp-async-batch-depth` |
| Decode custom all-reduce | +0.4 % (DPA), -3.5..-3.9 ms/step (DCP) | v0.5.19 0/16 coherent; adds short-prompt garbles on the 48k stack (S) | `handoff:custom-ar-garble` |
| `--enable-aiter-allreduce-fusion` + `--enable-fused-qk-norm-rope` | not isolated | Garbage with custom AR on a single server; flag not isolated | `handoff:sim-acceptance-waiver` |
| Custom decode kernel overlay | +8.0 % / +18.9 % | e2e real-acceptance not run; non-verify call faulted | `handoff:kf-decode-overlay` |
| No-wait DCP pack | +23.8 % (DCP) | Ordering under a PP prefill open (teammate GSM8K passed with the same pack, S) | `handoff:dcp-pack-fix` |
| `index_share_for_mtp_iteration=true` | +0.9 % | Memory access fault until the idle-batch fix (PR #45483, closed as duplicate of open #45156: 0 faults on 3 nodes) | `handoff:index-share-maf` |
| Prefill without EAGLE flags | (looked faster cold) | Decode draft reads uninitialized KV | `handoff:prefill-mtp-seed` |
| MTP K3 / draft FP8 / draft MXFP4 | +4.8 % / +1.0 % / -0.3 % | Real acceptance lower than simulated (K3 2.32-2.61) | `handoff:mtp-depth`, `handoff:acceptance-measurement` |

Garble-free envelope of the final stack (PP overlap off + decode custom AR off): 37,919-44,245 (peak C88
44,245, single run). It is unstable, with 1-21 transfer timeouts per run, and its correctness was not
re-checked (`handoff:best-stack-garble`). `--pp-async-batch-depth 1` was still on (it alone breaks
long-context prompts), so this is the price of two flags off, not of a correct stack.

---

## 10. Enablers and fixes (no throughput claim, but required to run a lever)

| Fix | What it unblocked | Ev | Tag | Ref |
|---|---|---|---|---|
| KV-metrics ZMQ PUSH non-blocking (sglang PR #46820) | v0.5.21 prefill scheduler wedge after the first /health | E | [agnostic SGLang] | `handoff:version-migration` |
| `_absorb_bmm_config -> None` | Triton LLVM abort at M=256 | E | [specific] | `handoff:version-migration` |
| `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` | Host pool > 256 GiB without a prefill memory access fault | E | [specific] | `node:hicache-host-pool` |
| Idle-batch attention-backend init (sglang PR #45483; upstream #45156) | `index_share_for_mtp_iteration=true` without decode faults | E | [arch:DSA+MTP] | `handoff:index-share-maf` |
| `is_shuffled` on onloaded tensors (sglang PR #45484) | OffloaderV2 with aiter preshuffled MoE | C/E | [arch:MoE] | `node:offload-is-shuffled` |
| `prefill_complete` validation reads the effective attn-DP size | Startup of prefill_complete with DP attention | E | [agnostic SGLang] | `handoff:prefill-complete-policy` |
| PP non-first stages use `config.hidden_size` | PP4 prefill startup | E | [agnostic SGLang PP] | `node:pp-integration-pitfalls` |
| Decode PID offset 30000 (or `--pid host` on both legs) | Same-node P and D legs (ROCr `@hsa<pid>` socket and CLR same-PID guard collisions) | E | [specific ROCm] | `handoff:samenode-pid-collision` |
| Identical IPC mode on both legs; port stride 256; fixed ports < 30000; start-gate leg 2 on /health | Same-node co-location | E | [specific] | `handoff:same-node-colocation` |
| Mooncake PR #4340 | Byte-correct HIP IPC for sub-allocated buffers | E | [specific] | `handoff:same-node-hip-ipc` |
| Deferred KV release in unison across attn-TP ranks (D19) | Decode cancel hang (adds one gloo all-reduce per poll) | C | [agnostic SGLang PD] | `node:collective-backend-hazards` |
| `HSA_ENABLE_SDMA=0` and ROCm debug agent off on amdgpu 6.16 nodes | Weight-load hang and a debug-agent abort | E | [specific] | `handoff:node-preflight` |
| tmpfs `TMPDIR` (not network storage) | HIP code-object unbundling segfault | E | [specific] | `handoff:jit-cache-warmup` |
| Seed JIT caches per role / GPU slot / image ID (`cp -an`) | 30 min warm-up timeout -> 61 s | E | [specific] | `handoff:jit-cache-warmup` |

---

## 11. Measurement settings that look like levers (they are not)

| Setting | Effect on the score | Ev | Ref |
|---|---|---|---|
| Warm stack (2nd run after `/flush_cache`) vs fresh | e2g A2 22,114 vs A1 19,640 (+12.6 %). The "v0.5.21 gain" was protocol. Cross-node pairs had mixed order (-2.5 / +2.0 / -0.6 %). | E | `handoff:warm-stack-protocol` |
| 1800 s vs 3600 s window | First 1800 s read 32,485 vs 34,635 full (-6.2 %) | S | `handoff:warm-stack-protocol` |
| Aligning window, warm-up and caps with the reference | 16,891 -> 20,517 (+21.5 %, several settings at once) | S | `handoff:gap-analysis-vs-reference` |
| Node pair | Same config 19,746 vs 21,766 (-9.3 %) | E | `node:noise-replicates` |
| Profiling during the scored run | llr7r 38,935 vs llr7 41,679 (-6.6 %) | E | `node:kernel-profiling-graphs` |
| `NCCL_DEBUG=INFO` inherited; ROCm debug agent on | ~24k log lines during graph capture; debug agent changed run behaviour | E | `handoff:shell-harness-traps`, `handoff:node-preflight` |
| A silently rebuilt image tag | Decode ITL p50 9.9-11.8 -> 43-47 ms (S) | S | `handoff:image-provenance` |
| Closed-loop mix drift | Decode mem 0.95 scored -3.7 % with qps +2.4 % (ISL -6 %) | E | `node:judge-beyond-score` |

---

## 12. Open and never-run items at machine release (2026-10-28)

| Item | Why it might pay | Ref |
|---|---|---|
| Replicate llr51 (decode mem 0.96, C104, 48,806 single) | +1.2 % at the edge of noise; qps was flat | `handoff:decode-mem-fraction` |
| Prefill mem 0.91 on the 48k stack | Prefill queue non-empty 63-82 % of bins at C104 | `node:prefill-mem-fraction`, `handoff:bottleneck-history` |
| E1 eviction headroom on our stack (+2.8 % on the teammate's) | PP0 blocked in eviction | `handoff:hicache-evict-headroom` |
| Bucketed prefill GEMM retune (3,523 shapes) | Exact tuning < 0.3 % (S); bucketed unknown | `handoff:aiter-gemm-retune`, `handoff:gemm-retune-prefill-bucketed`, `references/gemm-retune.md` |
| Verify-graph kernel trace / DPA gather kernel (C4) | Verify graph was unprofilable with our settings (0 records); a teammate's `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` collection-only run made it visible (second-hand); our own production-batch table not taken | `node:kernel-profiling-graphs`, `references/kernel-profiling-and-optimization.md` section 2.4 |
| HiCache async load timing under PP (P26); async CPU tier | ATOM relied partly on an async Store tier (O) | `node:async-cpu-tier` |
| Overlay update (fused-indexer build B); re-tokenization (P17); E2 no write fence; E4 no early send | Prefill and decode host gaps | `node:case-open-items` |
| Sparse MLA > 2 GiB fix (per-segment + LSE) | Est. 4-5 % of prefill compute | `handoff:sparse-mla-2gib` |
| P:D > 1, DEP decode, EP4 vs TP4 MoE | External 55-64K used 12:8 with DEP8 decode (O) | `handoff:shape-pd-ratio-instances` |
| Index-K sharding; DCP seed remap; 40-concurrent DCP sim-off gate | Only matters if DCP is revisited | `node:dcp-memory-overheads`, `handoff:prefill-mtp-seed` |
| `MC_NUM_QP_PER_EP=1`, `TOPK_FORCE_PATH`, router breaker threshold 0, double /metrics render, decode chunked 64 | Ranked "no" or never scheduled | `node:case-rejected-ledger` |
| DCP-only plan items (P11, P14, P16, P19-P24, P27) | Not applicable after the DPA4 verdict | `node:idea-ranking-ledger` |
| Root causes of the 1800 s transfer timeouts and of the garble-free stack's instability | Garble-free 37.9-44.2k is unstable | `node:transfer-timeouts`, `handoff:best-stack-garble` |
