# Decode leg

## Purpose

This is the **area overview** for the decode leg of a prefill/decode-disaggregated (PD) deployment serving a
long-context agentic workload (AgentX: closed-loop multi-turn coding sessions, ISL p50 ~72k, mean ~100k early in a
run and 147-169k late in it). It tells you, for a new model, **when the decode is the limiter, which decode levers
exist, in what order to try them, and what each one did on GLM-5.2** (MLA + DSA sparse attention + MoE + one MTP
layer, MXFP4, MI355X, SGLang PD + Mooncake RDMA). The levers that live in this branch: decode parallel layout,
running cap and graph capture set, collectives, DP balance, admission policy, host/frontend overhead, and the step
anatomy that ranks kernel work. Decode KV capacity is covered under the memory branch (`decode-kv-capacity`), the
decode step kernels under the kernels branch (`kf-decode-overlay`, `aiter-gemm-retune`), MTP depth under speculative
decoding (`mtp-depth`) and decode-rank routing under the router (`router-r2-decode-demand`); this overview links them
because they are the decode's biggest measured wins.

Transferability: **[agnostic]** for the method (diagnose with queue/KV/busy gauges, then layout, then caps, then step
cost); the layout verdict (DPA over DCP) is **[layout:DCP]** (measured on an MLA model); the ROCm collective results and the DSA/MTP specifics are marked where they appear.

Takeaway for a new model:
1. **Prove the decode binds before tuning it.** On GLM-5.2 the decode was *not* the limiter at same-node C44
   (prealloc queue empty 100 % of the time, 0 retractions) nor at a teammate's P8D8 C80, even with a per-DP KV peak of
   0.99 at C48; it was the limiter at C40 by step cost (decode busy 93-96 %, cited from our own earlier ledger, not re-measured) and at C96 on the final stack (decode GPU
   100 %, VRAM 286-288 of 288 GiB, KV usage mean 0.90, prealloc waits in 0.57-0.61 of samples, while +20 %
   concurrency gave only +2.3 % req/s). The decode-saturation gauge is the **prealloc-wait fraction**, read together
   with KV usage, GPU busy and the per-rank running count; a KV peak alone is not evidence.
2. **GLM-5.2 (MLA + DSA, index-K replicated under DCP): DP attention (DPA4) beat decode context parallel (DCP4)**
   [layout:DCP]: -4.3 % same-stack at C56 (25,197 vs 26,321); 31,076 vs 34,288 (-9.4 %) at C80 was a bundle that also
   changed decode mem / graph max / empty_cache (see `decode-dpa-vs-dcp`). For another MLA model treat this as a prior,
   not a rule: compute KV tokens per rank for both layouts (handbook `references/model-intake.md` I3) and A/B DCP when
   the decode is measured KV-bound (KV usage >= ~0.9 for a large share of the run and requests waiting on prealloc) or
   when decode prefix reuse is on. DCP also applies to GQA with kv_heads < attn_TP
   (handbook `references/model-intake.md` I9), untested here. Other attention (e.g. GQA): DPA vs TP decode was not
   compared in this campaign; A/B both and compare per-rank KV tokens and decode output rate.
3. **Make sure no cap binds silently** (`--max-running-requests` is global / DP size and clips the graph capture set),
   and keep the capture list dense where the per-rank batch lives (a coarse list cost -8.9 %).
4. **Spend decode effort on step time and KV memory**, ranked by the step anatomy (verify takes at most 42.3 of a 50.93 ms step, ~83 %;
   MoE, sparse MLA, DP collectives, o_proj, indexer). The big decode wins of the campaign came from there: custom
   decode kernels +18.9 % (`kf-decode-overlay`), MTP K5 -> K3 +4.8 % (`mtp-depth`), demand-aware decode-rank routing
   +6.6 % (`router-r2-decode-demand`), decode mem 0.93 -> 0.95 +1.1 % (`decode-mem-fraction`). Decode step p50 went
   55.3 -> 42.3 ms over the last week of the campaign (K3 -10.7 ms, draft FP8 -1.3 ms, GEMM retune -1.2 ms).
5. **Most small decode knobs are inside the noise** (collective variants, tokenizer/detokenizer workers, stream
   interval, DP-controller poll); admission-policy changes were rejected. Run them one variable at a time against a
   replicated reference, and never confuse a fast-path collective's throughput with correctness (decode custom
   all-reduce is a repeat garble source).

## Tree position

- Parent handoff: `root` — PD-disaggregated AgentX throughput tuning knowledge tree (distilled from GLM-5.2 on
  MI355X, SGLang + Mooncake RDMA: 20.7k -> 48.2k tok/s/chip).
- Child handoffs:
  - `decode-dpa-vs-dcp` — Decode layout: DP-attention (DPA4) vs decode context parallel (DCP4) (rejected DCP).
  - `decode-max-running-graph-bs` — Decode max-running and CUDA-graph capture set (kept).
  - `decode-admission-policy` — Decode admission / allocation policy (runshare cap, prefill_complete) (rejected).
  - `decode-step-anatomy` — Decode step anatomy and operator cost model (info / method).
- Sub-items covered inline (section "Sub-items"):
  - `decode-collectives` — Decode collectives under DP attention (custom AR, quick reduce, dp-lm-head); edges
    `hazard -> custom-ar-garble`, `trades-off -> decode-mem-fraction`.
  - `decode-dp-balance` — Decode DP lockstep, padding and rank imbalance; edges `relieved-by -> router-r2-decode-demand`,
    `related -> idle-padding-rank-faults`.
  - `decode-bound-diagnosis` — When is the decode the limiter?; edge `method -> bottleneck-localization`.
  - `decode-frontend-cpu` — Decode frontend / host CPU (tokenizer workers, stream interval, D2H syncs); edge
    `method -> bottleneck-localization`.
- Cross-links (edges of this node in tree.final.json): none. Related nodes outside the branch that the decision guide
  points to: `decode-kv-capacity`, `decode-mem-fraction`, `kf-decode-overlay`, `aiter-gemm-retune`, `mtp-depth`,
  `router-r2-decode-demand`, `bottleneck-localization`, `custom-ar-garble`.

## How to run

`items/command` holds the diagnostic reads (decode log gauges, /metrics, GPU busy/VRAM, py-spy of the decode
scheduler, image ENV check), the final-stack decode flags and the one-variable A/B knobs of the inline sub-items.

Start with analysis, not a GPU run. Before a costly decode experiment, do the cheap reads listed under "Open
directions" (code path, upstream issues/PRs, decode gauges / trace / py-spy) and write down which named hypotheses
the run should separate; if the reads already settle it (e.g. decode running flat while transfer queues grow =
limiter is upstream), skip the run. The table below is a suggested order, not a checklist: skip rows that the
diagnosis rules out, and when about three kept-or-neutral one-knob runs each gain less than ~2x the noise band (GLM-5.2: < ~2 %),
and every ~5 scored runs regardless, step back to the structural
options in "Open directions" and keep some budget for exploratory runs. One variable per run against a replicated
reference keeps results readable; the hard rules are only the correctness ones (simulated acceptance is not
correctness; gate fast collective paths on real acceptance).

### Decision guide (suggested order; GLM-5.2 effects are priors)

| # | Question / lever | Where | Measurement | Rule | GLM-5.2 effect |
|---|---|---|---|---|---|
| 0 | Is the decode the limiter at the target concurrency? | inline `decode-bound-diagnosis`, method `bottleneck-localization` | per-DP running, token usage, prealloc-req frac>0, transfer-req, decode GPU busy + VRAM, prefill GPU busy, req/s vs C | decode-bound = decode GPU ~100 % AND prealloc waits in a large share of samples AND +C adds little req/s while the prefill idles; if decode running is flat while transfer/prefill queues grow, the limiter is upstream: go to the prefill / transfer branches | C44 same-node: not decode; C80 P8D8 (teammate): not decode; C96 final stack: decode (prealloc wait 0.57-0.61, +20 % C -> +2.3 % req/s) |
| 1 | Do the running cap or graph set bind silently? | child `decode-max-running-graph-bs` | per-rank running == cap with queue > 0; captured `bs=[...]` list; eager steps | per-rank cap >= busiest rank's peak; graph max = per-rank cap; dense capture list | 64 -> 96 global (16 -> 24/rank) needed at C44+ (+0.4 % at C44 as a bundle with prefill mem 0.88 on another node; enabler); coarse 11-size list -8.9 %; cap 80/rank neutral (K3) or OOR (K5) |
| 2 | Which decode layout? | child `decode-dpa-vs-dcp` | fixed-N step-time A/B, per-token memory account per rank, decode output rate (running x accept / step), score at each layout's best C | keep DPA unless the decode is measured KV-bound AND extra KV turns into prefix hits (decode radix on); compare by output rate, not TPOT | DCP4 vs DPA4: 25,197 vs 26,321 (-4.3 %, C56); 31,076 vs 34,288 (-9.4 %, C80, PP4 prefill); DCP step ~30 % slower at equal load (second-hand) |
| 3 | Where does the step time go? | child `decode-step-anatomy` | live torch trace (graph segments, idle), fixed-batch graph-ON profile + eager shape twin | attack the largest op groups at verify-shaped batches; host idle bounds host work | verify <= 42.3 of 50.93 ms; in verify: MoE 35.5 %, sparse MLA 18.4 %, RCCL 13.4 %, o_proj 10.0 %, indexer ~9.8 % (B = 4/rank) |
| 3a | Step kernels (outside the branch) | `kf-decode-overlay`, `aiter-gemm-retune`, `mtp-depth` | score + step p50 | keep if > noise and the kernel engages (shape gates) | KF overlay +18.9 % (34,288 -> 40,780); K3 +4.8 % (44,432 -> 46,565, sim acceptance); GEMM retune +0.9 % |
| 4 | Collectives under DP attention | inline `decode-collectives` | comm share of verify; score; TPOT; step p50; real-acceptance gate | fast collective paths are performance-only until a real-acceptance gate passes | custom AR on +0.4 %, TPOT -4.8 % (kept, garble suspect); INT4 quick reduce -0.4 %, local control broadcast -0.8 % (neutral); dp-lm-head -3.1 % (rejected) |
| 5 | DP rank balance | inline `decode-dp-balance` -> `router-r2-decode-demand` | busiest/mean running per step, per-rank prealloc | balance by in-flight demand at routing time, not by count | busiest/mean 1.41-1.60; R2 demand routing +6.6 % (34,288 -> 36,543); decode radix + session affinity -4.0 % (DP-rank imbalance observed in the same run; cause not isolated) |
| 6 | KV capacity (outside the branch) | `decode-kv-capacity`, `decode-mem-fraction` | KV tokens per rank, time at usage >= 0.95, prealloc waits | free memory first (smaller graphs/draft KV), then raise mem fraction to just below the OOR edge | mem 0.93 -> 0.95 +1.1 % (47,447 -> 47,957); 0.96 48,806 single run (+1.2 % vs C104 mean, unreplicated) |
| 7 | Admission / allocation policy | child `decode-admission-policy` | who holds decode KV (running vs transfer-held), prealloc queue, retractions | leave the default `early` policy unless retractions or a measured admission stall exist | runshare v1 -3.8 %, v2 -2.2 / -0.3 %; prefill_complete sign-flipping (-5.6 / +4.4 %); rejected |
| 8 | Host / frontend CPU | inline `decode-frontend-cpu` | per-process CPU (top, py-spy), decode TTFT vs prefill finish, GPU idle between graph segments | add tokenizer workers only if a frontend process is pegged; remove per-step D2H syncs only if on the critical path | tokenizer 4 +1.7 / -2.3 % (ours), +13.6 % (teammate, pegged frontend, second-hand); stream-interval 30 +0.9 %; DP-controller poll fix -1.7 %; all inside or near noise |

### Children at a glance (headline results)

| child | status | headline (metric: AgentX tok/s/chip unless noted, simulated MTP acceptance) | reference | delta | C | evidence |
|---|---|---|---|---|---|---|
| `decode-dpa-vs-dcp` | rejected (DCP) | ppdc4 DCP4 decode 31,076 | ppda1 DPA4 decode 34,288 (same PP4 prefill; decode mem, graph max and empty_cache also differed) | -9.4 % | 80 | mixed (experiment + second-hand step A/B) |
| `decode-max-running-graph-bs` | kept (cap 96, dense list) | llr9c coarse 11-size capture list 37,990 | llr7 41,679 (dense ladder 1..64/rank) | -8.9 % | 80 | mixed (experiment + code read) |
| `decode-admission-policy` | rejected | runshare v2 tb56 A2 17,611 / A3 15,070; v1 pc40c A2 21,271 | no-patch control 18,016 / 15,108; e2g A2 22,114 | -2.2 / -0.3 / -3.8 % | 56 / 64 / 40 | mixed (experiment + code read + second-hand) |
| `decode-step-anatomy` | info (method) | verify <= 42.3 ms of a 50.93 ms step; MoE 35.5 % / sparse MLA 18.4 % / RCCL 13.4 % / o_proj 10.0 % / indexer ~9.8 % of verify | llr7r live trace; p1g2 offline graph-ON profile | n/a | 80 (live), B = 4/rank (offline) | mixed (experiment + code read) |

Run-id glossary used here: `llr<N>` = runs of the "llrepro" series on a reproduced teammate 4+4 kit (1 prefill node
4 GPUs PP4 x TP1 -> 1 decode node 4 GPUs TP4/DP4 DP attention, cross-node); `llr37` = the best stack (C104, mean of
3 = 48,204); `llr24` = the C96 bottleneck probe run; `llr7`/`llr7r` = an earlier best (41,679) and its profiled
replicate; `ppda1`/`ppdc4` = PP4 prefill + DPA4 / DCP4 decode; `t2e`/`t2f` = a 2026-09 v0.5.19 sweep; `pf90`/`tw90`
= same-node P4D4 v0.5.21 runs at C48; `A1`/`A2` = first (fresh) / second (warm) scored run of one deployment.

## Result

What happened on GLM-5.2, decode-leg runs of the inline sub-items (child results are in the table above and in the
children). All scores use **simulated MTP acceptance** (`SGLANG_SIMULATE_ACC_LEN` 3.61 for K5 runs, 2.99 for K3 runs):
they are timing numbers, not correctness. Score = AgentX total tok/s per GPU over all P+D GPUs (3600 s, closed loop),
unless the metric column says otherwise. Noise band: C80 configs ~+-0.9 % (3 runs each of two configs), C104 spread
llr37 48,713 / llr37r 48,103 / third run 47,795 (mean 48,204, +-1 %; llr40/41 were compared with the mean of llr37 and llr37r, 48,408); llr14 replicate -1.6 %; the AgentX mix varies > 3 % between runs. Unless "n=3" is stated,
every row is a single run.

| sub-item | run (label) | change | value | reference | delta | C | date | status | evidence |
|---|---|---|---|---|---|---|---|---|---|
| collectives | t2f vs t2e (v0.5.19, P4D4 cross-node) | decode `--disable-custom-all-reduce` | 158,390 / 117,407 total tok/s | 157,362 / 122,579 (custom AR on) | +0.65 / -4.2 % | 40 / 56 | 2026-09-19 | neutral | experiment |
| collectives | offline profile p1g2 (B = 4/rank, ISL 110k) | custom AR off: comm share of verify | 13.4 % (4,435.5 us/iter, 28.1 us per collective) | - | - | - | 2026-10-08 | info | experiment |
| collectives | llr6 vs llr5 (4+4 kit + KF) | decode custom AR on (drop `--disable-custom-all-reduce`) | 40,937; TPOT 15.7 ms; step p50 52.9 ms; prealloc frac>0 0.26 | 40,777; TPOT 16.5 ms; step p50 55.3 ms; prealloc frac>0 0.15 | +0.4 % (TPOT -4.8 %) | 80 | 2026-10-24 | kept (perf only) | experiment |
| collectives | llr45 vs llr44 (garble-free sweep, PP comm overlap off) | decode custom AR off | 42,186; decode step p50 43.4 ms | 41,457; 40.5 ms (custom AR on) | +1.8 % score (inside spread; prefill binds), step +7 % | 104 | 2026-10-27 | info (replicate llr45r 37,919: unstable) | experiment |
| collectives | llr40 vs llr37 | `--enable-dp-lm-head` | 46,898; step p50 43.0 ms; prefill prefix hit 0.33 (not explained, possible mix confound) | 48,408 (C104 mean of 2); 42.4 ms; hit 0.43 | -3.1 % | 104 | 2026-10-27 | rejected | experiment |
| collectives | llr41 vs llr37 | `--enable-dp-attention-local-control-broadcast` | 48,027; step p50 42.5 ms | 48,408 | -0.8 % | 104 | 2026-10-27 | neutral | experiment |
| collectives | llr50 vs llr37 | `ROCM_QUICK_REDUCE_QUANTIZATION=INT4` | 48,010; step p50 42.8 ms | 48,204 (n=3 mean); 42.4 ms | -0.4 % | 104 | 2026-10-28 | neutral (activation unverified) | experiment |
| collectives | DCP4 decode memory probe e7 | `--disable-custom-all-reduce` at mem 0.92 | KV tokens 11,191,040 (+9.2 %) | custom AR on: 10,249,216; AR buffers 14.03 GiB/GPU before weights | +9.2 % KV | - | 2026-10-23 | info | experiment |
| collectives | teammate, v0.5.21/v0.5.22 images | QuickReduce off only (base image ENV sets INT8) | 44 garbled | 53-61 garbled | - | - | 2026-10-20 | info | second-hand |
| collectives | teammate, PD 2P1D decode TP8 | custom AR off (RCCL) | decode step @8 running 80.4 ms | 38.7 ms (custom AR on, other cluster) | - | - | 2026-10-21 | info | second-hand (attribution partial) |
| dp-balance | same-node P4D4 v0.5.21 decode_stats | - | busiest/mean running 1.41-1.60; ~3.0-3.5 ms per request on the busiest rank | - | - | 40-48 | 2026-10-11 | open | experiment |
| dp-balance | llr7r trace (DPA4, R2 on) | - | bs per rank 11.95 / 10.70 / 6 / 8.88; verify window equal within 0.03 ms | - | - | 80 | 2026-10-24 | open | experiment |
| dp-balance | llr12 | decode radix cache + router session affinity | 40,814 | llr11 42,506 | -4.0 % | 80 | 2026-10-24 | rejected (single run; DP-rank imbalance observed, running/rank 12.5/13.0/8.3/10.4; cause not isolated) | experiment |
| dp-balance | teammate 2P1D v0.5.22 | - | ITL p90 28.0 / 27.2 / 24.5 / 20.3 ms tracks busiest-rank p90 running 24 / 23 / 18 / 11 | - | - | 176-64 | 2026-10-21 | info | second-hand |
| bound-diagnosis | v0.5.21 same-node, all mem-0.95 windows | - | prealloc queue empty 100 % of time, 0 retractions, per-DP max 0.79-0.96 | e1c (mem 0.85): prealloc>0 0.7 %, max 1.00 | - | 40-44 | 2026-10-12 | info (not decode-bound) | experiment |
| bound-diagnosis | q1 A3 / A4 (same-node) | - | per-DP max usage 0.77 / 0.99 / 0.92 / 0.91, prealloc 0 (C48); prealloc reached 2 on one DP (C52); 0 retractions | X1 C44 max 0.87 | - | 48 / 52 | 2026-10-12 | info | experiment |
| bound-diagnosis | one-leg KV test (same-node C48) | more decode KV vs more prefill KV | +5.8 % | +13-16 % (prefill KV) | - | 48 | 2026-10-12..14 | info (prefill KV bound) | experiment |
| bound-diagnosis | v0.5.21 same-node offload runs | C48 -> C56 -> C64 | decode running flat 15-17; transfer queue 11-12 -> 24-25 -> 38-40; prealloc 0 -> 0.1-0.2 -> 0.8-1.0 | Little's law within 2-7 % | - | 48-64 | 2026-10-19 | info (upstream-bound) | experiment |
| bound-diagnosis | r4 DCP4 (same-node) | C40 -> C52 | 18,070; decode running 18.9 -> 18.5; transfer-in 4.9 -> 18.2 | 18,321 (C40) | -1.4 % | 40 / 52 | 2026-10-22 | info (upstream-bound) | experiment |
| bound-diagnosis | teammate P8D8 | - | decode KV used mean 35.94 %; 38 of 9,651 requests hit decode admission; all decode alloc time = ~34 ms of mean TTFT (0.32 %) | - | - | 80 | 2026-09-23 | info (not decode-bound) | second-hand |
| bound-diagnosis | llr7 / llr7r (DPA4) | - | decode GPU 99-100 % busy (rocm-smi, measured at llr5); usage >= 0.95 in 23-28 % of time; prealloc frac>0 0.25-0.31; 40-52 % of prealloc wait at usage < 0.95 | - | - | 80 | 2026-10-24 | info (KV pressure measured; that capacity limits throughput is inference) | experiment |
| bound-diagnosis | llr24 probe | C80 -> C96 | 2.941 req/s; decode GPU 100 % (min 98), VRAM 286-288/288 GiB; KV mean 0.90-0.91; prealloc frac>0 0.57-0.61; prefill GPU 61-81 %; prefill bootstrap-req mean 7.2 (0.8 at C80) | 2.875 req/s (C80) | +2.3 % req/s for +20 % C | 96 | 2026-10-26 | info (decode-bound) | experiment |
| frontend-cpu | tw90 vs pf90 (same-node, C48) | decode `--tokenizer-worker-num 4` | A1 22,231 / A2 22,597 | 21,859 / 23,127 | +1.7 / -2.3 % | 48 | 2026-10-14 | neutral | experiment |
| frontend-cpu | llr4 vs llr3 | decode `--detokenizer-worker-num 4` | 37,601; TTFT p90 10.68 s | 37,743; 9.76 s | -0.4 % | 80 | 2026-10-23 | rejected (neutral) | experiment |
| frontend-cpu | teammate 3P1D TP8/DP8 decode | decode `--tokenizer-worker-num 4` (frontend at 101 % CPU) | 25,269 tok/s/GPU | 22,238 | +13.6 % | 144 | 2026-10-14 | kept there | second-hand |
| frontend-cpu | llr13 vs llr11 | decode `--stream-interval 30` | 42,892 | 42,506 | +0.9 % | 80 | 2026-10-24 | neutral-kept | experiment |
| frontend-cpu | llr14 vs llr13 | decode `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8` | 43,043 (config mean of 3: 42,689) | 42,892 | +0.35 % | 80 | 2026-10-24 | neutral-kept | experiment |
| frontend-cpu | llr52 vs llr37 | DP controller blocking poll (patch) | 47,402; step p50 42.3 ms | 48,204 (n=3 mean) | -1.7 % | 104 | 2026-10-28 | neutral (not carried) | experiment |
| frontend-cpu | S09 (v0.5.21) | DSA graph variant from a host bound (skip `seq_lens.max().item()`) | warm replicate 21,681 | warm band mean 21,853 | inside spread | 40 | 2026-10-15 | neutral | experiment |
| frontend-cpu | llr7r trace | - | GPU idle >= 0.86 ms/step (1.7 %) from the blocking `.item()` in EAGLE verify prep | - | - | 80 | 2026-10-24 | open | experiment |

Decode step p50 on the 4+4 stack over the final week (2026-10-19..26): 55.3 -> 42.3 ms, with K3 -10.7 ms, draft FP8
-1.3 ms, GEMM retune -1.2 ms (experiment, weekly report).

## Environment

See `items/env/environment.md`. In short: MI355X nodes (8 GPUs, ~288 GiB HBM each), RoCE (8 rails per node); PD 1P1D
with 4 prefill + 4 decode GPUs; same-node (`<node-A>` GPU 0-3 -> GPU 4-7, Mooncake over HIP/XGMI) for the 2026-10
v0.5.21 runs, cross-node (`<prefill-node>` -> `<decode-node>`, Mooncake RDMA) for the v0.5.19 sweep and the final
stack. `${IMAGE}` = SGLang ROCm image + local patches; upstream versions as written in the runs: sglang
`0.5.19.dev20260917+ga9fb1c3238`, `0.5.21.dev20261008+g11b1fb21de`, `0.5.22.dev20261018+g8dee3f6bdb`; workload AgentX
(InferenceX `918524ff`), 3600 s.

## Watch out

- **Simulated acceptance is not correctness.** Every score here forces MTP acceptance; the 48k stack (custom AR on +
  prefill PP comm overlap) garbles under real acceptance (`best-stack-garble`, `custom-ar-garble`).
- **Decode custom all-reduce is a repeat garble source** with DP attention + decode graphs on v0.5.19..v0.5.22
  images (the teammate kit's default is `--disable-custom-all-reduce`); its gain on our 4+4 stack was +0.4 % (inside
  noise) with TPOT -4.8 %. Base images also set lossy `ROCM_QUICK_REDUCE_QUANTIZATION=INT8` in ENV (teammate,
  second-hand) — inspect the image ENV.
- **A KV peak of 0.99 is not "decode-bound".** Peak per-DP usage is a max; check prealloc waits, retractions and a
  one-leg capacity test. On the same-node stack more decode KV gave +5.8 % while more prefill KV gave +13-16 %.
- **The limiter moves within a run**: later AgentX turns are longer (ISL mean ~100k -> 147-169k), so decode running
  falls (~66 -> ~36 at C96) while KV usage stays 0.92-0.94. Read the steady window and the late window separately.
- **Under DP attention every global knob is per rank after division by DP size**, and the step is set by the busiest
  rank. Run averages hide short-term skew (per-rank bs 11.95 / 10.70 / 6 / 8.88 in one trace while run averages were
  9.0-9.9 per rank). Whether the live v0.5.22 DPA verify graph pads every rank to the max rank's bs was **not
  verified** (v0.5.19/v0.5.21-era code reads say it does; the llr7r report marks it unknown).
- **Many knobs moved < 1 %**: one run is not a result. The C104 spread was +-1 %, the mix varies > 3 %; judge by
  qps, TTFT/TPOT and stage histograms next to the score.
- **Standing "rules" are not measurements**: decode tokenizer/detokenizer 4/4 was made a rule mid-campaign without a
  measured gain, and it changed a variable between C48 and C56/C64 rows of one sweep. Mark such changes per row.
- **A 100 %-CPU thread is not automatically on the critical path** (DP controller busy-poll fix: -1.7 %, neutral).
- Open (not run): router `PD_DP_RANK_AFFINITY=false` on DPA (cross-rank RDMA handoffs failed second-hand on P8/D8),
  removing the `.item()` sync in EAGLE verify prep, P17 decode re-tokenization, operator shares at the production
  batch (8-14 per rank), INT4 quick-reduce accuracy.

## Open directions

GLM-5.2 results here are priors from one model, one shape and ROCm/AITER collectives, not rules.
- **Not tried / not isolated**: router DP-rank affinity off on DPA (check cross-rank transfer first); removing the
  per-step `.item()` in EAGLE verify prep (>= 0.86 ms/step idle); P17 decode re-tokenization; INT4 quick reduce
  (activation not logged, accuracy unchecked); custom-AR buffers (14.03 GiB/GPU on DCP4) vs KV on DPA4; operator
  shares at 8-14/rank; why 40-52 % of prealloc wait fell at usage < 0.95; v0.5.22 DPA verify-graph padding.
- **Could flip elsewhere** (inference unless stated): DPA over DCP was measured with index-K replicated under DCP and
  decode radix off under EAGLE; with decode prefix reuse or a measured KV-bound decode, DCP's capacity (3.1x KV -> 93 %
  hit in mixed mode, tree `decode-dpa-vs-dcp`) may pay; an external DCP4-decode recipe reached 48.2K with a larger
  decode pool, async CPU tier and decode prefix reuse (second-hand, `case-external-references`). Custom AR off cost
  +7 % step on our DP4 decode but a teammate's TP8 decode step went 38.7 -> 80.4 ms (second-hand): wider decode TP or
  another collective stack can change the sign. Frontend knobs paid only with a pegged frontend (+13.6 % at C144).
- **If decode knobs stall**: re-run the bound diagnosis (the limiter moved upstream at C48-C64, to the decode at C96),
  then consider structure: P:D ratio / instance count and DEP decode (`shape-pd-ratio-instances`, untested here),
  decode layout (`decode-dpa-vs-dcp`), decode prefix reuse (`context-resend-decode-radix`), async CPU KV tier
  (`async-cpu-tier`), step kernels / MTP depth (`kf-decode-overlay`, `mtp-depth`), decode KV (`decode-kv-capacity`).
- **Cheap analysis before a GPU run** (open with LSP/serena on your engine tree): `dp_attention`
  `DpPaddingMode.get_default_mode_in_cuda_graph` + `decode_cuda_graph_runner._max_dp_batch_size` (padding);
  `DsaGraphVariants.select`, `eagle_prepare_for_verify`, `overlap_utils` `resolve_seq_lens_cpu` (per-step D2H syncs);
  `quick_all_reduce.py` (`ROCM_QUICK_REDUCE_QUANTIZATION`: do decode message sizes route there at all?);
  `data_parallel_controller` recv loop. Upstream: search engine issues/PRs for custom all-reduce + DP-attention
  garbles, DP padding and EAGLE verify syncs (GLM-5.2 example: Infera PR #209 (ATOM recipe analysis, second-hand), GC stall +1.9 %, token-id reuse +0.5 %).
  Read: per-DP running/usage/prealloc/transfer, GPU busy + VRAM on both legs, req/s at C and 1.2C, a live trace
  (draft->verify idle, comm share of verify), py-spy + top of frontend processes, image ENV. Settles it (inference):
  flat decode running + growing transfer queues -> go upstream; decode GPU 100 % with no pegged frontend -> host knobs
  stayed in noise; idle ~1.7 % / comm ~13 % of verify bounds a sync / collective fix; a knob never read = void run.

## Sub-items

### S1 `decode-bound-diagnosis` — When is the decode the limiter? [agnostic]

Signals, in the order we came to trust them (method: `bottleneck-localization`):
- **Upstream-bound signature**: decode running flat while transfer-in / prefill in-flight grow with concurrency.
  Same-node v0.5.21 C48 -> C64: decode running 15-17 flat, transfer queue 11-12 -> 24-25 -> 38-40, prealloc 0 -> 0.8-1.0;
  Little's law (qps x (e2el - TTFT)) matched running within 2-7 %. DCP4 C40 -> C52: running 18.9 -> 18.5,
  transfer-in 4.9 -> 18.2, score -1.4 %.
- **Not decode-bound despite high peaks**: C44 prealloc empty 100 % of the time, 0 retractions; C48 per-DP max
  token usage 0.99 with prealloc 0 and 0 retractions. In PD, decode KV is also held by in-flight transfers: at C44 X1
  transfer reqs held up to 0.59-0.71 of a DP pool at peaks (DP0: 0.71 used with 1 running request, 0.65 held by 7
  transfer requests; the running/transfer split relies on an inferred log-field semantics). Teammate P8D8 C80 (second-hand): decode KV used mean 35.94 %, only 38 of 9,651 requests hit
  admission, removing all decode alloc time would cut mean TTFT by ~34 ms (0.32 %) — at P8D4 the decode KV did bind.
- **Decode-bound by step cost** (C40, 2026-10 same-node): decode busy 93-96 % (ledger R042, second-hand inside our own
  ledger); step ~23-26 ms + 2.5-3.5 ms per request on the busiest DP.
- **Decode-bound by compute + KV** (C96, final stack): decode GPU 100 %, VRAM 286-288/288 GiB, KV usage mean 0.90,
  prealloc waits 0.57-0.61 of samples, prefill GPUs 61-81 % with idle samples, prefill bootstrap-req mean 7.2 (C80:
  0.8), +20 % concurrency -> +2.3 % req/s. At C80 (llr7) 40-52 % of prealloc wait time fell at usage < 0.95, so
  capacity did not explain all admission waits (cause unknown).
- Lesson: "pool never full" (occupancy gauges) and "decode not saturated" (busy time) are different questions;
  answer both, then confirm causality by growing one leg's resource alone.

### S2 `decode-collectives` — collectives under DP attention [agnostic idea, ROCm results]

- Cost: with attention DP4 + EP1, each of the 78 layers all-gathers [24,6144] -> [96,6144] before the MLP and
  reduce-scatters after (plus an lm-head logits all-gather and one all-reduce): 4,435.5 us per verify iteration =
  13.4 % of verify, 28.1 us per collective, custom AR off (offline profile, B = 4/rank); 13.7 % of iteration kernel
  time in the same-node workset.
- Custom AR (AITER) on vs off: v0.5.19 cross-node +0.65 % (C40) / -4.2 % (C56) for AR **off** (single runs, C56
  saturated); 4+4 kit +0.4 % and TPOT -4.8 % for AR **on** (kept, performance-first by user order); the garble-free
  sweep (AR off, llr45 vs llr44) had decode step p50 40.5 -> 43.4 ms (+7 %) while the score did not drop (+1.8 %,
  the prefill bound there). Teammate (second-hand): AR off costs little in aggregated TP4 (+0.9 %
  throughput, interactivity p90 -14.7 %) but a PD TP8 decode step at 8 running went 38.7 -> 80.4 ms (another cluster,
  attribution partial; RCCL protocol switch suspected, not shown).
- Correctness: `hazard -> custom-ar-garble`. v0.5.19 TP4/DP4 decode custom AR garbled the MTP path (isolated by a
  single-variable loop); the teammate kit README: with DP attention and decode graphs AITER custom AR garbles under
  load on v0.5.19..v0.5.22 images and can deadlock prefill ranks with per-rank tensor sizes. `--disable-custom-all-reduce`
  also disables QuickReduce; QuickReduce off alone still left 44 garbled (vs 53-61) (second-hand).
- Memory: `trades-off -> decode-mem-fraction`. On a DCP4 decode probe the custom-AR buffers took 14.03 GiB per GPU
  before weights; disabling AR gave +9.2 % KV tokens at the same mem 0.92 (whether the speed is worth 14 GiB was not
  measured, and the DPA4 value was not measured separately).
- Variants on the best stack (all single runs at C104): `ROCM_QUICK_REDUCE_QUANTIZATION=INT4` -0.4 % (activation only
  debug-logged; accuracy not checked; decode messages are small, so latency-bound is our inference),
  `--enable-dp-attention-local-control-broadcast` -0.8 % (neutral), `--enable-dp-lm-head` -3.1 % (rejected; step p50
  42.4 -> 43.0 ms).
- Lesson: collectives are a first-class decode cost under DP attention; quantify each correctness workaround with a
  same-stack A/B, and gate any fast collective path on real acceptance.

### S3 `decode-dp-balance` — lockstep, padding, rank imbalance [agnostic DP-attention]

- DP ranks step in lockstep: code reads (v0.5.19/v0.5.21-era trees, `dp_attention` `DpPaddingMode` MAX_LEN in graph mode,
  `decode_cuda_graph_runner._max_dp_batch_size`) says every rank pads to the busiest rank's bs, snapped up to a captured
  size; a Monte Carlo with per-rank B ~ N(9, 5/3) gave graph bs 10 / 12 in 42.3 % / 48.7 % of steps (assumed
  distribution). Not re-verified on the v0.5.22 stack.
- Measured imbalance: busiest/mean running 1.41-1.60 (same-node v0.5.21); one 40-step trace on the 4+4 stack showed
  per-rank bs 11.95 / 10.70 / 6 / 8.88 with equal verify windows (lockstep), while run averages were 9.0-9.9 per rank
  with no persistently out-of-line rank. Teammate (second-hand): ITL p90 tracks the busiest rank's p90 running;
  tail imbalance (busiest p90 / mean) 1.83-2.44 vs median 1.37-1.56.
- Relief: `relieved-by -> router-r2-decode-demand` (pick the decode rank by in-flight input/KV demand: +6.6 % on our
  PP4 stack). With decode radix cache + router session affinity the score fell -4.0 % (single run) and the ranks were
  imbalanced (running/rank 12.5/13.0/8.3/10.4, one rank prealloc frac 0.42); that the imbalance caused the loss is not
  isolated.
  Router `INFERA_PD_DP_RANK_AFFINITY=false` was proposed, never run on DPA; a cross-rank RDMA handoff failure on
  symmetric P8/D8 is second-hand (fixed by restricting decode to the prefill's effective DP rank).
- Prefill-side analogue (teammate, aggregated TP4 C48, second-hand): session pinning left DP0 with 5.95M new tokens /
  1,029 prefill steps vs DP2 3.17M / 726 (balanced lower bound 809 eager steps vs 1,824 actual); the proposed fix is to
  place new sessions by each rank's pending prefill tokens (not run).
- `related -> idle-padding-rank-faults`: idle / padding ranks have been a repeated fault source (eager IDLE draft step,
  DP-padding bugs with attn_tp > 1 + MTP); test them explicitly.

### S4 `decode-frontend-cpu` — frontend / host CPU [agnostic]

- Tokenizer/detokenizer workers: a teammate's 3P1D decode TokenizerManager sat at 101 % CPU (decode TTFT 30 s while
  prefill finished in 3 s, stream interval 1, 144-176 streams); 4 workers gave +13.6 % (second-hand). On our stacks:
  tokenizer 4 +1.7 / -2.3 % (signs disagree), detokenizer 4 -0.4 % (TTFT p90 +9 %). Detokenizer count is forced to 1
  only with `--skip-tokenizer-init` (code read).
- Streaming: `--stream-interval 30` +0.9 % (inside noise, kept; decode bootstrap p90 1.19 -> 0.82 s); then
  `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8` +0.35 % (TTFT p90 9.90 -> 9.04 s). Teammate code read (second-hand):
  v0.5.21 sends when `len(output_ids) % k == 1`, so the first token is immediate and output events drop to ~1/k;
  official GLM-5.2 multi-node SGLang recipes use 30 (Dynamo, B200/GB200/GB300) or 60 (H200), an AMD DSv4
  sglang-router recipe uses 20 with 8 tokenizer workers.
- Host syncs on the step path: v0.5.21 decode schedulers spent 65-76 % of the main thread in a
  `synchronize` (`resolve_seq_lens_cpu`) plus 12-23 % in `seq_lens.max().item()` (py-spy; main thread ~88 % blocked on
  the GPU; one helper thread per scheduler at ~99 % CPU was the ROCr KFD event-wait thread); a teammate saw the same
  `.item()` at 12-14 % of the scheduler thread on v0.5.19 (second-hand); on v0.5.22 the EAGLE verify
  prep blocks on a `.item()` in `graph_variants.select`, GPU idle >= 0.86 ms/step (1.7 %; upper ~3.8 % is inference).
  Removing the v0.5.21 sync with a host-side lower bound (S09) gave no measurable gain. Rank 0 also had four 40-43 ms
  syncs in `build_eagle_disagg_draft_input` on prefilled-request arrival.
- DP controller: one decode process at 99.9 % CPU = NOBLOCK zmq recv loop (`data_parallel_controller.py:906`); a
  blocking `poll(timeout=1000)` patch removed it from the top-CPU list but scored -1.7 % (neutral).
- Upstream ideas (Infera PR #209, ATOM recipe analysis; second-hand): API GC stalls fix +1.9 % at C64; reusing prefill token ids instead of
  decode re-tokenization +0.5 % (our P17, not run).
- Lesson: check frontend process CPU before calling a leg GPU-bound; once the GPU step dominates (decode GPU 100 %),
  host knobs stay within noise.

## Sources

- Pack-up llrepro-c104-tail (2026-10-28): README run table (llr37 x3, llr50-52), DP-controller poll diff, site env of
  the best stack.
- Pack-up llrepro-garblefree-sweep (2026-10-28) and optimization ledger rows A-3/4/6/12/13/14/40/41/50/52.
- Pack-up llrepro-c96-bottleneck (2026-10-26): README "Bottleneck at C96", bneck table of llr24.
- Pack-up llrepro-kf-ar-topk (2026-10-24): results, "Where the time goes at llr7"; pack-up llrepro-pp4-dpa4
  (2026-10-24): teammate kit README note 6, llr4.
- Pack-up llrepro-atomdyn-tune (2026-10-25): llr7r trace report §2.3-2.4, llr13 site env.
- Pack-up dcp4-decode-gmu (2026-10-23): memory probes e7 (custom-AR buffers).
- Pack-ups v0521-cap-c44c48 (R2/R3 research notes), v0521-hicache-sensitivity, v0521-prefill-kv-bottleneck,
  v0521-prefill-mem-hicache-policy, v0521-c48-followups, v0521-offloaderv2-highconc, v0521-1p1d-agentx-c44
  (working process R041-R057), decode-side-prefill-shapes (offline profile), t2sweep-simacc (2026-09-20).
- Pack-up dcp4-pd (2026-10-22): PD queue depths C40/C52.
- Teammate notes (second-hand): mix-v0522-correctness, 2p1d-v0522, 3p1d-tp4-tp8-v0521, p8d8-c80-c112-tracing,
  decode-kv-aware-mtp-radix, agg-tp4dpa-v0521.
- ATOM/Dynamo vs SGLang analysis (2026-10-23) §2.1, §5.1; weekly report 2026-10-19..26.
