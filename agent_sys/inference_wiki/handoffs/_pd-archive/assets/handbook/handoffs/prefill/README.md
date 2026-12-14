# Prefill leg

## Purpose

This is the overview of the prefill branch of the PD-AgentX tuning tree: everything about the prefill instance of a
prefill/decode-disaggregated deployment serving an agentic (multi-turn, long shared prefix) workload. It routes to
three child handoffs (parallel layout, schedule policy, KV / prefix capacity) and covers three sub-items inline
(scheduling basics, chunked-prefill size, where prefill time goes).

Transferability: **[agnostic]** for the decision guide and the measurement methods; sub-item `prefill-step-anatomy`
is **[arch:DSA+MoE]**; all magnitudes are GLM-5.2 on MI355X with simulated MTP acceptance.

The one fact that frames the branch: in PD AgentX the prefill computes few new tokens. In one same-node hour (4
prefill GPUs, C40) the prefill computed 17.9M new tokens (4.9K tok/s across the four GPUs) while 510.8M tokens were
served from the prefix cache; a second run gave 18.8M vs 539.6M. The prefill is therefore bound less by FLOPs than by
(a) how much prefix it can keep on the device, (b) how it orders and slices work (queueing, head-of-line blocking,
rank imbalance), and (c) host-side gaps between steps. It binds the end-to-end throughput until the decode becomes
the binding leg (on the final GLM-5.2 stack the decode bound at C96+, and at C104 the prefill queue was again
non-empty in 63-82 % of time bins, teammate runs, second-hand).

Takeaway for a new model:
1. Measure before tuning: new vs cached prefill tokens, prefill queue occupancy and queue time, GPU prefix-hit rate,
   per-rank (and instance-level) busy time, and the effective per-rank chunk after DP adjustment.
2. If misses are capacity-caused (hit rate below theoretical, score orders with device KV): buy prefill KV
   (`prefill-kv-capacity`; cheapest first: mem fraction, host tier, weight offload).
3. If a DP-attention prefill is queue-bound with uneven ranks under long context: switch to one TP1 x PPn instance
   (`prefill-pp4-tp1`); it was the largest prefill-side structural step on GLM-5.2 and the base of the 37-48k stacks.
4. If one long cold request blocks short ones on the same rank: `--schedule-policy shortest-prefill-first`
   (`prefill-spf`), watching the TTFT max against the client timeout.
5. Re-sweep the chunk size after any layout change, both directions (inline `prefill-chunk-size`); 8192 won on PP4.
6. Then attack the step itself only with a per-step, cross-rank view (inline `prefill-step-anatomy`): on GLM-5.2 the
   prefill GPUs were only ~52-54 % busy (teammate trace, second-hand), so inter-step gaps, not kernels, were first-order.

## Tree position

- Parent handoff: `root` (PD-disaggregated AgentX throughput tuning knowledge tree, distilled from GLM-5.2 on
  MI355X, SGLang + Mooncake RDMA: 20.7k -> 48.2k tok/s/chip).
- Child handoffs:
  - `prefill-pp4-tp1` - PP4 x TP1 prefill instead of TP4/DP4-attention prefill (its own child: `pp-comm-overlap`).
  - `prefill-spf` - Shortest-prefill-first schedule policy (tree position: under the inline `prefill-scheduling`).
  - `prefill-kv-capacity` - Prefill device KV / prefix-cache capacity as the lever (its children: `offloaderv2`,
    `hicache`; grandchild `hicache-evict-headroom`).
- Sub-items covered inline (no handoff of their own), see "Sub-items":
  - `prefill-scheduling` - Prefill scheduling: policy, chunk size, delayer (direction).
  - `prefill-chunk-size` - Chunked-prefill size (knob), child of `prefill-scheduling`.
  - `prefill-step-anatomy` - Where prefill time goes (step anatomy, miss decomposition) (item).
- Cross-links (edges from tree.final.json):
  - `prefill` itself: no edges.
  - `prefill-chunk-size`: `related -> transfer-metric-semantics` (KV-transfer latency tracks the PP iteration period).
  - `prefill-step-anatomy`: `related -> sparse-mla-2gib`, `related -> aiter-gemm-retune`; incoming
    `sparse-mla-2gib related -> prefill-step-anatomy`, `model-intake feeds -> prefill-step-anatomy`.
  - Children (see their handoffs): `prefill-pp4-tp1` `requires -> router-dp-rank-affinity`,
    `requires -> prefill-mtp-seed`, `supersedes -> offloaderv2`; `prefill-kv-capacity`
    `found-by -> capacity-probe-truncation`, `measured-by -> bottleneck-localization`.
- Related elsewhere in the tree: `prefill-delayer-agg` (prefill delayer / prefill max-running, under
  `shape-pd-vs-aggregated`), `router-prefill-session-affinity`, `router-r1-guard-release`, `bottleneck-history`.

## How to run

Decision guide (order as it worked on GLM-5.2, a prior rather than a rule; measured effect is the child's headline,
details in the child):

| step | check (read this first) | if it shows | apply | measured effect on GLM-5.2 | where |
|---|---|---|---|---|---|
| 0 | new vs cached prefill tokens; prefill queue occupancy; effective per-rank chunk | prefill computes little and/or is rarely queued | do not invest in prefill compute; look at decode / transfer | 17.9M new vs 510.8M cached tokens per hour (same-node C40) | inline `prefill-step-anatomy` |
| 1 | GPU prefix-hit vs theoretical; score vs prefill device KV; computed (miss) tokens; miss decomposition | hit below theoretical, misses capacity-caused (evicted) | raise prefill device KV: mem fraction -> host tier -> weight offload | pf90 (mem 0.90) 23,127 vs q1 22,306 (+3.7 %, C48, single runs, different nodes); synthetic upper bound +16.1 % | `prefill-kv-capacity` |
| 2 | prefill queue p90, per-rank load of a DP-attention prefill, decode slack | queue-bound (seconds) with rank imbalance | one TP1 x PPn instance over the same GPUs | ppdc1 27,426 vs dcpx11 25,197 (+8.8 %, C56, single run, bundled with SPF, write_back, no OffloaderV2, prefill mem 0.88 and decode-side memory changes); queue p90 13.74 -> 0.14 s | `prefill-pp4-tp1` |
| 3 | share of busy time where one request fills the chunk; rank idle while another queues | head-of-line blocking by long cold requests | `--schedule-policy shortest-prefill-first` (hrrn as aging fallback) | teammate 2P1D C176 30,659 -> 35,377 (+15.4 %, one pair, second-hand); TTFT max 685 s | `prefill-spf` |
| 4 | PP0 batch rate, KV-transfer latency, TTFT p50/p90, prefill queue p90 | after any layout change | sweep `--chunked-prefill-size` = `--max-prefill-tokens` both ways | PP4: 8192 best (teammate 16k -> 8k +3.1 %; ours 8k -> 16k -2.2 %, 8k -> 4k not kept) | inline `prefill-chunk-size` |
| 5 | aligned per-step trace of all prefill ranks: busy vs pre-step idle and its causes | GPU busy far below 100 % with gaps between steps | remove host-side blocking (eviction fence, early-send sync, PP handshakes) before kernel work | prefill GPU 52-54 % busy at C104 (teammate trace); eviction headroom +2.8 % mean of 2 (teammate, in `hicache-evict-headroom`) | inline `prefill-step-anatomy`, `pp-comm-overlap`, `hicache` |

Suggested procedure on a new model (guidance, not a checklist; the GLM-5.2 values above are priors):
1. Analyse before spending GPU hours (see "Open directions" for the code paths, upstream searches and traces): from
   the logs and `/metrics` of a run you already have, name the hypotheses for the prefill-side limit (capacity
   misses, queueing / head-of-line blocking, rank imbalance, inter-step gaps) and plan only the runs that can tell
   them apart. If the analysis already rules a lever out (e.g. the chunk cap never binds), skip that run.
2. Run the reference at its concurrency knee; collect the prefill log, `/metrics`, and the bench JSON. `items/command`
   (`newcached`, `chunk`, `queue`, `steptime`, `beats`) gives the step-0 numbers quickly.
3. Pick the row whose signal is larger (queue seconds vs hit shortfall) and re-diagnose after it: on GLM-5.2 the
   binding stage moved after every structural win (`bottleneck-history`).
4. One variable per run at the same concurrency, nodes and warm state worked best for attribution; compare against a
   replicated reference (noise on the 4+4 stack at C80 was about +-0.9 %, 3 runs each of two configs). Reproducing
   the control in the same run state matters for correctness of the attribution (see Watch out, first-run confound).
5. A change is convincing when the gain exceeds the noise band and qps, TTFT and the prefill queue move together;
   report qps and mean ISL next to the score (the closed-loop mix drifts > 3 %). If several one-knob changes in a row
   land inside the noise, step back to a structural option (see "Open directions") instead of polishing the knob.

The command items and result checks are a minimum bar to save tokens, not a gate; polishing formatting trivia is
wasted effort. The warnings that do matter are the correctness ones (simulated acceptance, PP comm-overlap race).

Knobs that live in this branch (prefill leg only):

| knob | role | GLM-5.2 value on the best stack | detail |
|---|---|---|---|
| `--tp-size 1 --pp-size 4`, `SGLANG_PP_LAYER_PARTITION=20,20,20,18` | parallel layout | PP4 x TP1 | `prefill-pp4-tp1` |
| `--chunked-prefill-size N --max-prefill-tokens N` | chunk per step (global; divided by the DP size under DP attention) | 8192 | inline `prefill-chunk-size` |
| `--schedule-policy shortest-prefill-first` | order within a rank | on | `prefill-spf` |
| `--mem-fraction-static` | device KV / prefix capacity | 0.88 on PP4 (0.90 best same-node; 0.91 prepared, not run) | `prefill-kv-capacity` |
| `--enable-hierarchical-cache --hicache-size ... --hicache-write-policy write_back` | host prefix tier | 250 GB per stage, write_back | `hicache` |
| `--pp-async-batch-depth 1`, `SGLANG_PP_COMM_OVERLAP=1` (+ chunk-wait patch) | PP pipelining | on | `prefill-pp4-tp1`, `pp-comm-overlap` |
| speculative (EAGLE) flags identical to the decode | draft KV seed for the decode | on | `prefill-mtp-seed` |

## Result

All throughput numbers are AgentX total tok/s per GPU over all GPUs of both legs ("tok/s/chip"), with simulated MTP
acceptance (3.61 at EAGLE 5/1/6, 2.99 at 3/1/4): throughput only, no correctness claim. Most are single runs.

Children's headline results (the comparison table of this branch):

| child | change | reference | value | delta | C | shape | date | status | evidence |
|---|---|---|---|---|---|---|---|---|---|
| `prefill-pp4-tp1` | TP4/DP4-attention prefill -> one PP4 x TP1 instance (bundle) | dcpx11 25,197 | ppdc1 27,426 | +8.8 % | 56 | cross-node 4+4, DCP4 decode, v0.5.22 | 2026-10-23 | kept | experiment, single run, bundled (SPF, write_back, no OffloaderV2, prefill mem 0.88, decode empty_cache + decode mem 0.88) |
| `prefill-pp4-tp1` | TP4/DPA prefill (cold, no prefill MTP) -> PP4 x TP1 + prefill MTP + chunk 8k (teammate) | TP4/DPA 27,453 | 29,071 | +5.9 % | 88 | 4+8 (12 GPUs) | 2026-10-21 | kept | second-hand, single run, bundled with prefill MTP (PP4 alone not isolated) |
| `prefill-spf` | fcfs -> shortest-prefill-first | a1-wb 30,659 | a1-spf 35,377 | +15.4 % | 176 | teammate 2P1D, 16 GPUs | 2026-10-20 | kept | second-hand, 1 pair |
| `prefill-kv-capacity` | prefill mem 0.88 -> 0.90 (KV 2,433,088 -> 2,541,376 tok/DP) | q1 A3 22,306 | pf90 A2 23,127 | +3.7 % | 48 | same-node 1P1D P4D4, DPA both legs, v0.5.21 | 2026-10-14 | kept | experiment, single runs, different nodes |
| `prefill-kv-capacity` | synthetic upper bound: prefill keeps 8 of 256 experts (KV 3,670,016 tok/DP) | q1 A3 22,306 | x8p A2 25,905 | +16.1 % | 48 | same as above | 2026-10-13 | info (probe) | experiment, non-faithful model |
| `prefill-kv-capacity` | teammate: prefill GPU KV 3,143,424 -> 3,400,000 tok/rank | A0 161.66 output tok/s/GPU | 161.86 | +0.12 % | 80 | P8D8 cross-node | 2026-09-24 | neutral | second-hand |

The full sequence on GLM-5.2: the prefill-capacity work (mem fraction, OffloaderV2, HiCache) carried the same-node
v0.5.21 phase (to ~23.8k); the PP4 prefill (with SPF, write_back, no OffloaderV2) then lifted the cross-node stack and
became the base of the 4+4 runs (37,392 reproduction -> 48,204 mean of 3 at C104, llr37 = the best stack run); chunk
8192 was confirmed in both directions on that stack. Within this branch, SPF was never ablated on our PP4 stack, and
PP4 was never separated from its bundle.

Inline sub-item results (chunk size and step anatomy) are in "Sub-items" and in `items/result/runs.csv`.

Noise and replicates: 4+4 stack at C80 about +-0.9 % (llr14 config 43,043 / 42,366 / 42,659; llr21 config 3 runs);
best stack llr37 3 runs 48,713 / 48,103 / 47,795. Same-node v0.5.21: fresh C40 replicates 19,335-20,371 and the same
config on two nodes 9.3 % apart, so single cross-node-pair comparisons there are weak.

## Environment

Placeholder form; details in `items/env/environment.md`.

- 2 nodes x 8 AMD Instinct MI355X (288 GB HBM each); one prefill and one decode instance of 4 GPUs each
  ("4+4"), `<prefill-node> -> <decode-node>` cross-node over Mooncake RDMA (one NIC per GPU); earlier phase same-node
  P4D4 (prefill GPU0-3, decode GPU4-7 of one node). Teammate shapes: P8D8, 2P1D, 4+8.
- `${IMAGE}`: SGLang v0.5.21-based (same-node phase) and v0.5.22-based (PP4 / 4+4 phase) ROCm images + local patches;
  teammate P8D8 analyses on SGLang 0.5.19. Mooncake transfer engine, aiter (gfx950), RCCL.
- Model: GLM-5.2 MXFP4 (`${MODEL_DIR}`): 78 layers, MoE 256 routed experts, MLA latent KV (fp8_e4m3), DSA sparse
  attention with an indexer, EAGLE MTP draft layer.
- Workload: AgentX closed-loop agentic mix, 3600 s scored window, mean ISL ~110-130k tokens.

## Watch out

- Simulated acceptance: every score here ran with `SGLANG_SIMULATE_ACC_LEN`; the 48k stack garbled under real
  acceptance (case `best-stack-garble`: exposed by `SGLANG_PP_COMM_OVERLAP=1` / `--pp-async-batch-depth 1`; root cause
  a missing stream-ordering gate, fixed by the "v3" chunk-wait patch - teammate code read + experiments, second-hand).
  Never present these numbers as correct-output throughput.
- The prefill is rarely FLOP-bound in PD AgentX (17.9M new vs 510.8M cached tokens/h). That conclusion is an
  inference from counters, not an A/B; verify on the new model before skipping prefill compute work.
- `--chunked-prefill-size` is global and divided by the attention-DP size (log: "chunked prefill size is adjusted
  from 32768 to 4096" under DP8). Read the effective per-rank value from the log or server-info.
- First-run confound: "chunk 65536 costs -9.8 %" was withdrawn - the exact replicate of the reference was equally
  low on a fresh stack. Reproduce the control under the same run state before attributing a delta.
- Larger chunks are a memory risk: chunk 65536 under DPA crashed with HSA_STATUS_ERROR_OUT_OF_RESOURCES ~60 min in
  (g4k1 A2; cause not established), and in e2e prefill VRAM rose to 281-283 GB of ~288 GB. Also check whether the chunk even binds (there, mean new tokens per
  batch were 4,947-7,355, below the 8,192 per-rank cap).
- Instance busy >> per-rank compute under DP attention (C176 83 %/78 % vs 48 %/46 %; teammate 2P1D, second-hand):
  in the teammate's reading one rank's prefill keeps the whole DP group stepping. Judge balance by per-rank miss (compute) tokens, not by hit rate or logical tokens.
- Profiling perturbs: llr7r (profiled replicate) scored 38,935 vs llr7 41,679; prefill trace save ~45 s per stage
  blocks the pipeline. Profile a replicate, never the scored run.
- ROCm trace artifacts: module totals were contaminated by bogus long kernels (late end timestamps); use per-step
  medians of steady kernels. NCCL time on middle PP stages is mostly waiting for upstream, not communication.
- Chunk continuation priority: the scheduler adds the existing chunked request first, so a 663,758-token request
  (163 chunks, 184 s) blocked a 1,260-token miss for 166 s on the same rank. A fairness patch was deliberately not run
  (it only moves the wait); SPF was the adopted answer.
- Open: SPF not ablated on the PP4 stack; PP4 gain not separated from its bundle; prefill mem 0.91 on the final stack
  not run; chunk 4096 vs 8192 confounded by a decode mem difference.
- Full list: `items/watchout`.

## Open directions

- Not tried / not isolated (GLM-5.2): SPF ablation on the PP4 stack; PP4 alone vs its bundle (SPF, write_back, no
  OffloaderV2, mem 0.88); prefill mem 0.91 on the final stack; chunk 4096 vs 8192 (decode mem confound); chunk 65536
  under DPA (-9.8 % withdrawn, OOR cause unknown); the chunk-continuation fairness patch; decode chunked-prefill 64;
  the mechanism of the inter-step gaps beyond the cited trace reads.
- Could flip on another model / hardware (inference): "prefill computes little" rests on ~18M new vs ~510-540M cached
  tokens/h at mean ISL ~110-130k; lower prefix reuse or shorter contexts make prefill FLOPs first-order. PP4 > DPA
  came from a queue-bound DPA prefill with rank imbalance under 500K+ contexts; short uniform requests shrink that tail.
  The 8192 chunk optimum is tied to the PP4 period and GLM step times (sparse MLA ~100 ms/step).
- If this lever stalls (several one-knob runs in the noise): re-diagnose the binding leg (`bottleneck-localization`,
  `decode-bound-diagnosis`), then try a structural option: P:D ratio / instance count (`shape-pd-ratio-instances`;
  2P1D won above ~C88 for the teammate, P:D > 1 and DEP decode untested here), async CPU KV tier (`async-cpu-tier`,
  open), decode prefix reuse vs PD re-send (`context-resend-decode-radix`, `shape-pd-vs-aggregated`), eviction-fence
  removal (`hicache-evict-headroom`, E2 unmeasured). Keep some budget for one of these.
- Cheap analysis first. Code (LSP / serena): `scheduler.py` prefill admission (chunked_req first, shared
  `PrefillAdder` budget), the DP chunk division (`parallel_hook.py:310`, v0.5.21 overlay),
  `process_batch_result_disagg_prefill` (`prefill.py:962`, where a 16k/DP step sat in torch synchronize), HiCache
  `evict_for_alloc`. Upstream (`gh search issues/prs`, sglang): chunked prefill, schedule policy, PP prefill, HiCache
  eviction; GLM-5.2 examples PR #42553 (GTT host pool), PR #37152 (host-pool widening, never A/B'd), Infera PR #209 (ATOM recipe analysis, second-hand).
  Logs / metrics: `#new-token` vs `#cached-token`, prefill queue occupancy and p90, effective per-rank chunk, new
  tokens per batch vs the cap, per-rank miss tokens, an aligned cross-rank step trace.
- What decides it (inference): new tokens per batch below the cap -> a larger-chunk run is unnecessary; queue empty
  most of the time -> layout / policy runs are unnecessary; misses mostly growth / first-seen (GLM 3.39 of 3.64 %) ->
  more prefill KV has little to recover; queue p90 in seconds with rank imbalance -> the PP-vs-DPA run is decisive.

## Sub-items

### prefill-scheduling - Prefill scheduling: policy, chunk size, delayer

[agnostic] How the prefill picks and slices work. Facts that apply to any SGLang-style prefill:

- Per-round budget: the scheduler adds the existing `chunked_req` first, then walks the waiting queue; the per-rank
  chunk budget of a round is shared by all requests in it, and admission stops at the first non-CONTINUE result
  (code read, teammate, P8D8 C80, 2026-09-28, second-hand). With agentic contexts of 500K+ tokens this makes head-of-line
  blocking per DP rank the dominant prefill tail: with prefill affinity, 546 requests (5.33 %) queued > 10 s and
  contributed 72.19 % of all queue time; 436 of them had miss <= 4K; 198 had >= 80 % of their wait overlapping a
  same-rank forward > 30 s (correlation, not a full causal proof; status open).
- Policy: shortest-prefill-first is the lever that addressed this (`prefill-spf`); fcfs was the default.
- Chunk size: next sub-item. Prefill delayer and prefill max-running are covered under `prefill-delayer-agg`
  (mostly aggregated serving).

### prefill-chunk-size - Chunked-prefill size

[agnostic method, values specific]. Knobs: `--chunked-prefill-size N --max-prefill-tokens N` (harness variables
`PP4_CHUNK` / `PREFILL_CHUNK_SIZE`). Under DP attention the per-rank chunk is N / dp_size
(`parallel_hook.py:310` in the v0.5.21 overlay; logged at startup). Under PP the chunk sets the PP iteration period,
and KV release waits for PP consensus passes (teammate reading, second-hand), so the KV-transfer latency metric tracks
the period (llr17b: latency fell with the period, iterations per release 3.0 -> 3.7, i.e. not a fixed count;
`transfer-metric-semantics`).

| run (label) | layout | change | C | reference | value | delta | status | evidence | date |
|---|---|---|---|---|---|---|---|---|---|
| teammate PP4 chunk 8k | 4+8, PP4 prefill + TP8 decode | 16384 -> 8192 | 88 | 28,202 (16k) | 29,071 | +3.1 % | kept | second-hand | 2026-10-21 |
| llr38 | 4+4 PP4 + DPA4 (llr35 stack) | 8192 -> 16384 | 96 | C96 mean 47,897 | 46,862 | -2.2 % | rejected | experiment, single run | 2026-10-27 |
| llr17b | 4+4 PP4 + DPA4 (llr14 stack) | 8192 -> 4096 (decode mem 0.92) | 80 | llr14 config mean 42,689 (single llr14 43,043) | 42,225 | -1.1 % (-1.9 % vs single) | not kept (neutral) | experiment, single run | 2026-10-25 |
| llr17 | same, decode mem 0.93 | 8192 -> 4096 | 80 | - | crashed (OOR) | - | void | experiment | 2026-10-25 |
| teammate 4K -> 8K/rank | P8D8 DPA, same-node A/B | 32768 -> 65536 (4096 -> 8192/rank) | 80 | 20,602.16 | 19,681.15 | -4.47 % | rejected | second-hand, single sequential pair | 2026-09-23 |
| g4k1 | same-node P4D4 DPA, v0.5.21 | 32768 -> 65536 (8192 -> 16384/rank) | 56 | baseline band ~21,289 (A1 20,530-21,291) | A1 21,092; A2 crashed (HSA OOR ~60 min) | ~-1 % | rejected / A2 void | experiment | 2026-10-21 |
| e2e | same-node P4D4 DPA, C40 | chunk 65536 (+ xferlog) | 40 | 21,696 | 19,565 | -9.8 % | attribution withdrawn (first-run class; replicate of the reference gave 19,640) | experiment | 2026-10-11 |

What moved inside the runs:
- Teammate PP4 16k -> 8k (C88): TTFT p90 18.69 -> 12.10 s (small < 2k requests waited for a 16k batch to traverse 4
  stages), per-request prefill_forward / transfer 4.30 / 4.63 -> 2.76 / 2.78 s. Long cold >= 32k TTFT p90 grew to
  224 s under SPF.
- llr38 (16384): PP0 batches 1.93 -> 1.34/s, TTFT p50 5.0 -> 6.5 s, KV-transfer latency p50 2.0 -> 3.0 s.
- llr17b (4096): KV-transfer latency p50 1.51 -> 1.17 s (-23 %), iteration period ~500 -> ~317 ms (-37 %),
  TTFT p50 3.19 s but p90 10.64 s, prefill queue p90 0.9 -> 3.6 s, PP0 3.15 batch/s, prefill queue-req mean 4.53.
  This tested the hypothesis that the ~1.5 s transfer floor is ~4 PP iterations: latency fell with the period
  (iterations per release 3.0 -> 3.7) but queueing grew. Caveat: decode mem 0.92 vs 0.93 in the reference.
- Teammate DPA 4K -> 8K/rank: TTFT p50 5.775 -> 7.230 s; prefill queue -5.27 % but forward envelope +47.88 %;
  miss >= 32K group chunks 19.49 -> 10.15 per request but per-chunk envelope 1.019 -> 2.042 s. Fewer chunks did not
  shorten total service.

Rule: sweep the chunk both ways after every layout change; under PP prefer the smaller value that does not grow the
prefill queue (8192 on GLM-5.2); under DPA check that the per-rank chunk binds (new tokens per batch vs cap) before
raising it. Not tried: decode-side chunked-prefill 64 (no evidence it binds).

### prefill-step-anatomy - Where prefill time goes

[arch:DSA+MoE] for the shares; [agnostic] for the methods.

| measurement | value | context | evidence |
|---|---|---|---|
| new vs cached prefill tokens per hour | 17.9M vs 510.8M (r4 A2); 18.8M vs 539.6M (r5b A1) | same-node P4D4, prefill TP4+DPA4 HiCache 450 GB, DCP4 decode, C40 | experiment (counters) |
| PP0 module shares (all 30 steps incl. stalls) | MoE 23.1 %, DSA indexer 21.9 %, sparse MLA 18.7 %, scheduler IO 17.4 %, linear 14.8 %, norm 3.3 % | best-stack-like 4+4, C104 (teammate trace, llr37 + chunk-wait patch v3) | experiment, second-hand, contaminated by trace artifacts |
| PP0 steady per-step kernels | sparse MLA ~95-109 ms/step (stable); fp8_mqa_logits 21-35 ms; MoE stage1 ~21 ms | same trace | experiment, second-hand |
| steady-state shares (clean old trace) | sparse MLA ~44 % (5.2 ms/layer), MoE 17 %, BF16 GEMM 15 %, indexer logits 7 %, absorb bmm 5 %, q_b 5 %, top-k 3 % of ~237 ms/step | 4+8 C88, K5, 10-23 trace | experiment, second-hand |
| 10-23 PP4 breakdown, real acceptance | PP0 busy 88 % of span; sparse MLA 18.3 %; Memcpy HtoD 11.4 % (later shown to be async side-stream copies; PP0-unique real GPU work ~30 ms/step); middle stages NCCL 26.7 / 26.3 % = waiting | 4+8 C88 | experiment, second-hand |
| batch content | median ~8,185 new + ~105k cached tokens, 2 sequences per PP0 beat | C104 (teammate trace) | experiment, second-hand |
| beat vs cached context | p50 367 ms (0-50k cached) -> 438 ms (> 400k cached); beat p10/p50/p90/p99 257/381/940/1,633 ms | C104 (teammate run) | experiment, second-hand, correlation only |
| GPU busy | ~52-54 %; per-step GPU work ~245 ms, idle between steps 155-212 ms median; scheduler thread 35 % blocked in write_back eviction (79 % of it waiting for the running forward) | C104 | experiment, second-hand |
| aligned critical path (4 stages, 27 steps) | busy 236-247 vs pre-step idle 188-222 ms/step; own launch delay PP0 27 / PP1 61 / PP2 22 / PP3 5 ms | C104 | experiment, second-hand |
| prefill queue occupancy | queue non-empty in 82 % of bins (base) -> 63 % (HiCache 500 GB + eviction headroom); uncached throughput 14,741-15,624 tok/s per PP4 instance | C104 | experiment, second-hand, single runs |
| miss decomposition | 3.64 % = conversation growth 2.22 + first-seen session 1.17 + evicted prefix 0.24 (~62 requests/h lost their whole prefix, ~6 % of new compute); 64-token page alignment ~30 tokens/request | 1P (PP4) C112 | experiment, second-hand |
| step time from logs (TP4/DPA, 8192/rank) | cached = 0: n 8,701, p5/p50/p95 0.64/1.27/2.10 s; cached > 0: n 733, 0.37/1.42/3.20 s | pf90 prefill log | experiment |
| instance vs per-rank busy (DPA) | C176 instance 83 %/78 % vs per-rank compute 48 %/46 %; C64 45-50 % vs 14-16 % | teammate 2P1D v0.5.22 | experiment, second-hand |
| per-rank balance | miss rate 11.0-32.9 % per rank, but miss tokens 2.69M-3.11M (CV 5.1 %) | teammate P8D8 C144, partial 1,002 s | second-hand |
| profiled PP4 + DPA4 stack | prefill PP stages 71-76 % busy with 88-101 ms inter-step gaps (serial CPU handshake; 3.8 ms real p2p); RDMA mean 8 % of line rate | llr7r C80 | experiment |

Reading for a new model: gaps (host-side blocking, PP handshakes, eviction fences) were first-order on GLM-5.2;
among kernels the sparse MLA dominates (see `sparse-mla-2gib` for its > 2 GiB pool slow path) and dense BF16 GEMMs are
next (`aiter-gemm-retune`). Step time grows with the cached prefix even at a fixed chunk, so size throughput models
with the cached-context distribution. Mechanisms for the gaps beyond the cited trace reads are not established.

Methods (commands in `items/command`):
- New vs cached tokens from the prefill log (`#new-token`, `#cached-token`).
- Step-time percentiles from back-to-back prefill log lines on the same rank (previous line pending >= chunk, step =
  full chunk); includes scheduling gaps, not pure kernel time.
- Beat binning by summed cached tokens of the batch.
- Aligned multi-rank critical path for PP (per-rank profiles alone blame whoever waits).
- Miss decomposition per request (growth / first-seen / evicted) before buying more cache.

## Sources

- pack-up dcp4-pd (2026-10-22): design note "PD vs mixed decode diff", HANDOFF r5b.
- pack-up v0521-1p1d-agentx-c44 (2026-10-12): working process R037-R040, notes §2.
- brief "same-node KV transfer slow" (2026-10-20) §2.2; pack-up v0521-cap-c44c48 research R3 §4.
- pack-ups v0521-g4tune-xfer (2026-10-20), v0521-baseline-xnode-g3g4 (2026-10-22), v0521-idxshare-maf-fix ledger.
- pack-ups llrepro-ppcomm-c88 (2026-10-25), llrepro-c104-conc (2026-10-27), patch-inventory config findings (2026-10-27).
- optimization ledger (sections A, B, C, F); v0521 debug ledger entries 2026-10-19..10-27.
- pack-up v0521-offloaderv2 (2026-10-15), research note "offv2 cost" §3.
- teammate notes: P8D8 C80/C112 tracing (2026-09-22/23), session-affinity follow-up (2026-09-28), experiment summary
  (2026-10-08), 2P1D v0.5.22 (2026-10-20/21), prefill CAR profile (2026-10-23), prefill-opt (2026-10-27/28),
  P8D8 C144 runtime RCA (2026-09-22).
- child handoffs `prefill-pp4-tp1`, `prefill-spf`, `prefill-kv-capacity` (headline results).
