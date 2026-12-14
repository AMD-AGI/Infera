# Prefill device KV / prefix-cache capacity as the lever

## Purpose

This branch covers one tuning direction: **give the prefill leg more KV capacity so its prefix (radix) cache keeps
more of each agent session, and fewer prompt tokens are recomputed.** In PD-disaggregated serving of a long
multi-turn agentic workload (AgentX: mean input ~142-145k tokens per request in these runs, theoretical prefix hit ~0.96-0.97 as reported in a teammate's runs of the same workload, second-hand; measured overall hit here 0.93-0.95), every
turn re-sends the whole context; what the prefill does not find in its cache it must compute again. When the prefill
device KV pool is too small for the working set, the GPU hit falls, computed tokens rise, the prefill queue and TTFT
grow, and the closed-loop client sends fewer requests.

Transferability: **[agnostic for high prefix-reuse workloads]** (any model, any engine with a prefix cache on the
prefill leg). The children add architecture-specific ways to buy capacity: `offloaderv2` is [arch:MoE], `hicache`
is [agnostic] with a [arch:DSA] memory caveat. The numbers are GLM-5.2 specific.

Takeaway for a new model:

1. First prove that prefill KV capacity binds: on GLM-5.2 at same-node C48 the score ordered with prefill device KV
   per DP rank (2.43 M tokens -> 22,306; 2.54 M -> 23,127; 3.32-3.67 M -> 25,297-25,905, the last two synthetic),
   while the prefill GPU hit rose 0.839 -> 0.950 and TTFT mean fell ~12 s -> 5-6 s. A capped control (same hack,
   KV capped back) scored like the baseline (22,489 vs 22,306), so the gain tracked KV, not MoE compute.
2. The lever is **regime-specific**: a teammate expanded prefill GPU KV +8 % on a P8D8 shape at C80 with no
   end-to-end gain, and on a 3P1D shape a +7.2 % KV step was flat at C144 (constraint elsewhere) and +5.3 % at C160.
   Capacity pays only where the measured hit is below the theoretical hit and the prefill is on the critical path.
3. Buy capacity in this order: (a) `--mem-fraction-static` on the prefill (free, measure the runtime VRAM peak first;
   inline sub-item `prefill-mem-fraction`), (b) a host KV tier (`hicache`), (c) moving weights off the prefill HBM
   (`offloaderv2`, MoE only). Re-check after every bottleneck move.

## Tree position

- Parent handoff: `prefill` (Prefill leg). Ancestors: `prefill` -> `root`.
- Child handoffs:
  - `offloaderv2` - OffloaderV2: stream MoE expert weights from host to buy prefill KV.
  - `hicache` - Prefill HiCache (host KV tier) (its own child: `hicache-evict-headroom`).
- Sub-items covered inline (see `## Sub-items`): `prefill-mem-fraction` - Prefill `--mem-fraction-static` (knob).
- Cross-links (edges from the tree):
  - `found-by -> capacity-probe-truncation` (the synthetic one-leg expert-truncation probe with a capped control
    that identified this lever).
  - `measured-by -> bottleneck-localization` (queue states / Little's law / prefill queue residence that say whether
    the prefill is the binding stage).
  - `prefill-mem-fraction`: `related -> memory-accounting` (how HBM turns into KV tokens; post-pool free memory).
- Also read (not a tree edge): `decode-mem-fraction` (the decode-side capacity knob; on GLM-5.2 decode KV +32.9 %
  gave only +5.8 %, see Result).

## How to run

Decision guide (which child applies when, in what order):

| step | question / action | read | go to | GLM-5.2 effect |
|---|---|---|---|---|
| 1 | Is the prefill the binding stage? | prefill queue residence, `num_queue_reqs`, TTFT segmentation | `bottleneck-localization` | at C44/C48/C52 prefill queue residence 2.0/3.6/5.2 s grew with C (Little's law on 5-s /metrics) |
| 2 | Is it capacity (not compute)? | GPU prefix hit vs theoretical, computed prompt tokens, prefill `token_usage`, `kv_evictable_tokens`; split probe (relieve the prefill leg, plus a capped control) | `capacity-probe-truncation` | uncapped +16.1 %, capped control +0.8 % -> capacity |
| 3 | Free prefill HBM headroom? | startup log (`Load weight end`, `KV Cache is allocated`, `Memory pool end`) + rocm-smi VRAM sampler over a full bench | inline `prefill-mem-fraction` | 0.88 -> 0.90: +3.7 % (A2, different node); 0.92: A1 +5.2 % vs 0.90 A1 |
| 4 | Host tier on, sized inside the DRAM budget, write policy at the prefill-bound point | HiCache counters (host used, backup, load-back, evicted), computed tokens | `hicache` | shrinking 450 -> 50 GB/rank -9.1 % (confounded); write_back +19.3 % (teammate, prefill-bound 2P1D) |
| 5 | Still capacity-bound, MoE model, PCIe H2D can hide a layer copy? | KV tokens per offload ratio, H2D microbenchmark | `offloaderv2` | KV +6.9 % .. +32.9 %; throughput gain vs no offload not isolated |
| 6 | Bottleneck moved (transfer fix, cross-node, PP prefill, decode kernels)? | repeat 1-2 | - | final PP4 stack: prefill mem 0.91 prepared, never run |

Knobs:

| knob | where | GLM-5.2 values |
|---|---|---|
| `--mem-fraction-static` | prefill server | 0.85 -> 0.88 -> 0.90 -> 0.92 (same-node v0.5.21); 0.88 kit default on the final 4+4 stack, 0.91 prepared |
| `--max-total-tokens N` | prefill server | used only to CAP KV in the control arm (2,433,088 = baseline size); never used to raise it |
| HiCache flags | prefill server | child `hicache` |
| OffloaderV2 flags | prefill server | child `offloaderv2` |

Procedure (a suggested order, not a gate; `items/command` has the commands; skip steps whose answer you already
have from logs):

0. Analyse before spending GPU hours (see `## Open directions`, last bullet): read the existing run's hit split,
   computed tokens, prefill queue and KV composition, and the KV-sizing code path. Run a capacity experiment only if
   that analysis leaves "capacity binds" and "another stage binds" both open.
1. Record a baseline at the scoring concurrency with the A1 fresh / A2 warm protocol and save: score, qps, mean ISL,
   TTFT mean/p95, prefill GPU and CPU (host) hit, computed prompt tokens
   (`server_metrics.tokens.prompt_by_source.computed` in the AgentX JSON), and 5-s `/metrics` per DP rank
   (`token_usage`, `kv_used_tokens`, `kv_evictable_tokens`, `kv_available_tokens`, `num_queue_reqs`,
   `max_total_num_tokens`).
2. Read the KV composition correctly: `kv_used_tokens` counts device-hit prefix locked by active requests, restored
   host hits, new tail and in-handoff KV; it is not compute load (second-hand code reading by a teammate). A low
   `token_usage` with `kv_available_tokens` near zero and a large evictable part = a full prefix cache.
3. Run the split probe (`capacity-probe-truncation`) if the model allows a cheap way to free prefill HBM: uncapped arm
   plus an arm capped with `--max-total-tokens` at the baseline size. Gain in the uncapped arm only -> capacity.
4. Measure the prefill runtime VRAM peak over a full bench (rocm-smi every 5 s). Headroom = peak-to-total gap.
5. Raise prefill `--mem-fraction-static` in steps of 0.01-0.02 while the measured headroom allows; check every
   startup log for KV tokens and post-pool free memory; scan logs for OOM.
6. Then the host tier (`hicache`), then weight offload (`offloaderv2`), each as one variable against a same-node,
   same-concurrency control.
7. When testing capacity, pin the coupled pools: with `--hicache-ratio`, the host pool scales with the device pool,
   so fix `--hicache-size` (teammate lesson from the P8D8 test).

Decision guidance: a capacity step is convincing when (a) GPU hit rises and computed prompt tokens fall, (b) the
score/qps moves outside the run-to-run band at equal or explained ISL, and (c) the scored (warm) run completed without
OOM (a correctness/stability condition, not optional). If KV grows and the hit rises but score and queue do not move,
capacity is probably not binding at that point: spend the next budget on the binding stage instead. These checks are
a minimum bar; polishing extra metrics beyond them is rarely worth the tokens.

## Result

GLM-5.2 MXFP4 on MI355X, AgentX 3600 s, score = total tok/s per GPU (chip). All rows used MTP with simulated
acceptance (3.61, or 2.99 on the final stack): correctness is waived by construction. A1 = fresh stack, A2 = warm
stack after `/flush_cache` (scored). Run labels: q1 = same-node v0.5.21 reference (decode max_running 96, prefill
mem 0.88, HiCache 450 GB/rank write_through); pf90/pf92 = q1 with prefill mem 0.90/0.92; x8p/x8pc/x128p/x8d2 =
synthetic expert-truncation arms (see `capacity-probe-truncation`); llr37 = the best final stack (48,204 mean of 3).

Branch-level evidence (prefill device KV vs score, same-node 1P1D P4D4, TP4/DP4 DP-attention both legs, C48):

| run | prefill KV tok/DP | A1 fresh | A2 warm | vs q1 | TTFT mean / p95 s | GPU / CPU hit | computed prompt tok | date | status | evidence |
|---|---|---|---|---|---|---|---|---|---|---|
| q1 (A3) | 2,433,088 | - | 22,306 | ref | 11.97 / 38.19 | 0.839 / 0.088 | 54.9 M | 2026-10-12/13 | reference | experiment |
| x8pc (8 experts, KV capped) | 2,433,088 | 21,591 | 22,489 | +0.8 % | 12.28 / 43.83 | 0.847 / 0.080 | 55.5 M | 2026-10-13 | control | experiment (synthetic) |
| pf90 (mem 0.90) | 2,541,376 | 21,859 | 23,127 | +3.7 % | 9.30 / 28.76 | 0.860 / 0.071 | 51.0 M | 2026-10-14 | kept | experiment |
| pf92 (mem 0.92) | 2,649,600 | 23,003 | lost (node failure) | - | 7.49 / 23.90 (A1) | 0.930 / 0.024 (A1) | 46.3 M (A1) | 2026-10-14 | open | experiment |
| x128p (128 experts) | 3,318,400 | 24,316 | 25,297 | +13.4 % | 6.23 / 19.47 | 0.944 / 0.005 | 42.8 M | 2026-10-13 | info (non-faithful) | experiment (synthetic) |
| x8p (8 experts, uncapped) | 3,670,016 | 25,347 | 25,905 | +16.1 % | 5.45 / 17.02 | 0.950 / 0.002 | 41.4 M | 2026-10-13 | info (non-faithful) | experiment (synthetic) |
| x8d2 (decode 8 experts; decode KV 3,670,016 = +32.9 %) | 2,433,088 | 22,511 | 23,591 | +5.8 % | 10.43 / 33.44 | 0.857 / 0.076 | - | 2026-10-13 | info (decode KV is secondary) | experiment (synthetic) |

Total prompt tokens per run rose 1.50 G (q1) -> 1.68-1.72 G (x128p / x8p) while computed tokens fell. Prefill
`token_usage` p90 per DP was 0.34-0.54 with the 2.43 M pool vs 0.19-0.22 (x8p) and 0.22-0.28 (x128p); prefill
`num_queue_reqs` mean 1.44-1.67 vs 0.88-0.90; decode retractions 0 in every run.

Children and inline sub-item, headline results:

| item | run | reference | value | delta | conc | shape | date | status | evidence |
|---|---|---|---|---|---|---|---|---|---|
| inline `prefill-mem-fraction` | pf90 A2 (mem 0.90) | q1 A3 22,306 (mem 0.88, other node) | 23,127 | +3.7 % | C48 | same-node P4D4 | 2026-10-14 | kept | experiment |
| inline `prefill-mem-fraction` | pf92 A1 (mem 0.92) | pf90 A1 21,859 (other node) | 23,003 | +5.2 % | C48 | same-node P4D4 | 2026-10-14 | open (no scored A2) | experiment |
| child `offloaderv2` | KV per rank at mem 0.90, G8 .. G2 offload | 2,541,376 (no offload) | 2,717,696 .. 3,378,496 | +6.9 .. +32.9 % KV | - | same-node P4D4 | 2026-10-14/15 | info | experiment |
| child `offloaderv2` | C48 A2 G8/G4/G3 | pf90 A2 23,127 | 22,825 / 23,771 / 23,200 | -1.3 / +2.8 / +0.3 % | C48 | same-node, different nodes | 2026-10-14/15 | neutral | experiment |
| child `offloaderv2` | g3x1 (G3, cross-node) A2 | g4x1 / g4x2 A2 24,362 / 24,896 | 25,376 | +4.2 / +1.9 % | C56 | cross-node P4D4 | 2026-10-21 | kept (vs G4 only) | experiment |
| child `hicache` | hc50 (host tier 50 vs 450 GB/rank) | e2g A2 22,114 | 20,112 | -9.1 % | C40 | same-node P4D4 | 2026-10-13 | info (node/build confounded) | experiment |
| child `hicache` | write_back vs write_through | a1-wt2 25,695 | 30,659 | +19.3 % | C176 | 2P1D, prefill-bound | 2026-10-20 | kept (teammate) | second-hand |
| child `hicache` -> `hicache-evict-headroom` | E1 eviction headroom, 2 runs | llr37-v3 base 48,360 | 49,807 / 49,631 | +2.8 % mean | C104 | 4+4 PP4 prefill -> DPA4 decode | 2026-10-27/28 | kept (teammate) | second-hand |

Where expanding capacity did NOT pay:

| run | change | reference | value | delta | conc | shape | date | status | evidence |
|---|---|---|---|---|---|---|---|---|---|
| C1 (teammate) | prefill GPU KV 3,143,424 -> 3,400,000 tok/rank, host fixed 4,715,200 | A0: output 161.66 tok/s/GPU, total 20,166 | output 161.86, total 20,702 | output +0.12 %, total +2.66 %; TTFT mean +5.17 %, prefill queue +12.36 % | C80 | P8D8 cross-node | 2026-09-24 | neutral (expansion stopped) | second-hand |
| 2a (teammate) | prefill mem 0.85 -> 0.88 (2.27 M -> 2.43 M tok/rank, +7.2 %) + HiCache 400/200 GB/rank | C144 22,340 / C160 21,161 | C144 22,238 / C160 22,279 | flat / +5.3 % | C144 / C160 | 3P1D | 2026-10-14 | kept (widened the plateau, peak not raised) | second-hand |
| q1 (ours) | prefill mem 0.85 -> 0.88 bundled with decode max_running 96 | X1 21,773 | A2 21,862 (A1 fresh 21,433, TTFT 5.91 s) | +0.4 % | C44 | same-node P4D4, different node | 2026-10-12 | kept (not attributable) | experiment |

In 2a, at C144 the prefill cache share went 94.7 % -> 95.9 % and new prefill compute -22 % but throughput did not
move (the constraint there was later traced by the teammate to the decode TokenizerManager; second-hand); at C160 GPU hit 74.1 % -> 77.7 %, TTFT
p90 34.4 -> 28.0 s. In C1, matched request pairs showed host hits -66 % and an inconsistent miss direction.

Noise and replicates: every row is a single run except where stated. Same-node fresh C40 replicates on one node
spanned 19,335-20,371; the same offload config on two nodes differed by 9.3 %; on the 4+4 stacks identical runs
differed by 0.4 % (one replicate pair) to >= 1.6 %. Most same-node rows compare different nodes (q1 on one node, pf90 / pf92 / each synthetic arm
on others); the same-session 0.88 control (pf88) was lost to a node failure. The fresh A1 series orders the same way
as the warm series (x8pc 21,591 / pf90 21,859 / pf92 23,003 / x8p 25,347), which is the strongest support for the
ordering.

## Environment

- Hardware: AMD MI355X nodes, 8 GPUs each (287.98 GiB HBM per GPU), 8 RoCE NICs, 2.7 TiB host DRAM. Shapes:
  same-node 1P1D P4D4 (`<node-A>` GPU0-3 prefill, GPU4-7 decode, KV over Mooncake HIP/IPC), cross-node P4D4 and 4+4
  (`<prefill-node>` -> `<decode-node>`, Mooncake RDMA), teammate shapes P8D8, 3P1D and 2P1D on `<cluster>`.
- Software: `${IMAGE}` (SGLang v0.5.21-based ROCm image + local patches; sglang `0.5.21.dev20261008+g11b1fb21de`) for the
  same-node rounds; a v0.5.22-based image for the final 4+4 stack. Mooncake transfer engine, aiter MoE backend.
- Model: GLM-5.2 MXFP4 (`${MODEL_DIR}`): MoE (75 of 78 layers), MLA latent KV fp8_e4m3, DSA sparse attention with an
  indexer, MTP. Prefill device KV 55,226 B per token per DP rank (measured: KV size / tokens; it equals 44,928 B MLA
  KV + 10,296 B DSA indexer, an inferred split).
- Serving (same-node rounds): TP4 / DP4 DP-attention both legs, prefill chunked prefill 32768, HiCache 450 GB/rank
  write_through, decode mem 0.95, max_running 96, EAGLE 5/1/6, `SGLANG_SIMULATE_ACC_LEN=3.61`.
- Client: InferenceX AgentX (aiperf), 3600 s scored window, warm-stack protocol.

Details: `items/env/environment.md`.

## Watch out

- **Ordering, not causality.** The KV-vs-score series is single runs on four different nodes, and the synthetic arms
  also change MoE weights and compute (x128p had 180 empty-content errors per bench). The capped control is what ties
  the gain to KV; the mechanism (radix reuse -> fewer recomputed tokens -> shorter prefill queue) is inferred.
- **Regime-specific.** Two teammate tests (second-hand) found capacity neutral: P8D8 C80 (output +0.12 %, TTFT and
  prefill queue worse; the teammate's leading hypothesis is prefill chunk service cost, not established) and 3P1D C144
  (another stage bound). Expect it to matter near the concurrency knee of a prefill-bound
  stack, and re-check after each bottleneck move. On the final 4+4 stack (PP4 prefill, C104) the prefill GPU hit was
  noted as 0.42 with 0.21 from the CPU tier in the run plan; the mem 0.91 test there never ran.
- **Past the knee the hit collapses.** GPU hit fell as concurrency rose beyond the sweet spot: x8d2 0.857 (C48) ->
  0.800 (C52); the offload configs at C64 0.737-0.837 (G4 0.925 at C48); pc64 (another policy) 0.493 at C64 with TTFT 82.8 s. That queueing
  leads to eviction and more misses at overload is an inference, not measured per request.
- **Simulated acceptance is not correctness.** All scores used simulated MTP acceptance.
- **Fresh vs warm.** A1 (fresh) and A2 (warm) are not comparable; pf92 has no scored A2 because the node's job ended.
  Schedule so the scored run cannot be cut by an allocation time limit.
- **Token usage is misleading.** `kv_used_tokens` includes locked cache hits; on the teammate's P8D8 C144 run the
  prefill pool was 5.1 % active, 94.8 % evictable, 0.064 % free at p50 (second-hand). Use effective-token counters
  (`prefill_effective_tokens_total{mode}` in their build) or computed prompt tokens for compute load.
- **Less headroom can surface latent hangs (second-hand).** In a teammate's 3P1D runs, three prefill hangs (GPU 100 %,
  schedulers waiting on the forward's copy event, no error) all occurred after 2a raised prefill mem 0.85 -> 0.88
  (post-run free ~9-13 GiB vs ~20 GiB before); the teammate's hypothesis is ROCr scratch reclaim
  (`HSA_NO_SCRATCH_RECLAIM=0` on the prefill) deadlocking with collectives under memory pressure. Not established, and
  confounded with the HiCache increase in the same step. Run a hang watchdog when you squeeze headroom.
- **Coupled pools.** Raising prefill mem-fraction also raises the host pool when HiCache is sized by ratio; pin
  `--hicache-size` to isolate device capacity.
- **Runtime peak sits above the pool.** At mem 0.88 the prefill used 20.2-22.6 GiB above the pool at peak; at 0.92
  the post-pool free is 22.21 GiB, so the margin is near zero by that measure (inferred; pf92 A1 ran without OOM).
- **Decode KV is secondary here** (x8d2 +5.8 % for +32.9 % decode KV, no retractions), but on the 4+4 PP4 stack at C96
  the decode was the bound stage (decode KV usage mean 0.90, prealloc waits 59 % of the time, prefill GPUs 61-81 %
  busy); do not generalize either way without the retraction / prealloc-wait counters.

## Open directions

- (GLM-5.2 numbers are priors, not rules.) Not tried / not isolated: prefill mem 0.93 / 0.94 and the `--max-total-tokens` + block-alignment route (prepared,
  never run); pf92 scored A2 (lost); a same-node 0.88 control (pf88, lost); llr53 = prefill mem 0.91 on the 48k PP4
  stack (never run; there prefill GPU hit was 0.42 + 0.21 CPU at C104); OffloaderV2 gain vs no offload; whether the
  ~20 GiB runtime overhead scales with fraction / concurrency / chunk size; the eviction -> miss path per request.
- Could flip on another model / hardware (inference): a smaller per-token KV (55,226 B here, MLA fp8 + DSA indexer)
  or more HBM per GPU raises tokens per GiB, so the pool may already cover the working set; a dense model removes the
  `offloaderv2` route; a workload with low prefix reuse removes the lever; when another stage binds it was neutral
  (teammate P8D8 C80, 3P1D C144); the decode-bound 4+4 PP4 stack (C96+) was never tested (llr53).
- If this lever stalls (consecutive steps inside the noise band), step back to `bottleneck-localization` and consider
  structural moves: `shape-pd-ratio-instances` (2P1D above ~C88, P:D > 1, DEP decode untested), `prefill-pp4-tp1`,
  `hicache-evict-headroom` and `async-cpu-tier` (host tier mechanics mattered more than size on the final stack),
  `context-resend-decode-radix` (decode prefix reuse), `decode-dpa-vs-dcp` / `decode-mem-fraction` when decode binds.
- Cheap analysis before a GPU run on a new model:
  - Code (open with LSP / serena): `compute_post_capture_kv_resize` in
    `sglang/srt/model_executor/model_runner_components/kv_pool_runtime.py` (the `pre_model_load_memory * (1 -
    mem_fraction_static)` term; whether it resized the pool was not established on GLM-5.2), and how `kv_used_tokens`
    is derived (`max_total_num_tokens - (kv_available_tokens + kv_evictable_tokens)`, teammate code read).
  - Upstream: search `gh search prs/issues` in sgl-project/sglang for HiCache host pool / mem-fraction changes; the
    GLM-5.2 examples are PR #42553 (GTT HiCache pool, capped at MemTotal/2) and PR #37152 (widening, never A/B'd).
  - Logs / metrics from a run you already have: startup `KV Cache is allocated` / `Memory pool end`; GPU vs CPU hit
    against the theoretical hit; computed prompt tokens; prefill `num_queue_reqs` and Little's-law residence;
    `kv_evictable_tokens` vs `kv_available_tokens`; a rocm-smi VRAM peak over a full bench.
  - (Inference from the 2a / C1 cases) Unnecessary if the GPU hit is already near the theoretical hit or the prefill queue is shallow (another stage
    binds). Decisive if the hit is well below theory with a full evictable pool and a growing prefill queue: then one
    uncapped-vs-capped probe (`capacity-probe-truncation`) or a single mem-fraction step answers it.

## Mechanism (evidenced)

- KV sizing (startup logs; empirical fit): post-pool free ~= pre-load available x (1 - mem_fraction_static); logged
  33.18 / 27.70 / 22.21 GiB vs predicted 33.41 / 27.84 / 22.27 at 0.88 / 0.90 / 0.92. The term
  `pre_model_load_memory * (1 - mem_fraction_static)` appears in the SGLang KV-pool code (code read), but whether that
  code path set the pool in these runs was not established. Weight bytes freed before the
  memory profile turn into KV tokens ~1:1 (see `offloaderv2`).
- Prefix reuse vs work (experiment): computed prompt tokens fall and GPU hit rises monotonically with prefill KV
  across the C48 series. That this causes the score gain is inferred (single runs).
- Not established: the per-request path from eviction to miss at overload; how the runtime overhead above the pool
  scales with fraction, concurrency or chunk size.

## Sub-items

### prefill-mem-fraction - Prefill `--mem-fraction-static` (knob)

[agnostic method] What: the fraction of pre-load device memory SGLang may use for weights + KV pool; the rest stays
free for activations, graphs and allocator slack. On a KV-bound prefill each step converts directly into prefix-cache
tokens. Edge: `related -> memory-accounting`.

Startup accounting, prefill DP0, real model (same-node v0.5.21; values as printed, sglang labels them GB but divides
by 2^30): avail before weights 278.42, weights 119.84, avail after weights 158.58.

| mem-fraction | KV tokens / rank | KV size (GiB) | free after pool (GiB) | score C48 | node | status |
|---|---|---|---|---|---|---|
| 0.85 | 2,270,656 | 116.79 | 41.49 | - | - | earlier default |
| 0.88 | 2,433,088 (+7.2 %; the pre-run estimate was +168k / +7.4 %) | 125.14 | 33.18 | q1 A3 22,306 | node 1 | reference |
| 0.90 | 2,541,376 | 130.71 | 27.70 | A1 21,859 / A2 23,127 | node 2 | kept |
| 0.92 | 2,649,600 | 136.28 | 22.21 | A1 23,003 (A2 lost) | node 3 | open |
| 0.93 / 0.94 | ~2.758 M at 0.94 (inferred, linear) | - | ~16.7 at 0.94 (inferred) | not run | - | open |
| 0.91 on the final 4+4 stack (llr53 = llr37 + mem 0.91) | - | - | - | not run (stopped at start, machines released) | - | open |

Each 0.02 step added ~108k tokens per DP rank here (KV ~55,226 B per token per rank).

Runtime headroom (rocm-smi every 5 s, 255 samples, pc64 round = mem 0.88, C64, different config from pf90/pf92):
prefill GPUs peaked 274.98-277.44 GiB of 287.98 -> 10.5-13.0 GiB never used; runtime use above the pool 20.2-22.6
GiB. Decode GPUs at mem 0.96 peaked 284.91-285.01 GiB (2.97-3.07 GiB unused). The teammate's 3P1D prefill at mem 0.88
had minimum free 8.8 / 11.1 GiB on two instances. Ceiling estimate ~0.92-0.93 (inferred); not confirmed (the 0.93 /
0.94 probe and a `--max-total-tokens` / block-alignment route were prepared, never run).

Lessons: (1) answer "is memory squeezed to the last drop" with a runtime VRAM sampler over a full bench, not the
startup log; (2) raise the fraction on the leg whose KV binds until the measured headroom is used, leaving a margin;
(3) budget a same-node control for each step, or the attribution stays weak (pf90 vs q1 is a cross-node comparison);
(4) a run is conclusive only when its scored warm leg completes.

## Sources

- Overall conclusions of the v0.5.21 same-node campaign (2026-10-14): §1 headline, §2 what binds, §4 prefill memory
  headroom.
- Pack-up v0521-prefill-kv-bottleneck (2026-10-14): README headline and "What was measured", analysis/metrics digest.
- Pack-up v0521-prefill-mem-hicache-policy (2026-10-14): README headline / findings, results.csv, memory accounting
  §1-3, VRAM sampler script, metrics sampler.
- Pack-up v0521-cap-c44c48 (2026-10-13): working process (Q1 A1 / A2), research R3 (ranked capacity levers) and its
  verification.
- Pack-up v0521-offloaderv2-burst-c56c64 (2026-10-19): ledger copies (pf90 / x8pc polls).
- Pack-up llrepro-c104-tail (2026-10-28): llr53 site env; optimization ledger item 53 and section F.
- Teammate notes: P8D8 C1 fixed-host KV expansion results (2026-09-24); 3P1D v0.5.21 result §1/§3.1 item 7 and plan
  stage 2a (2026-10-14); P8D8 C144 runtime RCA §8.1 (2026-09-22).
- Child handoffs `offloaderv2`, `hicache`; related handoff `capacity-probe-truncation`.
