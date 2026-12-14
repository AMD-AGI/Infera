# Prefill HiCache (host KV tier)

## Purpose

This branch is about the **host-memory KV tier on the prefill leg** (SGLang HiCache: device KV pool = L1, pinned
host DRAM pool = L2). It applies to PD-disaggregated serving of an agentic, multi-turn workload with long shared
prefixes (AgentX: mean input ~120-150k tokens per request, >99 % of the score is input tokens), where the prefill's
prefix cache decides how many tokens are recomputed. It sits under `prefill-kv-capacity`: once the device pool is
full, the host tier is the next capacity step.

Transferability: **[agnostic]** for the idea, the measurement method and the write-policy / eviction findings (any
SGLang HiCache deployment); **[specific ROCm / SGLang]** for the host-pool registration and GTT traps
(`hicache-host-pool`); **[arch:DSA]** for the extra indexer host pool (+~23 % over `--hicache-size`) that sparse-
attention models with an indexer carry on top of the KV pool.

Takeaway for a new model (what GLM-5.2 taught, in order of weight):

1. Turn the host tier on and keep it large enough: shrinking it from 450 to 50 GB/rank cost -9.1 % (lost host hits
   became recomputed prefill tokens, +21.6 %), with node/build confounded. But host hits are a small share (2-6 % of
   tokens at C40-C52), and size gains saturate (274 > 450 GB on a synthetic model; on the final stack 300 GB + E1 was
   no better than 250 GB + E1, single run, teammate).
2. Budget host memory for **every** pinned pool, per process, times ranks, against the node / benchmark limit
   (pinned memory is unswappable; GTT on ROCm is MemTotal/2 node-wide; the InferenceX AgentX DRAM budget is
   1,499 GB per 4-GPU server). The best measured size (500 GB/rank, +3.2 %) was not deployable for this reason.
3. On the final, prefill-bound stack the **write policy and the eviction mechanics** mattered more than size:
   `write_back` (device and host tiers exclusive, so more total capacity) was +19.3 % in a teammate's prefill-bound
   2P1D run, neutral where the prefill had slack, and then exposed a per-step eviction stall that the child
   `hicache-evict-headroom` (E1) removed (+2.8 % mean of 2 runs, teammate).
4. Do not rely on a size flag or a hit ratio: read the allocated pool from the server log and the HiCache counters
   (host used / backup / load-back / evicted / dropped) and the computed-token count.

## Tree position

- Parent handoff: `prefill-kv-capacity` (Prefill device KV / prefix-cache capacity as the lever). Ancestors:
  `prefill` (Prefill leg) -> `root`.
- Child handoffs: `hicache-evict-headroom` (Eviction headroom (E1) and the write-back fence).
- Sub-items covered inline (see "Sub-items"): `hicache-size` (host size and DRAM budget), `hicache-write-policy`
  (write policy and IO backend), `hicache-host-pool` (host pool registration: >256 GiB chunking MAF, GTT pool cap),
  `async-cpu-tier` (asynchronous CPU KV tier / HiCache load timing, open).
- Cross-links (edges from the tree, of this node's sub-items and child):
  - `hicache-size`: `constrained-by -> tuning-flow` (the resource budget of the target benchmark is fixed in the
    tuning flow's objective step).
  - `hicache-write-policy`: `related -> decode-admission-policy` (and incoming `decode-admission-policy`
    `related -> hicache-write-policy`); incoming `prefill-complete-policy` `requires -> hicache-write-policy` (the
    `prefill_complete` decode policy forces prefill HiCache `write_back`).
  - `hicache-host-pool`: `related -> vram-teardown` (large pinned host pools make VRAM release after teardown slow).
  - Child `hicache-evict-headroom`: `related -> pp-lockstep-bubbles`, `stacks-with -> hicache-size`; incoming
    `pp-lockstep-bubbles` `related -> hicache-evict-headroom` and `case-teammate-campaigns`
    `exercised -> hicache-evict-headroom`.
  - The node `hicache` itself has no direct edges.

## How to run

Knobs (prefill leg only; decode HiCache was never used: the launcher rejects decode HiCache together with MTP):

| Knob | Values tried | Final stack (llr37 = our best stack run, 2026-10-27) | Notes |
|---|---|---|---|
| `--enable-hierarchical-cache` | on / off | on | harness `PREFILL_HICACHE=1` |
| `--hicache-size N` | 50, 250, 260, 274, 300, 360, 370, 450, 500 | 250 (per PP rank) | GB **per process/rank**, KV only; overrides `--hicache-ratio` |
| `--hicache-ratio` | 1.5 | 1.5 (still on the command line, overridden by size) | host pool = ratio x device pool when no size is given |
| `--hicache-write-policy` | write_through, write_through_selective, write_back | write_back | see `hicache-write-policy` |
| `--hicache-io-backend` | kernel, direct | kernel | direct collapsed the prefill on MI355X |
| `--hicache-mem-layout` | page_first, page_first_direct | page_first | page_first_direct is forced by `direct` |
| `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB` | 256 (default), 512 | 512 | must exceed one rank's pool on ROCm (see `hicache-host-pool`) |
| `HSA_USERPTR_FOR_PAGED_MEM=0` + PR #42553 | GTT allocation path | used on the 10-20/10-21 stacks at 260 GB/rank | GTT capped at MemTotal/2 node-wide |
| `SGLANG_EVICT_HEADROOM_TOKENS` | 0, 524288 | 0 (E1 came after llr37; teammate) | needs the child's local patch; child `hicache-evict-headroom` |

Suggested procedure for a new model (a guide, not a checklist to complete; `items/command` has the commands). Size
sweeps and policy A/Bs cost hours each (pinning + teardown scale with pool size), so start with the cheap analysis:

0. **Analyse before spending GPU hours** (details in "Open directions"): read the host-pool and write-path code of
   the engine you run, search upstream for the HiCache PRs/issues of that version, and read the HiCache counters
   and a scheduler trace of the current stack. Run an experiment when it can tell two named hypotheses apart
   (e.g. "lost host hits" vs "eviction stall on the scheduler thread").
1. **Is there prefix reuse to keep?** Run the workload once with HiCache off and read the server prefix-hit split
   and computed prompt tokens. Agentic multi-turn traces have a theoretical hit of ~0.95-0.97; if the device tier
   alone already holds it (GPU hit near theoretical, host tier never loads back), the host tier will not pay.
2. **Budget host memory before choosing a size.** Per rank pinned = `--hicache-size` x (1 + auxiliary pools). For
   GLM-5.2 the DSA indexer pool adds 22.9-23 % (10,296 B/token indexer vs 44,928 B/token KV on a 78-layer DP-attention
   rank: 103.13 GB next to a 450 GB KV pool; the teammate saw the same ~23 % on PP4 ranks). Multiply by
   ranks per node and compare to (a) free host RAM minus the other processes, (b) the pinned-allocation cap of the
   allocator (GTT = MemTotal/2 node-wide on ROCm), (c) the benchmark's DRAM rule. Keep a margin: the per-rank budget
   check inside SGLang is snapshotted per rank and does not protect the node total (code read).
3. **Make the pool registrable.** On ROCm with the mmap + `hipHostRegister` path, set
   `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB` larger than one rank's pool in GiB, or use the GTT path. Validate by
   driving `cpu_kv_usage` past the old chunk boundary in a real run (a short run that never fills the pool proves
   nothing).
4. **Start with `kernel` IO + `page_first` and `write_through`** (the safe default on MI355X), confirm the tier is
   exercised (backup and load-back counters non-zero, `dropped` 0) and that a host-read-back correctness probe
   passes (a teammate's 16-probe HiCache check: fill > device pool, re-ask, first tokens equal).
5. **Find the operating point first, then A/B `write_back`** at a concurrency where the prefill is the limit (it
   was +19.3 % at a prefill-bound C176 and neutral at a prefill-slack C56). On ROCm check that the staged write-back
   path is gated consistently for all host pools (see Watch out).
6. **If `write_back` and the device pool is full: read the eviction counters** (evictions per step, average ms per
   eviction) and the scheduler-thread blocking calls -> child `hicache-evict-headroom`.
7. **Size sweep last**, at the scoring concurrency, with the counters: host used vs total, host-hit tokens, computed
   tokens, beat time. Keep the smallest size within noise of the best and inside the budget.
8. Open: measure HiCache load-back time per prefill stage (PP) before considering an asynchronous CPU tier
   (`async-cpu-tier`).

Decision rule used on GLM-5.2 (a prior; adapt the band to your own replicates): a HiCache change was kept when the
score moved outside the run-to-run band (>= ~1.3-1.6 % on the 4+4 stacks, single runs) and the counters moved the
expected way (fewer computed tokens or a faster beat). Two conditions are hard because they protect correctness
and the deployment: it has to fit the host-memory budget, and a host-read-back correctness check has to pass. If
several size / policy tweaks in a row land inside the noise band, stop tweaking this lever and re-diagnose the
binding stage (see "Open directions").

## Result

GLM-5.2 MXFP4 on MI355X, AgentX (3600 s scored window), simulated MTP acceptance (3.61 or 2.99), score =
total tok/s per GPU (per chip). Run labels are internal ids, explained in the "Run" column. Headline results of the
child and of each inline sub-item:

| Item | Run (label = meaning) | Reference | Value | Delta | Conc | Shape | Date | Status | Evidence |
|---|---|---|---|---|---|---|---|---|---|
| child `hicache-evict-headroom` | E1 = llr37-v3 + `SGLANG_EVICT_HEADROOM_TOKENS=524288`, 2 runs | llr37-v3 base 48,360 | 49,807 / 49,631 | +3.0 / +2.6 % (mean +2.8 %) | C104 | 4+4: PP4 prefill -> DPA4 decode, cross-node | 2026-10-27/28 | kept (teammate) | experiment, second-hand |
| `hicache-size` | hc50 = e2g recipe with `--hicache-size 50` | e2g (best v0.5.21 same-node recipe, 450 GB/rank) A2 22,114 | 20,112 | -9.1 % | C40 | same-node 1P1D P4D4, DPA both legs | 2026-10-13 | info (confounded) | experiment |
| `hicache-size` | k1 = 360 GB/rank, warm A2 | X1 21,773 (450 GB, C44) | 21,342 | -2.0 % (qps -1.7 % at equal ISL) | C44 | same-node P4D4 | 2026-10-12 | rejected | experiment |
| `hicache-size` | HC500 = llr37-v3 with 500 GB/rank | llr37-v3 base 48,360 (250 GB) | 49,909 | +3.2 % | C104 | 4+4 | 2026-10-27 | rejected: over DRAM budget (teammate) | experiment, second-hand |
| `hicache-size` | HC300+E1 = largest in-budget size + E1 | E1 at 250 GB 49,807 | 49,583 | -0.4 % | C104 | 4+4 | 2026-10-28 | neutral, kept 250 GB (teammate) | experiment, second-hand |
| `hicache-size` | HiCache on vs off (phase B vs A), 1200 s | off: 15,518.71 total tok/s/GPU, TTFT p90 25.714 s | 16,891.12; TTFT p90 19.052 s | output tok/s +0.99 %, TTFT p90 -25.9 % | C80 | 1P1D P8D8, another cluster | 2026-09-22 | info (unaligned single run, teammate) | experiment, second-hand |
| `hicache-write-policy` | a1-wb = write_back | a1-wt2 = write_through 25,695 | 30,659 | +19.3 % | C176 | 2P1D, v0.5.21, another cluster | 2026-10-20 | kept (teammate) | experiment, second-hand |
| `hicache-write-policy` | ppdc3 = ppdc1 (PP4 prefill + DCP4 decode, write_back) with write_through | ppdc1 27,426 | 27,457 | +0.1 % | C56 | cross-node, PP4 prefill, DCP4 decode | 2026-10-23 | neutral (prefill had slack) | experiment |
| `hicache-write-policy` | wts48 = q1 config with write_through_selective | q1 A3 22,306 (write_through) | 21,226 | -4.8 % | C48 | same-node P4D4 | 2026-10-14 | rejected (confounded) | experiment |
| `hicache-write-policy` | wts64 = wts48 stack at C64 | wts48 21,226 (C48) | 8,681 | -59.1 % (collapse) | C64 | same-node P4D4 | 2026-10-14 | rejected | experiment |
| `hicache-write-policy` | llr16 = llr14 + io `direct` / `page_first_direct` | llr14 prefill PP0 ~2.0 batch/s | 0.21 batch/s, queue 38 | collapse, stopped early | C80 | 4+4 | 2026-10-24 | rejected | experiment |
| `hicache-host-pool` | e2b4 / e2c = 450 GB/rank with `CHUNK_GB=512` | c44d = 450 GB/rank, default chunk 256: prefill MAF | pool filled to ~100 %, MAF 0 | fixed | C40/C44 | same-node P4D4 | 2026-10-10 | fixed | experiment + no-model repro |
| `hicache-host-pool` | PR #42553 GTT path fit check | 4 x (450 + 103) GB needed | GTT 1,477 GB node-wide; max ~280-300 GB/rank | info | - | MI355X node, 2.7-2.9 TB RAM | 2026-10-10 | info | experiment + code read |
| `async-cpu-tier` | P26 = HiCache load time per PP stage | - | not run | - | - | 4+4 | 2026-10-28 | open | - |

Supporting measurements (all first-hand unless marked):

- hc50 vs e2g counters: GPU prefix hit 0.930 vs 0.926 (unchanged), CPU (host) hit 0.000 vs 0.021, computed prompt
  tokens 46.53 M vs 38.26 M (+21.6 %), TTFT mean 8.41 vs 5.30 s, TPOT 11.87 vs 12.05 ms, qps -5.2 %, mean ISL -4.1 %.
  At 50 GB the host pool was full from the first sample and `load_back_tokens_total` never rose (pure write churn).
- The 450 GB pool filled (10,016,064 tokens on all ranks) ~50 / ~36 / ~30 min into the run at C44 / C48 / C52;
  host hits were only 2-6 % of tokens.
- Tier shift with concurrency (same-node, 450 GB, warm): GPU / CPU hit C48 0.925 / 0.018, C64 0.837-0.737 /
  0.073-0.165 (range over three weight-offload configs). On a P8D8 sweep (v0.5.19) overall hit fell 94.81 % (C80) -> 65.85 % (C256) while the host share rose
  0.56 % -> 31.45 %: once both tiers are full, overall hit falls.
- Synthetic 8-expert model, v0.5.19, C56: 154 / 274 / 450 GB = 23,892 / 26,462 / 26,071 (not monotonic; separate
  runs, not the real model).
- HC500 counters (teammate): host pool 21.7 M -> 43.4 M tokens (always full), host-hit tokens 520 M -> 576 M,
  computed tokens 84.8 M -> 82.7 M, prefill beat median 382 vs 381 ms (unchanged): the gain came from less work,
  not a faster step. HC500+E1 = 50,574 (+4.6 %), also over budget.

Noise band: on the 4+4 stacks identical runs differed by 0.4 % (E1 vs E1-r2), 1.9 % (three llr37 runs, 48,713 /
48,103 / 47,795, mean 48,204) and >= 1.6 % (llr14 / llr14r). Same-node fresh C40 replicates on one node spanned 19,335-20,371. Replicates:
only E1 has two runs; every other row is a single run. Several rows compare different nodes or image builds (stated
per row in Watch out).

## Environment

- Hardware: AMD MI355X nodes, 8 GPUs each (288 GB HBM per GPU), 8 RDMA NICs per node; host DRAM 2.7-2.9 TB per
  node (no swap on the node that was audited). Shapes: same-node 1P1D P4D4 (`<node-A>` GPUs 0-3 prefill, 4-7
  decode), cross-node P4D4 / 4+4 (`<prefill-node>` -> `<decode-node>`), P8D8.
- Software: `${IMAGE}` = SGLang-based ROCm image + local patches, three generations: SGLang 0.5.19.dev20260917
  (+ga9fb1c3238), 0.5.21.dev20261008 (+g11b1fb21de) and v0.5.22-based; Mooncake transfer engine for KV; upstream
  PRs referenced: sglang #37152 (ROCm HiCache JIT widening, open, never A/B-measured), #42553 (GTT host pool),
  #28534 / #35043 (staged write-back gating), Infera PR #209 (another team's ATOM PD kit, async CPU tier).
- Model: GLM-5.2 MXFP4 (`${MODEL_DIR}`): MoE, MLA latent KV (fp8_e4m3, 576 B per token per layer), DSA sparse
  attention with an indexer (separate host pool), MTP. Host KV per token per PP rank 11,520 B (20 layers x 576 B).
- Workload: InferenceX AgentX scenario via aiperf, 3600 s scored window, warm-stack protocol (A1 fresh, A2 warm
  after `flush_cache`).

Details: `items/env/environment.md`.

## Watch out

- **Confounds in the size evidence.** hc50 vs e2g differ in node, image build, cache location, date and a foreign
  container on the hc50 node; no 450 GB run exists on the hc50 node. The -9.1 % is the best single-variable *engine*
  comparison we have, not a clean size effect. k1 vs X1 carries X1's own extras. The on/off C80 comparison is an
  unaligned 20-min single run (different replay progress); output +0.99 % cannot be attributed to HiCache alone. An
  earlier same-node "off 10,286 vs on 21,032" pair also differs in run mode, DSA backend and index_share: do not
  quote it as a HiCache effect.
- **Simulated acceptance is not correctness.** Every score here used `SGLANG_SIMULATE_ACC_LEN` / `SIM_ACCEPT_LEN`.
  HiCache correctness evidence is separate: a teammate's host-read-back probe passed for write_through and write_back
  (16/16 first tokens equal, max top-1 logprob diff 0.0005 / 0.0006). In a later bisect of the 48k stack the
  teammate's reference with only HiCache turned off still garbled (probe 0.945, 7 garbled), so turning HiCache off
  did not remove that garbling (see `best-stack-garble`).
- **Size is per process and KV-only.** `--hicache-size` is GB per rank (per PP rank or DP rank) for the KV pool only;
  the DSA indexer pool comes on top (+22.9 % code read at 450 GB; ~23 % from the teammate's logs). 500 GB/rank on a
  4-rank PP prefill = ~2.46 TB pinned = 1.64x the InferenceX budget of 1,499 GB per 4-GPU server. The teammate
  sized HC500 against the node's 2.75 TB and recorded it as an oversight.
- **A full host pool is normal; a full pool with zero load-back is pure overhead.** Watch `hicache_host_used_tokens`,
  `load_back_tokens_total`, backup and evicted counters per rank, and computed prompt tokens, not hit rate alone.
- **Host hits are not free.** Load-back needs device space (may evict first), async copies and a per-round
  completion check (code read, teammate); host-hit requests were 0.84 % / 3.62 % of requests at C80 / C112 on P8D8.
  One first-sighting TTFT burst (~30 requests at ~80 s) appeared as the host pool went 88 -> 94 % full (not
  reproduced).
- **The +19.3 % write_back pair is a single teammate run pair with drift:** only the prefill was restarted (decode
  stayed warm; the teammate notes decode steps were faster "from more warm-up"), and mean input rose 119.0k ->
  124.4k (+4.5 %). It is the strongest write-policy evidence we have, not a clean single-variable effect.
- **write_back on ROCm.** Staged write-back JIT gating differs per host pool in v0.5.22 (MLA pool `_is_cuda or
  _is_hip`, DSA indexer pool `_is_cuda` only); the local patch forces the non-JIT path for MLA too, which the teammate
  links to the +13 % full-chunk time with write_back. All MI355X SGLang HiCache recipes on InferenceX use
  write_through or write_through_selective. Upstream #35043 would unify the gate (open). Router warning seen with
  write_back: "dropped store events whose parent was never seen".
- **write_through_selective only delays backup** (threshold 2 hits instead of 1, code read); it did not move the
  concurrency knee (C64 collapse). The C48 run deviated from protocol (A2 after a partial A1, different node/build).
- **IO backend `direct` is platform-dependent:** used on a GB300 recipe, it collapsed the MI355X prefill to 0.21
  batch/s.
- **ROCm registration trap:** pools > `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB` (default 256 GiB) are registered in
  pieces with non-contiguous device aliases; JIT kernels index from the base pointer, so the first slot past the
  boundary faults (prefill MAF ~12 min / ~30 min into a run). The harness once set the variable through an env
  channel the launcher never read: verify in the container.
- **Teardown and startup cost scale with pinned host memory:** VRAM drain after 450 GB/rank pools ~25-30 min vs
  <5 min at 154 GB; the teammate measured 10-65 min for a 1 TB PP4 prefill pool and HC500 added ~1 h per point
  (pinning + reclaim). InferenceX runners wait at most 15 min for GPU memory to clear (see `vram-teardown`).
  Second-hand design note: the ATOM PD kit and another SGLang PD recipe keep the DRAM tier in a separate process
  (Mooncake client / storage service on hugepages), so the GPU process pins no large host buffer; the ATOM jobs
  cleared GPU memory within 10 s. Whether this fixes our teardown time was not tested.
- **Patch presence:** PR #37152 was in the P8D8 image and on the executed path but never A/B-measured; a stale config
  comment once claimed it was in another image. Verify patches in the running container.
- Open questions: HiCache load-back timing per PP stage (P26); whether `/flush_cache` clears the host tier; why the
  host pool drains during warmup; whether GTT allocation removes migration stalls on these nodes (numa_balancing was
  already off).

## Open directions

GLM-5.2 numbers here are priors, not rules. Not tried or not isolated: a clean size effect (hc50 is confounded; every
size row but E1 is a single run); HiCache load-back time per PP stage (P26, not run); whether a saturated host pool
thrashes; whether `/flush_cache` clears the host tier; PR #37152 (never A/B'd); PR #42553's migration-stall gain on
our nodes; E2 (no write fence, child, prepared, unmeasured); `write_back` vs `write_through` on a prefill-bound
stack with both legs restarted (the +19.3 % pair drifted; our only own A/B was at C56 with prefill slack).
Could flip on another model / hardware (inference): a smaller per-token KV or a larger device pool raises the device
hit share, so the host tier may not pay (procedure step 1); without a DSA indexer the ~23 % extra pool disappears; on
CUDA the staged write-back JIT gate is uniform and the ROCm registration / GTT traps do not apply; `io direct` was
used on a GB300 recipe and only collapsed on MI355X.
If this lever stalls (several size/policy changes inside noise): re-diagnose the binding stage (`bottleneck-history`)
and consider the structural options: an asynchronous CPU tier in a separate process (`async-cpu-tier`; Infera PR #209,
ATOM recipe analysis, second-hand), decode prefix reuse to stop re-sending the whole context (`context-resend-decode-radix`,
`spec-cache-interactions`), more prefill instances / P:D ratio (`shape-pd-ratio-instances`), the eviction stall
(child `hicache-evict-headroom`), PP ring bubbles (`pp-lockstep-bubbles`).
Cheap analysis before a GPU run on a new model: (a) code read with LSP/serena of the host pools
(`memory_pool_host.py`, `pool_host/mla.py`, `pool_host/dsa.py`, `pool_host/common.py`, `pool_host/base.py`: pool
sizes, registration chunking, staged write-back gate) and the radix write/load paths (`unified_radix_cache.py`,
`unified_tree_core.py` write threshold; `_load_back_transfers`, `evict_for_alloc`, `writing_check`,
`cache_controller`); (b) upstream: search `gh search prs/issues` for hicache host pool / write_back / ROCm, starting
from sglang #37152, #42553, #28534, #35043; (c) metrics: allocation lines in the server log, host used / backup /
load_back / evicted / dropped counters, computed prompt tokens, GPU vs CPU hit, prefill beat and a scheduler trace
(time in `evict_for_alloc` / event sync). Decisive vs unnecessary (inference from hc50 / HC500 / E1): if `load_back_tokens_total` stays flat or host hits
are a few % of tokens, a size sweep is unlikely to pay; if computed tokens fall but the beat is unchanged (HC500),
the gain is capacity-bound and capped by the DRAM budget; if the scheduler blocks in eviction, go to the child first.

## Mechanism (evidenced)

- Capacity (teammate's analysis of one run pair, second-hand; not a controlled decomposition): write_back changes per-rank cache capacity from host-only (5.56 M tokens, since
  write_through keeps every device page also on host) to device + host (2.50 M + 5.56 M); cache share 93.0 % ->
  95.3 %, new compute -21 %, prefill queue 16.5 -> 10.9 s, decode requests waiting for transfer 10.06 -> 8.28 per
  rank, decode running +15 %. Cost: each full prefill chunk +13 % (1,699 / 1,654 -> 1,942 / 1,847 ms), eviction
  write-back now sits on the allocation path.
- Write paths (code read, SGLang 0.5.19 / 0.5.21): write_through backs up on every radix insert (threshold 1, async
  copy stream); write_through_selective at the 2nd hit (threshold 2); write_back only on device eviction, through
  `writing_check(write_back=True)`, which synchronizes on the scheduler thread. With kernel IO + page_first the
  copies are GPU kernels that compete for CUs/HBM.
- Registration fault (experiment + no-model repro): separate `hipHostRegister` calls give non-contiguous device
  aliases; `hipHostGetDevicePointer(data_ptr)` translates only the base. Boundary at 256 GiB = 6,118,144 tokens of a
  10,016,064-token pool (44,928 B per token = 78 layers x 576 B on a DP-attention prefill rank); read at boundary+4096 -> MAF.
- Why size stops helping (experiment, teammate HC500): more host capacity raised host hits and cut computed tokens
  but left the device eviction rate (1.20 per step) and the beat unchanged; the eviction stall is the child's topic.

## Sub-items

### hicache-size — HiCache host size and DRAM budget (knob)

[agnostic] What it is: `--hicache-size` = host KV pool in GB per prefill process; without it, `--hicache-ratio` x
device pool (ratio 1.5 = 153.81 GB / 3,423,488 tokens per rank on the v0.5.21 same-node recipe). Live capacities:
450 GB = 10,016,064 tokens/rank, 370 GB = 8,235,456, 360 GB = 8,012,864, 50 GB = 1,112,896. Read the line
`Allocating kv hierarchical KV host pool: <tokens> tokens, <GB> GB host memory` and the indexer line
`Allocating <GB> GB host memory for DSA indexer` (35.25 GB at ratio 1.5; 103.13 GB at 450 GB; 48.55 GB next to
211.84 GB on P8D8).

Results: 450 > 360 at C44 (-2.0 %), 450 > 50 at C40 (-9.1 %, confounded); 8-expert synthetic 274 > 450; final stack
500 = +3.2 % (over budget), 300 + E1 = no better than 250 + E1. Budget: max recommended ~500 GB/rank on a 2.75 TB node
by host RAM (code-read audit), ~280-300 GB/rank on the GTT path, ~300 GB/rank under the InferenceX DRAM rule
(4 x 300 x 1.23 = ~1,476 GB). Other observed footprints: ratio 1.5 on the v0.5.19 same-node recipe = ~189 GB/rank
(KV + indexer), ~756 GB for 4 ranks, matching ~757 GB container RSS; ratio 1.5 on P8D8 = ~1.7 TB across 8 DP ranks
(2,047 GB host RAM in use on a ~2 TB node). The 260 GB/rank on the GTT stacks was chosen as the largest size with a
margin for weight-offload pins (an assumption, not a sweep). Enabling HiCache also lowered idle prefill HBM use
(86 % vs 90-91 % without, v0.5.19, different C) - check device headroom too. Lesson: size to the working set within the budget; a size sweep with counters, not
"as large as fits".

### hicache-write-policy — HiCache write policy and IO backend (knob)

[agnostic] write_back +19.3 % (teammate, 2P1D C176, prefill-bound); neutral on our PP4 + DCP4 stack at C56
(27,426 vs 27,457) where the prefill had slack; the final stacks (4+4 kit, llr37) use write_back.
write_through_selective -4.8 % at C48 and 8,681 at C64 (collapse, warm-up alone 5,354 s). The `prefill_complete`
decode admission policy requires prefill L2 `write_back` with no storage backend (validator), so choosing that
policy forces this knob (`prefill-complete-policy`). IO backend: `kernel` + `page_first` only; `direct` +
`page_first_direct` collapsed the prefill (0.21 batch/s). Lesson: test cache-write policy at the operating point
where the prefill saturates; read the policy code before assuming it "supports more concurrency".

### hicache-host-pool — Host pool registration: >256 GiB chunking MAF, GTT pool cap (pitfall)

[specific ROCm / SGLang] (1) Default `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=256` splits a 450 GB (~419 GiB) pool
into two registrations -> prefill memory access fault once the pool passes ~61 % (6,118,144 tokens). Fix:
`CHUNK_GB=512` -> one registration (`hipHostRegister` 50.9 s; MAP_POPULATE alloc 78.8 s); constraint
S x 1e9 / 2^30 < CHUNK_GB, so 512 covers S <= 549 GB, use 1024 above. Confirmed in service: pool at ~100 %, MAF 0.
(2) PR #42553 (`HSA_USERPTR_FOR_PAGED_MEM=0`) allocates the pool with one exact-size `hipHostMalloc` in GTT and
bypasses chunked registration (both MLA and DSA pools take the path, code read); GPU smoke: unit tests 15 passed,
150 GB pool alloc 5.31 s, D2H/H2D at start/middle/end OK, free 0.52 s. Hard limit: GTT = 1,477,361,647,616 B =
MemTotal/2, shared node-wide; 4 x (450 + 103) GB does not fit (the PR raises, no fallback); 280 GB/rank fits, 300
refused by the harness guard (> 95 % of GTT). Used later at 260 GB/rank inside a "new rule" bundle (with
index_share on and decode custom all-reduce on): g4n1 21,671 vs old-config g4xb5 20,606 (+5.2 %, bundle, not
attributable to the pool), prefill allocation ~3 min. The PR's migration-stall benefit (author: 64 s stall -> 0,
total +5.1 % at C8) is second-hand and unverified on our nodes. (3) PR #37152 (JIT copy widening for the 576 B fp8 MLA row,
K-only host pool on HIP) was carried in early images, exercised, and never A/B-measured.

### async-cpu-tier — Asynchronous CPU KV tier / HiCache load timing (open)

[agnostic idea, open] Another team's ATOM PD kit (Infera PR #209, 4P4D GLM-5.2 on MI355X, second-hand) uses a
Mooncake Store CPU tier (master + 2 owners x 768 GiB on 2 MiB THP pages) whose asynchronous loads do not block the
prefill: input tok/s/GPU 46,234 at C96 and 48,154 at C112. On hosts where Store reads into HBM land as zeros it falls
back to LMCache, whose synchronous loads take 47-52 % of each PP stage, and C96 / C112 drop to 30.7K / 23.3K (peak
C72 40.3K). Our HiCache L2 load-back timing under PP was never measured (plan item P26: measure load time per PP
stage first; asynchronous loads only if large). A teammate's 30-step PP prefill trace (first read, flagged as needing
a new trace) saw stall steps that follow one batch through PP0 -> PP3 while a HiCache index H2D (`move_indices`,
~2 MB) took ~160 ms; the load-back kernel itself was 166 ms over 30 steps; the suspected cause (pageable copy
queueing) is not established. Lesson: at high concurrency the host tier can be on the critical path; measure
per-stage load time vs forward time, and add a write-then-read-back startup probe for every host-to-device KV path.

## Sources

- Pack-up v0521-hicache-sensitivity (2026-10-14): README headline, results.csv, notes §1-5.
- Pack-up v0521-cap-c44c48 (2026-10-13): README key findings, working process (k1), research R2 (host pool fill) and
  R3 (host-memory budget, code read + verify).
- Pack-ups samenode-v0521 agentx-c44 (2026-10-10) and 1p1d-v0521-agentx-c44 (2026-10-12): working process
  R007-R027 (chunk MAF, no-model repro, PR #42553 validation, drain times), notes §3 (TTFT burst).
- Pack-ups v0521-prefill-mem-hicache-policy (2026-10-14) and v0521-c48-followups (2026-10-15): wts48 / wts64, gotchas
  §1 and §8 (selective semantics).
- Pack-up ppdc-pp4-dcp4 (2026-10-23): README table (ppdc1 / ppdc3), opt.readme.
- Pack-up llrepro-atomdyn-tune (2026-10-25): README table (llr16), notes §6, llr16 site env.
- Pack-ups samenode-triton-idxshare c40-full (2026-09-23), p8d8 agentx-sweep (2026-09-20), 1p1d samerail c32-c40 and
  agentx-c40-realacc (2026-09-18), t2sweep-simacc (2026-09-20), v0521-offloaderv2-burst-c56c64 (2026-10-19).
- Patch inventory (2026-10-27): config findings (C-16, GTT row), public reproduce operating point.
- Our v0.5.21 debug ledger (2026-10-20 "new rule" entries); optimization ledger (P26).
- Teammate notes: 2P1D v0.5.21 result (2026-10-19/20, §2.6-2.7), prefill-opt (2026-10-27/28, DRAM budget, HC500 /
  HC300 runs, trace review), InferenceX publish plan (2026-10-27, §5.1 patch status, §5.5 teardown), 1P1D C80
  HiCache results (2026-09-22), P8D8 scheduling Q&A (§7.4, §7.6), decode KV-aware MTP radix PERF-AB (write policies).
- Another team's ATOM PD kit PR body (Infera PR #209) and our ATOM / Dynamo vs SGLang analysis (2026-10-23).
- Child handoff `hicache-evict-headroom`.
