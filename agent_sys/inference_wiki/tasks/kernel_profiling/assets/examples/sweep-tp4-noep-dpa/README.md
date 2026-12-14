# TP4 / EP1 (no expert parallel) / DP-attention decode sweep, C=4..48, with a same-node EP4 control (GLM-5.2, in-process bench)

**Tags** `scope:di` `goal:max-tput` `kind:handoff` `stage:d` `bottleneck:kernel` `method:profiling` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Source** Infera Knowledge handoff `sweep-tp4-noep-dpa` from the original `kernel_profiling` task package (draft, historical).

## Purpose

A concurrency sweep of the decode loop of GLM-5.2-MXFP4 on 4 MI355X GPUs with **expert parallelism
off** (`--ep-size 1`, i.e. TP-sharded MoE, `--moe-a2a-backend none`) and **DP attention on**
(`--enable-dp-attention`, `dp_size = tp_size = 4`), global concurrency C = 4, 8, 16, 20, 24, 32, 40, 48,
ISL 70000 / OSL 10000, EAGLE 5/6/1 with simulated acceptance 3.61. It was measured with the in-process,
scheduler-free decode bench (`bench/profile_decode.py`, see handoff:tool-inprocess-step-bench). A second
arm, **EP4 on the same node, same container, same allocation**, was run at C = 4/16/24/32/40/48 so the
EP1-vs-EP4 comparison is single-variable.

Questions it answers:
1. What is the decode operating curve (TPOT and tok/s vs C) at TP4 + DPA with EP off?
2. Is EP off faster than EP4 at small per-rank batches, and how does the gap move with C?
3. Does EP1 + DPA need any code change in the bench? (No: it ran on the first attempt.)

Transferability: [arch:MoE] for the EP question (any MoE model whose expert weights fit TP-sharded on
the node); [agnostic] for the sweep design (per-point provenance, deterministic validity gate, same-node
control arm, prediction-before-run memory arithmetic); [specific] for the numbers.

Takeaway for a new model: on a small node (TP4) with DP attention and a small local batch (1..12
requests per rank), turning EP off was faster at every measured point (-13.32 % TPOT at C=4 down to
-4.78 %..-6.09 % at C=32..48, single runs). The sign is the robust part; the magnitude shrinks with C
and, in the later high-concurrency sweep (handoff:sweep-tp4-highconc-ep), fell to 0.5-2.5 % at
C=64..128, comparable to the between-node spread. Check EP off as a cheap first lever whenever the
local batch is small; do not carry the magnitude across models or batch sizes.

## Tree position

- Parent: handoff:kernel-profiling-overview (profiling method; links the sweeps).
- Siblings in the same TP4 series: handoff:sweep-tp4-ep4-dpa (the 09-10 EP4 DPA off/on sweep this one
  is compared against), handoff:sweep-tp4-highconc-ep (C=64/96/128 continuation that removed the
  48-request cap).
- Tool used: handoff:tool-inprocess-step-bench.
- Children: none. Sub-items covered inline: same-node EP4 control, KV-headroom arithmetic,
  cold-first-point timing, orphan C=24 run, FlyDSL sparse-MLA fallback census.

## How to run

The script `items/command` is a desensitized, placeholder version of the exact driver, launcher and
collector that ran (`items/code/` holds the driver and collector).

Knobs (bench CLI, global C):

| Flag | Value used | Note |
|---|---|---|
| `--tp-size` | 4 | 4 of 8 GPUs, `HIP_VISIBLE_DEVICES=0,1,2,3` |
| `--ep-size` | 1 (sweep) / 4 (control) | 1 = TP MoE; bench `server_cli` forces `--moe-a2a-backend none` in both arms |
| `--enable-dp-attention` | on | `dp_size = tp_size = 4`, local batch = C/4, C must be divisible by 4 |
| `--batch-size` | C = 4..48 | GLOBAL; the CUDA-graph bs is the local value C/4 |
| `--input-len` / `--output-len` | 70000 / 10000 | synthetic physically-initialized FP8 KV prefix |
| `--accept-length` | 3.61 | simulated acceptance (`match-expected`, `real-draft-token`) |
| `--warmup-steps` | 10 | excluded from timing |
| `--enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope` | on | same as serving config |
| `--mem-fraction-static` | 0.85 | never changed across points (see KV headroom below) |

Resolved by the bench (from the per-point config json `server_cli`, same for every point except bs / ep):
`--speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-num-draft-tokens 6
--speculative-eagle-topk 1 --kv-cache-dtype fp8_e4m3 --dsa-decode-backend flydsl --dsa-prefill-backend flydsl
--dsa-topk-backend aiter --cuda-graph-bs-decode <C/4> --cuda-graph-max-bs-decode <C/4> --random-seed 1234
--disable-radix-cache --skip-tokenizer-init --disable-overlap-schedule --trust-remote-code`.

Procedure (as run):
1. Confirm the node is yours and clean: `docker ps` and GPU VRAM at 0 % before the first point (a stale
   foreign container held all 8 GPUs at setup; it was stopped, not deleted, and VRAM re-checked).
2. Create one container from the image pinned **by digest**; mount the bench repo and the model
   read-only; set the env in `items/env/environment.md`.
3. Run the EP1 driver over C = 4 8 16 20 24 (later extended to 32 40 48 by a waiter script that started
   after the EP4 control finished). One point = one iteration dir; the launcher refuses an existing dir,
   re-asserts image digest and container owner, and snapshots git HEAD, `git diff`, sha256 of
   `bench/*.py` and the whole `bench/` tree per point, then writes `launch_status.json`
   (`exit_code`, `launch_wall_seconds`).
4. Run the EP4 control on the **same container** at C = 4 16 24 32 40 48 (identical args except
   `--ep-size 4`).
5. Collect with the gate (`items/code/collect_noep_sweep.py`): a row is `pass` only if `complete` is true,
   `useful_output_tokens == C*10000`, `batch_size/input_len/output_len` match, `(ep_size, tp_size,
   dp_size, enable_dp_attention) == (1, 4, 4, True)` and `launch_status.exit_code == 0`; otherwise
   `missing / incomplete / configuration_mismatch / topology_mismatch / process_failed /
   process_unconfirmed`; the collector exits non-zero if any row is not `pass`.
6. Additionally check by hand (done for every reported row): `realized_accept_length ==
   3.6134393063583814` and `verify_iterations == 2768` (deterministic given the parameters, so a
   mismatch means a different run, not a slow run).

Measurement to read: `effective_token_latency_ms_per_user` (TPOT) in the per-point result json (`result_<suffix>.json`). Note the
harness defines `tok/s = useful/elapsed` and `TPOT = elapsed*1000*C/useful`, so **tok/s = C*1000/TPOT is
an identity**: one measurement in two units.

Decision rule used: report EP1 vs EP4 only for same-node pairs; treat a delta as a finding only above
the measured noise floor (~0.2 % within a node, up to ~1.0 % between nodes, from later campaigns); keep
failed or unattested points as evidence, never tune or relax a gate to make a point pass.

Cheap analysis before spending GPU time on this sweep for a new model:
- Read the bench `topology.py` (global vs local batch, `ep_size` must divide `tp_size`) and the resolved
  `server_cli` (`--moe-a2a-backend none` forced) to confirm `--ep-size 1` is a pure TP-MoE path with no new
  code: that is what made "no code change needed" predictable here.
- Compute KV headroom before each point (see Result, KV headroom): if `local_batch * reserved_tokens`
  approaches the pool, the sweep will fail on memory, not on speed.
- Resolve `max_running_requests` CPU-only before choosing the C range: the pinned SGLang resets it to 48
  under speculative decoding, so this sweep could not go past C=48 without an explicit
  `--max-running-requests` (found only afterwards, see Watch out).
- Grep the SGLang tree for the FlyDSL sparse-MLA decline condition (`FlyDSL sparse MLA decode declined`)
  and compare the model's local Q-head count with what the kernel accepts; under DPA with attn_tp=1 each
  rank holds all heads, so the requested kernel may not be the one that runs.

## Result

Environment of the measurement: one node, 4 x MI355X, one container, one allocation, 2026-09-11
08:00Z-10:56Z. All 8 EP1 points and all 6 EP4 control points pass the gate; collector exit 0.

### EP1 operating curve (TP4 / EP1 / DPA on, ISL 70000, OSL 10000, accept 3.61)

| C | local batch | TPOT ms | output tok/s | tok/s per GPU | decode window s | launch wall s | status |
|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 1 | 6.245638818759471 | 640.4468967986998 | 160.11 | 62.456 | 958 (cold) | pass |
| 8 | 2 | 7.814737337362021 | 1023.7068316745905 | 255.93 | 78.147 | 171 | pass |
| 16 | 4 | 9.821627188567073 | 1629.0579649189801 | 407.3 | 98.216 | 190 | pass |
| 20 | 5 | 10.714399154949934 | 1866.6469029913098 | 466.7 | 107.144 | 196 | pass |
| 24 | 6 | 11.361972574423998 | 2112.309270489213 | 528.1 | 113.620 | 203 | pass |
| 32 | 8 | 12.757144562341272 | 2508.3983209270114 | 627.1 | 127.571 | 219 | pass |
| 40 | 10 | 14.3613898829557 | 2785.24574055834 | 696.3 | 143.614 | 237 | pass |
| 48 | 12 | 15.429530137684196 | 3110.9178031784368 | 777.73 | 154.295 | 259 | pass |

Every row: `realized_accept_length` 3.6134393063583814, `verify_iterations` 2768, evidence class
experiment, single run. C=4 -> C=48: 12x concurrency, 4.86x throughput, TPOT x2.47. Derived (inference,
arithmetic only): decode window / 2768 iterations = 22.56 ms per speculative iteration at C=4 and
55.74 ms at C=48 (one iteration = draft + verify + bookkeeping for the local batch on each rank).

### EP1 vs EP4, same node / container / allocation (single variable)

| C | local batch | EP1 TPOT ms | EP4 TPOT ms | TPOT delta | EP1 tok/s | EP4 tok/s | tok/s delta |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 6.245639 | 7.205778 | -13.32 % | 640.45 | 555.11 | +15.37 % |
| 16 | 4 | 9.821627 | 10.968559 | -10.46 % | 1629.06 | 1458.71 | +11.68 % |
| 24 | 6 | 11.361973 | 12.321298 | -7.79 % | 2112.31 | 1947.85 | +8.44 % |
| 32 | 8 | 12.757145 | 13.397674 | -4.78 % | 2508.40 | 2388.47 | +5.02 % |
| 40 | 10 | 14.361390 | 15.248736 | -5.82 % | 2785.25 | 2623.17 | +6.18 % |
| 48 | 12 | 15.429530 | 16.430828 | -6.09 % | 3110.92 | 2921.34 | +6.49 % |

C=8 and C=20 have no same-node EP4 partner (only the earlier cross-node EP4 sweep covers them), so they
are not paired. EP off was faster at all 6 pairs. Status: EP off kept as the default for the later TP4
and TP8 sweeps (handoff:sweep-tp4-highconc-ep, handoff:sweep-tp8-ep8-vs-ep1).

The trend from C=32 (-4.78 %) to C=48 (-6.09 %) widened by 1.3 points. The 09-11 report left it
"unexplained"; the consolidated TP4 report (09-15) downgraded it to "most plausibly noise, not proven",
because the between-node spread measured later reached 1.025 % and within-node repeats 0.157-0.266 %,
and no repeats were taken at C=32/40/48.

### Control: the same-node EP4 arm reproduces the earlier cross-node EP4 sweep

| C | same-node EP4 TPOT ms | 09-10 cross-node EP4 TPOT ms | delta |
|---:|---:|---:|---:|
| 4 | 7.205778 | 7.199074 | +0.09 % |
| 16 | 10.968559 | 10.980900 | -0.11 % |
| 24 | 12.321298 | 12.276800 | +0.36 % |

So the node change between the 09-10 EP4 sweep and this one does not explain the EP1 gap.

### KV headroom (computed before C=32/40/48 were launched, then confirmed)

| Quantity | Value |
|---|---|
| KV pool per rank (`#tokens`) | 2,436,864, constant across C (set by mem-fraction 0.85) |
| `target_initialized_bytes` / `draft_initialized_bytes` per rank | 108.26 GB / 1.61 GB |
| Reserved tokens per request | 80,064 (`reserved_tokens = (C/4) * 80064` per rank) |
| C=48 worst case | 12 * 80064 = 960,768 tokens = 39 % of the pool |
| `Memory pool end. avail mem` at C=24 | ~41.6 GB |
| `max_memory_allocated_bytes` (C=4, 8, 48) | 254,654,069,760 (237.17 GiB) |

### Kernel identity (counted from each point's runtime.log, all 15 point dirs incl. the orphan)

| Point | `FlyDSL sparse MLA decode declined` | declined q shapes |
|---|---:|---|
| every EP1 and EP4 point | 8 | `(C/4, 64, 576)` and `(6*C/4, 64, 576)`, e.g. C=48: `(12, 64, 576)`, `(72, 64, 576)` |

With DPA the attention TP size per rank is 1, so each rank carries all 64 Q heads; FlyDSL declines both
the decode shape and the verify shape (6 draft tokens per request) at every point (8 lines per point).
Which fallback kernel ran was not logged. TileLang is inferred from the dispatch code (flydsl is a
try-then-fall-back selector routed into the tilelang branch) and was proven only at TP8/DPA C256 by a
with_stack trace (handoff:profile-ep8-c256-decode). `Loading tilelang libs` (4 per point, one per rank)
is printed by every rank at startup whatever backend is used and is not a marker. Both arms take the same
fallback path, so it does not differentiate EP1 from EP4, but the requested
`--dsa-decode-backend flydsl` is not the executed backend in this configuration.

### Setup-time phases (from `phase_seconds` in result json)

| Point | load_pool_capture s | bootstrap s | warmup_and_reset s | decode s |
|---|---:|---:|---:|---:|
| C=4 (first, cold) | 823.86 | 18.14 | 6.22 | 62.46 |
| C=8 | 62.18 | 1.94 | 2.20 | 78.15 |
| C=48 | 74.34 | 0.64 | 2.51 | 154.30 |

The cold first point is cold AITER JIT cache + page cache, not a different configuration:
`verify_iterations` stayed 2768 and decode time stayed monotone in C.

### Orphan C=24

A first C=24 run lost its local driver shell (host memory pressure from `tail` on a multi-MB single-line
tqdm log). The in-container run finished with a valid result (TPOT 11.3441 ms, 2115.63 tok/s) but no
`launch_status.json`; it was kept as evidence, excluded from the tables, and C=24 rerun cleanly
(11.361973 ms). The two agree to 0.157 %, which is one of the few within-node repeat measurements of
this harness.

Noise band: single runs everywhere; within-node repeat 0.157 % (this sweep), 0.205-0.266 % (later
allocator control), between-node 0.093-0.362 % at C<=24 (EP4 control vs 09-10) and up to 1.025 % at
C=128 (later). Verification single-reviewer.

## Environment

See `items/env/environment.md`. Summary: 1 node, 4 of 8 AMD Instinct MI355X (gfx950), ROCm driver
6.14.14, Ubuntu 24.04.4, kernel 6.8.0-107; `${IMAGE}` = an SGLang ROCm image pinned by digest, base
`lmsysorg/sglang:v0.5.18-rocm720-mi35x`, SGLang `402df1e1e453e1e85ec0f5ac4052d36598cc691a`, AITER
`2c71811b32c8ce2e1266aedaec199df7d90f597d`, torch `2.9.1+rocm7.2.0`, Triton `3.7.0+amd.rocm7.2.0`,
FlyDSL `0.3.2`, transformers `5.12.1` (the image-content versions are carried over from the 09-10 packup
of the same digest, not re-probed for this sweep). Model `${MODEL_DIR}` = GLM-5.2-MXFP4. Bench repo
HEAD `4b2b3bc39cc019a9c651c1bfdfd35eb6e63dcbae`, sweep pack-up committed as `c960f73e`.

## Watch out

- **Scope.** `scheduler_used: false`, `synthetic_prefix: true`, `simulated_acceptance: true`
  (`real_model_weights: true`, `real_moe_routing: true`). These are decode-loop numbers under simulated
  acceptance: not a serving benchmark and not a correctness statement. They are comparable only to other
  runs of the same harness.
- **TPOT and tok/s are one number.** Do not report "latency fell and throughput rose" as two findings.
- **The C=48 ceiling was not memory.** The pinned SGLang resets `max_running_requests` to 48 under
  speculative decoding and sizes the per-rank request pool as `48 // attn_dp_size` = 12 slots at dp4.
  This sweep stopped at C=48 for that reason; it was found in the next campaign. Pass
  `--max-running-requests C` (global; unknown flags pass through the bench's `server_cli` to SGLang) for
  C > 48. At C = 48 the default equals the explicit value and below 48 the cap is not binding, so these
  numbers stay comparable with later runs that pass the flag (not re-measured).
- **Requested kernel != executed kernel.** FlyDSL sparse MLA declined every decode and verify shape
  (64 local Q heads under DPA); which fallback ran was not logged (TileLang is an inference from the
  dispatch code, proven only at TP8/DPA C256 in handoff:profile-ep8-c256-decode). Count the decline line
  per point; `Loading tilelang libs` is printed by every rank in every run and is not a marker.
- **Same-node pairs only.** C=8 and C=20 were deliberately left unpaired because their only EP4 partner
  ran on a different node.
- **Single runs.** No repeats; the C>=40 widening is within the later-measured noise. Repeats at the
  points you will quote are the cheapest confidence gain.
- **Cold first point.** ~824 s `load_pool_capture` on a cold node vs ~62-74 s warm; CUDA-graph capture is
  silent, do not kill a quiet point before ~30 min.
- **Do not `tail` runtime.log.** Multi-MB single-line tqdm bars; run drivers as
  `setsid nohup ... > driver.log 2>&1 &`, monitor by file size or `grep -c`.
- **Shared/stale tenants.** A foreign container holding VRAM would have invalidated every number; check
  `docker ps` and VRAM before the first point. `docker stop` may print "did not receive an exit event"
  while succeeding: verify with `docker ps`.
- **Container env matters.** `SGLANG_OPT_USE_TOPK_V2=false`, `AITER_USE_FLYDSL_MOE_SORTING=1`,
  `SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=1` were set for both arms; changing them changes the measured
  configuration.
- **Mechanism not established.** The shrinking EP1 advantage is consistent with a roughly fixed per-step
  expert-dispatch cost amortised over a larger local batch, but no per-stage attribution was taken; this
  is a hypothesis.

## Open directions

- **Not isolated:** where the EP1 advantage comes from (MoE dispatch/combine vs expert GEMM shapes vs
  all-reduce). A per-stage profile of one EP1 and one EP4 point at C=4 (largest gap) would test the
  amortised-dispatch hypothesis; see handoff:kernel-profiling-overview for graph-mode attribution.
- **Not tried:** repeats (3 per arm) at the quoted points; DPA off with EP1 (the DPA crossover in
  handoff:sweep-tp4-ep4-dpa was measured only with EP4); a native FlyDSL-eligible config (attn_tp > 1)
  to separate the fallback-kernel cost from the EP effect; other EAGLE step counts or acceptance
  lengths; other ISLs.
- **Flip conditions on a new model (inference, untested):** larger local batches (the gap shrank to 0.5-2.5 % at C=64..128),
  more experts per token or larger expert count per GPU (TP-sharded MoE GEMMs get skinnier with TP), an
  MoE that does not fit TP-sharded per GPU, a different all-reduce/a2a backend (e.g. a DeepEP-style a2a
  instead of `none`), or a node size of 8 (see handoff:sweep-tp8-ep8-vs-ep1, where EP1 also won 9/10
  points but with a sign flip at C=224).
- **Structural alternatives if EP on/off stalls:** change the attention layout (DPA off at small C, DCP),
  change TP size (TP8 halves per-rank weights and batch), or attack the hot kernels directly (sparse MLA,
  indexer, MoE; see pdx:kernels and the kf-campaign handoffs).
- **Cheap analysis first:** read the MoE path for `ep_size == 1` vs `> 1` in the pinned SGLang
  (`moe_a2a_backend none`, the fused-MoE runner chosen by `moe_runner_backend auto`) with LSP/serena to see
  which collectives and GEMM shapes each arm issues. Concrete starting points in the pinned SGLang tree:
  `grep -rn "FlyDSL sparse MLA decode declined" python/sglang/srt/` (the head-count condition),
  `grep -rn "reset to 48 for speculative" python/sglang/srt/` plus the per-rank ReqToTokenPool sizing in
  `kv_cache_configurator.py` (around lines 1880-1883 at 402df1e1, from a code read in the next campaign),
  and in the bench `bench/topology.py` (`moe_ep_rank` / `moe_ep_size` derivation) and
  `bench/profile_decode.py:server_cli`. Upstream searches: `gh search issues --repo sgl-project/sglang
  "ep-size 1" "dp attention"`, `gh search prs --repo sgl-project/sglang "sparse mla" flydsl`,
  `gh search prs --repo ROCm/aiter "sparse mla" heads`. In an existing trace (the bench's per-rank
  `steps_rank_*.jsonl` hold only per-iteration wall seconds and a graph flag, no per-kernel split; the
  bench's `--profile` mode (current bench HEAD; confirm it exists in your checkout) opens a torch-profiler window and marks the run as not a performance measurement), sum the MoE
  dispatch/combine and all-reduce time per step. If that time at local batch 1 is far below the 13 %
  gap, the hypothesis is wrong and the GPU A/B is not the next step.

## Related

- handoff:tool-inprocess-step-bench (the bench), handoff:decode-bench-tools-overview
- handoff:sweep-tp4-ep4-dpa (09-10 EP4 DPA off/on baseline), handoff:sweep-tp4-highconc-ep (C=64..128,
  48-cap fix, C=160 infeasible), handoff:sweep-tp8-ep8-vs-ep1
- handoff:kernel-profiling-overview, handoff:profile-ep8-c256-decode
- pdx:decode-step-anatomy, pdx:kernels, pdx:tools

## Sources

- Pack-up "TP4 no-EP DPA sweep" (2026-09-11): README, notes, REPRODUCE, environment, results/report.md,
  results/summary csv, results/ep1-vs-ep4 same-node csv, scripts (driver, EP4 control, waiter, launcher,
  collector, container), spec, per-point result/launch_status json and runtime logs.
- Consolidated TP4 EP1-vs-EP4 C=4..128 report (2026-09-15), sections 1, 4, 5, 6.
- Research atoms T7-sweeps-tp4-ep1-dpa-sweep, -validity-gate, -flydsl-64head-fallback,
  -max-running-requests-cap, -cold-first-point, -noise-floor, -same-node-pairs, -ops-traps,
  -run-decode-launcher, -consolidated-tp4-report.
