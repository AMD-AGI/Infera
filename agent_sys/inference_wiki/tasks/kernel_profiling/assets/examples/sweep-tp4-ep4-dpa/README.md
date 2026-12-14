# TP4 / EP4 decode sweep, DP attention off vs on, C = 4..24 (in-process decode bench, GLM-5.2)

**Tags** `scope:di` `goal:max-tput` `kind:handoff` `stage:d` `bottleneck:kernel` `method:profiling` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Source** Infera Knowledge handoff `sweep-tp4-ep4-dpa` from the original `kernel_profiling` task package (draft, historical).

## Purpose

A `decode_bench_sweep` instance: the first topology sweep run with the scheduler-free in-process decode
bench (handoff:tool-inprocess-step-bench). Question: on one 4-GPU TP4 / EP4 decode instance, does attention
data parallelism (DPA: `--enable-dp-attention`, DP4 / attention-TP1) beat plain attention TP4 (DP1), and
where does the preference flip as global concurrency C grows from 4 to 24?

Transferability: [arch:MLA|DSA|MoE|MTP] for the numbers, [agnostic] for the method. The numbers only hold
for GLM-5.2-MXFP4 at ISL 70000 / OSL 10000 with EAGLE 5/6/1 under simulated acceptance 3.61 on MI355X.

Takeaway for a new model:
1. DPA vs attention-TP is a concurrency-dependent choice, not a fixed rule. Here DPA off was faster at
   C = 4..20 (by 14.57 % of the DPA-on TPOT at C4, shrinking to 1.19 % at C20) and DPA on was faster at C24
   (DPA-off TPOT 2.90 % above DPA-on). Sweep past your intended operating point before you choose.
2. Requested kernel != executed kernel. Every DPA-on point declined the FlyDSL sparse-MLA decode kernel
   (each rank carries 64 local Q heads; the decline message asks for 8 or 16) and fell back to the stack's
   non-FlyDSL path; DPA-off C20/C24 verify (120/144 rows, message asks for 1..96) fell back too. Which kernel
   the fallback ran was NOT established: the pinned SGLang source was not read, and `Loading tilelang libs`
   is logged on all ranks in every point (also DPA-off C4, which has no decline), so it is not a fallback
   marker. So this sweep compares the pinned stack's dispatch/fallback policy, not DPA alone. Grep the
   decline and `FlyDSL sparse MLA decode engaged` lines from the runtime log for every point.
3. Per-rank KV demand differs 4x: the bench reserves 80,064 tokens per local request, so 1,921,536 tokens
   per rank at DPA-off C24 (local bs 24) vs 480,384 at DPA-on C24 (local bs 6). The per-rank KV pool is not
   the same in both arms either (target KV + DSA index buffer bytes per rank: 136.43 GB off vs
   115.30 GB on, constant over C). The maximum C each arm can hold was not measured; for a KV-bound decode
   leg compute it before comparing TPOT.

## How to run

The full command set is in `items/command` (placeholders; faithful to what ran). Procedure:

1. Container: one 4-GPU container from `${IMAGE}`, model mounted read-only, env as in the table below.
   Keep the image's tuned AITER config CSVs as they are (they are part of the measured configuration).
2. Smoke both arms at a tiny shape (ISL 1024, OSL 32, warmup 3, max-steps 4, C=4) to pay the cold JIT
   cost once (the first cold smoke took 891 s, of which load/pool/capture 802.27 s; hot points 153-217 s).
3. Sweep: for `dpa in off on`, for `C in 4 8 16 20 24`, one point per iteration directory, sequentially on
   the same node and container (DPA off first, then DPA on). Each point:
   `profile_decode.py --tp-size 4 --ep-size 4 --batch-size C --input-len 70000 --output-len 10000
   --accept-length 3.61 --warmup-steps 10 --enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope
   --mem-fraction-static 0.85 [--enable-dp-attention]`.
   `--batch-size` is GLOBAL; with DPA the bench sets local batch = C/4. In both arms it captures exactly
   one decode graph size = local batch (`--cuda-graph-bs-decode <local>` and `--cuda-graph-max-bs-decode <local>`).
4. Gate every point (collector, exit non-zero on any miss): `complete: true`; `useful_output_tokens == C*10000`;
   `verify_iterations == 2768`; `realized_accept_length == 3.6134393063583814`; all ranks executed 2768
   target / draft / draft-extend graphs; resolved tp/ep/dp/local batch as requested; launcher exit 0.
5. Kernel identity per point: count `FlyDSL sparse MLA decode declined`, `FlyDSL sparse MLA decode engaged`
   and `gfx950 fused DSA indexer enabled` lines in `runtime.log` (grep, never `tail`: the log has multi-MB
   single-line progress bars).
6. Read `tpot_ms` (= elapsed*1000*C/useful). `tok/s = C*1000/TPOT` is an identity in this harness, so it is
   one number, not two.

Decision rule: keep the topology that wins at your target C by more than the noise floor of your host
(measured later on this harness from opportunistic repeats: about 0.2 % within a node, up to about 1.0 %
between nodes, plus one unexplained 4.75 % gap on another node, see handoff:sweep-tp4-highconc-ep) AND that runs the same attention kernel in both arms; if the arms run
different kernels, report it as a dispatch comparison and run the kernel-matched control (Open directions).

Bench-side changes that made DPA measurable (no SGLang/AITER patch): a `DecodeTopology` object that maps
global C to per-rank `ParallelState` (`attn_tp_size = tp/dp`, `attn_dp_rank = rank` under DPA) and counts
outputs once per DP shard (all 4 ranks under DPA, rank 0 only without); base-request DP token metadata
(`global_num_tokens = [local_bs]*dp`, the pinned ForwardBatch scales it per speculative phase, so do not
multiply by 6 again); a shared acceptance RNG seed (1234) plus a 7-integer cross-rank progress all-gather
every iteration, because divergent per-DP completion would deadlock the collective loop. Copy:
`items/code/topology.py`.

Cheap analysis before a GPU run on a new model:
- Read the attention backend's shape gates (here, per its decline messages, the FlyDSL sparse-MLA decode
  accepts q heads 8 or 16 and rows 1..96) and compute local heads = num_heads / attn_tp and
  verify rows = local_bs * draft_tokens for each arm. If one arm falls outside the gate, the A/B is a kernel A/B; you know it before launching.
- Resolve the config CPU-only (server_args + topology) and print the per-rank KV reservation and graph bs.
- Check `max_running_requests` resolution (spec decoding reset it to 48 on this stack, see
  handoff:sweep-tp4-highconc-ep) if you go above C=48.

## Result

GLM-5.2-MXFP4, TP4 EP4, ISL 70000, OSL 10000, EAGLE 5/6/1, simulated acceptance 3.61, FP8 KV, MI355X x4,
one node, 2026-09-10. Single run per point (n=1). All 10 points pass the gate. Evidence class: experiment.
Machine-readable: `items/result/sweep_tp4_ep4_dpa.csv`.

| C | DPA off TPOT ms (local bs) | DPA on TPOT ms (local bs) | off-vs-on delta (rel. to on) | off tok/s | on tok/s | off tok/s/GPU | on tok/s/GPU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 6.150486 (4) | 7.199074 (1) | -14.57 % | 650.355 | 555.627 | 162.59 | 138.91 |
| 8 | 7.999084 (8) | 8.870461 (2) | -9.82 % | 1000.115 | 901.870 | 250.03 | 225.47 |
| 16 | 10.286111 (16) | 10.980857 (4) | -6.33 % | 1555.496 | 1457.081 | 388.87 | 364.27 |
| 20 | 11.667059 (20) | 11.807833 (5) | -1.19 % | 1714.228 | 1693.791 | 428.56 | 423.45 |
| 24 | 12.632195 (24) | 12.276834 (6) | **+2.90 %** | 1899.907 | 1954.901 | 474.98 | 488.73 |

Negative delta = DPA off faster. Crossover between C20 and C24; margin (1.19 % -> 2.90 %) is close to the
later-measured noise floor, so the crossover is indicative, not established.

Which attention kernel actually ran (per-point runtime-log scan, all 4 ranks):

| Arm | C | FlyDSL sparse-MLA decode declines | `FlyDSL sparse MLA decode engaged` lines | `gfx950 fused DSA indexer enabled` lines |
|---|---|---|---|---|
| DPA off | 4, 8, 16 | none | 4 | 4 |
| DPA off | 20 | `seq 120, need 1..96` on 4 ranks (verify) | 4 | 4 |
| DPA off | 24 | `seq 144, need 1..96` on 4 ranks (verify) | 4 | 4 |
| DPA on | 4..24 | `q shape (6/12/24/30/36, 64, 576), need (seq, 8 or 16, 576)` at verify and `(1/2/4/5/6, 64, 576)` at draft capture, 4 ranks | 0 | 4 |

The fallback runs inside the CUDA graph, so graph counters still pass (2768 target / draft / draft-extend
executions on every rank in every point).

Other per-point measurements (same runs):

| Quantity | DPA off | DPA on | Note |
|---|---|---|---|
| KV reserved tokens per rank | 80,064 x local bs (320,256 at C4 .. 1,921,536 at C24) | 80,064 x C/4 (80,064 .. 480,384) | 80,064 = 80,000 tokens/request + 12 speculative reserve, rounded up to page size 64 |
| Target KV + DSA index buffer bytes per rank (`target_initialized_bytes`, physically initialised) | 136,432,684,800 | 115,301,203,200 | constant over C in each arm; why DPA on gets a smaller pool was not examined |
| max_memory_allocated per rank | 237.57 .. 239.43 GiB | 237.28 GiB | pool is sized by mem-fraction 0.85, not by C |
| load_pool_capture (hot) | 49.2 .. 58.8 s | 51.2 .. 61.8 s | excluded from TPOT |
| decode window | 61.5 .. 126.3 s | 72.0 .. 122.8 s | the measured window |
| launch wall | 153 .. 217 s | 153 .. 214 s | ten points sum 1850 s |
| acceptance histogram | {3: 1070*C, 4: 1698*C} | same | identical work in both arms |

Later context (same harness, other handoffs): with EP turned off (TP MoE, EP1) at TP4 / DPA on, TPOT fell
13.32 % at C4 and 6.09 % at C48 vs a same-node EP4 control that reproduced this sweep's DPA-on numbers
within 0.4 % (handoff:sweep-tp4-noep-dpa).

## Environment

| Item | Value |
|---|---|
| Hardware | 1 node, 4 x AMD Instinct MI355X (gfx950:sramecc+:xnack-), 294,896 MiB per GPU reported, driver 6.14.14; GPUs 0-3 via `HIP_VISIBLE_DEVICES=0,1,2,3` |
| Image | `${IMAGE}`: ROCm SGLang image built on upstream `lmsysorg/sglang:v0.5.18-rocm720-mi35x` with a pinned SGLang fork commit `402df1e1e453e1e85ec0f5ac4052d36598cc691a` and AITER fork commit `2c71811b32c8ce2e1266aedaec199df7d90f597d` (a teammate's GLM-5.2 development forks) |
| Torch | 2.9.1+rocm7.2.0 (probed in the container) |
| Other (second-hand, same image earlier) | Python 3.10, Triton 3.7.0+amd.rocm7.2.0, FlyDSL 0.3.2, transformers 5.12.1 |
| Model | `${MODEL_DIR}` = GLM-5.2-MXFP4, mounted read-only |
| Container env | `AITER_USE_FLYDSL_MOE_SORTING=1`, `SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=1`, `SGLANG_OPT_USE_TOPK_V2=false`, `HF_HUB_OFFLINE=1`, `PYTHONNOUSERSITE=1`, image-keyed `AITER_JIT_DIR` |
| Resolved server args | `--tp-size 4 --ep-size 4 --dp-size 1|4 [--enable-dp-attention] --moe-a2a-backend none --speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-num-draft-tokens 6 --speculative-eagle-topk 1 --kv-cache-dtype fp8_e4m3 --dsa-decode-backend flydsl --dsa-prefill-backend flydsl --dsa-topk-backend aiter --cuda-graph-bs-decode <local bs> --cuda-graph-max-bs-decode <local bs> --random-seed 1234 --disable-radix-cache --skip-tokenizer-init --disable-overlap-schedule --enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope --mem-fraction-static 0.85` |
| Bench | in-process decode bench (`bench/profile_decode.py` + `bench/topology.py` + `bench/batch_state.py`), see handoff:tool-inprocess-step-bench |

Details: `items/env/environment.md`.

## Watch out

- **Not a pure DPA A/B.** Different attention kernels ran in the two arms (FlyDSL vs an unidentified fallback), and the
  two arms also run different per-rank shapes (local bs C vs C/4). Report it as "this stack's DPA on/off".
- **Simulated acceptance.** One acceptance scalar per iteration broadcast to the batch (realized 3.6134393063583814);
  synthetic, physically initialised FP8 KV prefix. Decode-loop performance only: not serving, not correctness,
  no client ITL distribution.
- **Single runs.** n=1 per point; the C20/C24 crossover margin is near the noise floor measured later.
- **Extra collective in timing.** The 7-int cross-rank progress all-gather runs every measured iteration and is
  inside TPOT. Do not compare these numbers with an older harness that lacks it and attribute the gap to topology.
- **Cold first point.** 891 s cold smoke vs 153-217 s hot points; capture is silent. Waiting is cheaper than
  restarting a quiet process (a stale JIT lock after a mid-compile kill looks the same; see `items/watchout`).
- **Shared node.** GPU exclusivity was checked at setup and exit, not continuously.
- **Graph bs = local bs.** Only one decode graph size is captured per point; the numbers say nothing about
  padding cost of a server that captures a bs ladder.

## Open directions

Not tried / not isolated:
- **Kernel-matched control.** First identify the fallback kernel (read the decline branch of the decode
  backend in the pinned SGLang, or take a profile of one DPA-on point and read the attention kernel name). Then
  run DPA off with the FlyDSL sparse-MLA decode disabled (force the same fallback path as DPA on),
  or add 64-head support, so that only the topology differs. Without it the C4 gap (-14.57 %)
  cannot be split into "DPA overhead" and "fallback kernel cost". Cheap first step: profile one point per arm
  (handoff:kernel-profiling-overview) and compare the sparse-MLA kernel's share of the step.
- **Beyond C24.** The sweep stopped at C24; the DPA-on advantage may widen or flatten above it. Per-rank KV
  demand is 4x lower with DPA (with a 15 % smaller pool), so DPA off may hit the KV limit first at high C;
  neither arm's maximum C was measured here.
  Pass `--max-running-requests C` above C48 (hidden cap).
- **Repeats.** One point per condition; at least the C20/C24 pair needs 3+ repeats (ABBA order) before the
  crossover is a finding.
- **Per-stage attribution.** No profile was taken for either arm; where the DPA-off advantage at low C comes
  from (attention TP all-reduce vs DP gather/scatter vs kernel choice) is not established.
- **EP dimension.** EP4 was fixed here; EP1 was faster at TP4 DPA on (handoff:sweep-tp4-noep-dpa,
  handoff:sweep-tp4-highconc-ep). The DPA-off arm was never run with EP1.

Conditions under which the conclusion could flip on a new model:
- More KV heads per rank or an attention kernel that supports the DPA head count -> DPA-on low-C penalty may shrink.
- A model whose attention kernel has a row limit (here verify rows <= 96) hit by DPA-off at modest C -> DPA off
  falls back earlier.
- Lower acceptance or different draft depth changes verify rows = local bs x draft tokens, moving both gates.

Structural alternatives if this lever stalls: decode context parallelism (DCP) instead of DPA for long contexts
(pdx:decode-dpa-vs-dcp), or an EP/TP-MoE change (handoff:sweep-tp4-noep-dpa).

Analysis to do before spending GPU time:
- Read the attention backend dispatch (decode backend entry and its decline conditions) via LSP/serena and
  tabulate, per arm and C, whether the requested kernel is eligible.
- Search upstream SGLang / AITER issues and PRs for the sparse-MLA head-count and row limits on gfx950 for the
  backend in your image; a fix that lifts the 64-head limit makes the kernel-matched control possible.
- Compute KV reservation per rank for both arms at your target C and ISL; if DPA off cannot fit the target C,
  the TPOT comparison is moot.

## Related

- handoff:tool-inprocess-step-bench (the bench used here)
- handoff:sweep-tp4-noep-dpa (next campaign: EP1 at TP4 DPA on, same-node EP4 control)
- handoff:sweep-tp4-highconc-ep (C64-C128, noise floor, max-running-requests cap)
- handoff:sweep-tp8-ep8-vs-ep1 (TP8 DPA curve)
- handoff:kernel-profiling-overview (how to profile one point per arm)
- handoff:decode-bench-tools-overview
- pdx:decode-dpa-vs-dcp, pdx:deployment-shape, pdx:decode-step-anatomy, pdx:measurement-discipline

## Sources

- Pack-up "TP4/EP4 DPA decode sweep" (2026-09-10): README, REPRODUCE, environment, notes, patches README,
  evidence report, summary CSV, per-point verification JSON, per-point result/config JSON, scripts
  (sweep driver, launcher, container creation, collector), bench `topology.py`.
- Consolidated TP4 EP1-vs-EP4 C4-C128 report (2026-09-15), section 3 (DPA off vs on) and section 4 (noise floor).
- Research group T7 notes and atoms (`T7-sweeps-tp4-ep4-dpa-onoff`, `T7-sweeps-dpa-crossover`,
  `T7-sweeps-flydsl-64head-fallback`, `T7-sweeps-validity-gate`, `T7-sweeps-cold-first-point`,
  `T7-sweeps-tps-tpot-identity`, `T7-sweeps-noise-floor`).
