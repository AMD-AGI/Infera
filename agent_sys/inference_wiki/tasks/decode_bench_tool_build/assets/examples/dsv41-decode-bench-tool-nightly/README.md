# DSv4.1-Flash decode bench tools (tool3 whole-step, tool2 per-op) ported to SGLang 1.0 nightly 5d521f0d2a, MI355X

**Tags** `scope:di` `goal:max-tput` `kind:handoff` `stage:d` `bottleneck:kernel` `method:decode-bench` `model:deepseek-v4-1-flash` `engine:sglang` `hardware:mi355x` `evidence:historical`

**Source** Infera Knowledge handoff `dsv41-decode-bench-tool-nightly` (release proposal, pending source review). This public extract preserves selected artifacts of the recorded run.

The extract retains the source interface, porting notes, live shape census, tool2 table, a selected tool3 replay artifact, and the environment. Compare phase and matched batch/context when mapping replay to service. The full historical runner tree, private branch artifacts and downloaded raw traces are separate dependencies. Start a new port with the included task and its GLM fake-input/in-process fixtures.

## Purpose

Two in-process decode bench tools, ported from the SGLang 0.5.23 11-11 image (sglang `6be0d75ae`) to the SGLang 1.0
nightly image `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` (sglang `5d521f0d2a`, aiter `581579ab`), and run on
DeepSeek-V4.1-Flash at the D-engine topology of the SGLang PD AgentX baseline (D TP4, attention-DP4, EP4, DSPARK
speculative decoding block 5, simulated accept length 3.51, 8x MI355X node, D on 4 GPUs).

- **tool3 (family 3, in-process whole-step bench)** answers "what does one full DSPARK iteration (draft + verify +
  accept/commit) cost per D rank at batch B per rank and context L, and which kernel families make it up?" Chosen
  because the mission (cut decode TPOT of the PD D engine at D running/rank < 40) needs step-time curves over B and L
  and graph-mode kernel profiles without bringing up a PD stack per point.
- **tool2 (family 2, per-operator graph-replay roll-up + shape export)** answers "which per-layer operator rows make up
  the step, at which operator shapes" (used for the operator workset / KernelForge selection). It is a port of a
  teammate's tool (AKLR-style shape export); second-hand in design, first-hand in this run.
- The port is 18 changes (`items/codes/dsv41_decode_bench_tool_nightly.packup_20261204/results/PORTING.md`), including
  the hybrid-SWA KV-capacity fix, the per-step sampling-rows fix, the synthetic-prefix SWA cursor fix and the tool2 SWA
  requirement fix found only after GPU runs (items 15-18).
- Result on 2026-12-02 (cluster A node, one node, one scheduler job): tool3 completed a 15-point grid
  B {8,16,24,32,40} x L {32k,128k,300k} (+ parity point and smoke), every point's graph counters equal the iteration
  count (target 72 / draft 72) and the realized accept is 3.5694 at every grid point; tool2 completed B {8..40} at
  ISL 4096 with roll-up/forward ratio 0.985-0.995. Calibration against the real PD D engine is a direct match at one
  batch bin (B32: tool3 -3.8 % / -1.6 % vs the D log) plus two indirect points; status `open` (see Boundary).
- Use since 2026-12-03 (update 2026-12-06): tool3 became the decode-step A/B gate for KernelForge kernel overlays
  (arm A = image, arm X = overlay). Four A/B rounds 12-03 .. 12-05 measured B32 step deltas of -3.19 % (12-03, node D,
  overlay hit at B32 by mHC + GEMM only) to -7.01 % (12-05, node C on a second cluster, all 6 overlay ops hit); the rounds
  differ in node, op coverage and Forge heads at once, so the sequence is not a same-node trend and no single factor is
  isolated. The latest round added a 3-rep leave-one-out. See "Measurements over time".

Transferability: [specific] for the code (DeepSeek-V4.1-Flash, DSPARK, DSA sparse MLA with SWA + compressed KV,
Engram, SGLang 5d521f0d2a); [arch:DSA] [arch:SWA-hybrid-KV] [arch:MTP/DSPARK] for the port items 15-18 (hybrid SWA
allocator, per-request SWA ring); [agnostic] for the method (port by code read first, mark every change in code with
the tree id, gate on graph counters and a deterministic accept, compare with the D-engine log at the same running bin).

Full kit: infera commit `626535bab` (branch `dev/yihou/dsv41`), path
`yihou/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261204` (this handoff carries part 1 "measure" of it;
the full packup, incl. tool3 per-point torch traces, is untracked in the local worktree and on cluster A NFS, see
`items/codes/POINTER.md`).

## Interface

All numbers here are performance-only: acceptance is simulated (`SGLANG_SIMULATE_ACC_LEN=3.51`, match-expected) and
prefix KV is random bytes; no output is correct text.

Code: `items/codes/dsv41_decode_bench_tool_nightly.packup_20261204/scripts/`
(`tool3_nt/` = tool3 ported, `tool2_nt/` = tool2 ported, `common/`, `presets/`, `measure_scripts/` wrappers,
`node/` node env, `nfs_chain/` + `e2e/` the real-server reference launchers, `capture/` Triton call-site capture).
Port diffs against the originals at infera `02a3ff5f8` (`yihou/inproc_bench_20261125/sglang_inproc/{tool3_spec_step,tool2_perop}`,
`.../common`): `patches/tool3_port_5d521f0d2a.diff`, `patches/tool2_port_5d521f0d2a.diff`, `patches/common_port.diff`
(apply with `patch -p3` for tool3/tool2, `-p2` for common, inside a copy of the original), plus the Engram GTT overlay
`patches/engram_gtt_overlay/engram.py` (bind-mounted read-only over `sglang/srt/layers/engram.py`, as every baseline engine does).

Node layout the scripts expect: `KIT/{common,sglang_inproc/{tool3_spec_step,tool2_perop,presets}}`, built by
`scripts/measure_scripts/sync_kit_nt.sh <node> <dest>` (ssh + rsync; on cluster A stage via NFS + `${NODE_EXEC}` instead).
Environment (`scripts/node/t3_env.sh`): `KIT_DIR WORK_DIR CACHE_DIR CONTAINER=${OWNER_TAG}-dsv41-inproc-nt MODEL_DIR IMAGE
PINNED_DIGEST PIDHOST=0 EXTRA_MOUNTS` (Engram overlay). Container: `GPUS=0,1,2,3 bash $KIT_DIR/sglang_inproc/tool3_spec_step/scripts/create_container.sh`
(asserts the image id equals `PINNED_DIGEST`; container name must match `${OWNER_TAG}-(inproc|dsv41)-*`, docker label
`owner=${OWNER_TAG}`, and `WORK_DIR` / `CACHE_DIR` must contain the string `${OWNER_TAG}`; see Environment).

tool3, one point per (B per rank, L) - `scripts/measure_scripts/run_grid_t3.sh "<B list>" "<L list>" [tag]` runs, per point:

    ARGS_FILES=../presets/t3_nt_d.args bash $S/run_decode.sh "$N" --tp-size 4 --ep-size 4 --enable-dp-attention \
      --batch-size $((4*B)) --max-running-requests 1024 --input-len $L --output-len 256 --accept-length 3.51 --warmup-steps 3 \
      --synthetic-prefix-tail 2048 --log-interval 20 \
      --profile --profile-start-step 40 --profile-num-steps 5 --profile-ranks all --profile-top-n 80

(`--batch-size` is GLOBAL = 4 x B per rank; `--enable-dp-attention` is translated to `--attn-dp-size 4` by the ported
`server_cli`, PORTING item 5.) Outputs per point in `$WORK_DIR/iterations/<name>/`: `config_yihou.json` (incl. the
resolved engine args, `cuda_graph_bs_decode`), `result_yihou.json` (realized accept, `graph_execution_counts`,
`synthetic_prefix`, `simulated_acceptance`, `real_model_weights`, `real_moe_routing`, `scheduler_used`, `timing_boundary`,
`target_backend`), `steps_yihou.jsonl` (per-iteration seconds), `kernel_table.{txt,json}` and `profile/` (torch traces).
Metric identities: step ms = per-iteration seconds of unprofiled iterations (excluding the 3 warm-up and the profiled
38-46 window), p50, regenerated by `python3 -I -B items/codes/regen/step_table.py <point_dir>...` (a 2026-12-04
reconstruction, see Watch out); TPOT ms = step / realized accept; GPU family ms = `scripts/measure_scripts/kernel_table.py --steps 5`
over the 5 profiled iterations, mean of 4 ranks.

tool2 - `scripts/measure_scripts/run_t2_grid.sh t2m4_l4k 4096 "32 64 96 128 160" --disable-radix-cache --max-running-requests 1024`
(global CONC = 4 x B per rank; SIM env `SGLANG_SIMULATE_ACC_LEN=3.51 SGLANG_SIMULATE_ACC_METHOD=match-expected
SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`, preset `presets/t2_nt_d.args`). Outputs: per-CONC report markdown
(`results/t2/t2m4_l4k/*.md`): per-op rows in ms per DSPARK step (verify per-op rows x layer count + draft row), rank max,
plus the graph forward time and the roll-up / forward ratio. Shape export runs (`t2x*`) write `aklr_export/rank*/calls.*.jsonl`.

Reference (real server): the c320 AgentX 2P1D PD stack launched by `scripts/nfs_chain/launch_nt1s_prof_yihou.sh <JOB> <tag>`
-> `go_ca_nightly.sh` -> `s3_pd_2p1d4_8.sh` / `s3_pd_lib8.sh`; D step per running bin from the D log with
`python3 -I scripts/measure_scripts/dlog_steptime.py <run>/d0/server.log --running 21 40 --since '2026-12-02 14:13:00' --until '2026-12-02 14:33:00'`
(step = running x accept / gen throughput per "Decode batch" line).

One point from scratch: `items/command` (tool3 B32/L128k; needs `MODEL_DIR`, `IMAGE`, `WORK`, optional `OWNER_TAG`, 4 idle
GPUs; assembled from the kit steps, not run as a whole). Ordered
steps for everything: `items/codes/dsv41_decode_bench_tool_nightly.packup_20261204/REPRODUCE.md`.

## Boundary

What is real and what is synthetic (tool3 records these fields in every `result_yihou.json`):

| item | tool3 | tool2 |
|---|---|---|
| weights | real (`real_model_weights: true`) | real |
| prefix KV | random bytes reached through the engine prefix-hit path; only the last 2048 tokens really prefilled (`--synthetic-prefix-tail 2048`, PORTING 11) | real prefill at ISL 4096 (L only moves the DSA indexer) |
| MoE routing | model router on random token ids (`real_moe_routing: true`) | forced balanced routing (all 96 local experts read) |
| acceptance | simulated 3.51 match-expected; realized 3.5694 over 72 iterations | simulated 3.51 (SIM env) |
| scheduler / arrivals / PD transfer / Mooncake / GEM allocator | none (`scheduler_used: false`) | none |
| B and L across DP ranks | uniform | uniform |
| graph buckets | only the local batch is captured (B in {8,16,24,32,40} are server buckets) | per CONC |

Refused / not covered: no `--disaggregation-mode decode`, no Mooncake, no GEM allocator LD_PRELOAD (memory placement
only); per-rank skew of the served engine (Tp = max over ranks) is not reproduced; tool2 at L 32k ran out of SWA in the
MTP real-prefill bootstrap (t2m2/t2m3), so tool2 numbers are at ISL 4096 only. Timing boundary of tool3 (verbatim from
`result_yihou.json`): "complete internal speculative loop (prepare_for_decode + DP sync + draft/verify/accept/commit) +
synchronization + bookkeeping; excludes bootstrap/warmup/load/capture".

Equivalence evidence vs the real PD D engine (e2e run v200mp, c320 AgentX 2P1D, same image and node, scored window
2026-12-02 14:13-14:33Z, D log "Decode batch" lines, accept 3.51 simulated in both):

| batch bin | tool side (metric) | server side (metric) | delta |
|---|---|---|---|
| B32, L128k | tool3 t3g_b32_l128k step p50 33.33 ms | D log running 21-40: step p50 34.63 ms (running mean 31.8, ctx/req p50 194.9k) | -3.8 % |
| B32, L300k | tool3 t3g_b32_l300k step p50 34.06 ms | same | -1.6 % |
| B32, L128k (host busy compiling) | tool3 t3p_b32_l128k 34.96 ms | same | +1.0 % |
| B~12 (indirect) | tool3 B8 21.19 / B16 25.76 ms at L128k; no point run at B12 (HOT_OPS interpolation ~23.5 is arithmetic, not a measurement) | D log running 1-20: 23.63 ms (running mean 11.9, ctx/req p50 160.3k) | not measured |
| B~37 (indirect, profiler loaded) | tool3 t3g_b40_l128k GPU busy 36.66 ms (step 37.19) | calibrated-profiler e2e v200c2 bs 36-38: GPU 36.14 ms (VERIFY 33.46 + DRAFT 2.67); D log running 34-40 step 37.3 ms | +1.4 % (busy vs busy; tool3 vs D log step -0.3 %) |
| B32 (tool2) | tool2 graph forward sum 31.23 ms at ISL 4096 | D log 34.63 ms at ctx ~195k | different L; not like-for-like |

Bar (task readme): >= 3 batch sizes within ~5 %. Met directly at one batch bin (B32) and indirectly at B~37 (profiler
loaded, busy-vs-busy) - so success item 2 is NOT met as stated; status `open`. tool3 same-node noise floor: not
measured with a repeat pair; t3g vs t3p at B32/L128k differ by 4.9 % with the host compiling during t3p.

Executed backend per point (first-hand read of `results/t3/*/kernel_table.txt`, L128k): attention backend `dsv4`,
`target_backend DeepseekV4HipRadixBackend` at every point; `_sparse_mla_BLOCK_M_32` at B8, B16, B40 and
`_sparse_mla_BLOCK_M_16` at B24, B32; `bmm_a8w8_mxscale` tile t64x32x512 (B8), t64x64x256 (B16), t96x64x256 (B24, B32),
t128x64x128 (B40); MoE GEMM1 `mfma_moe1_..._t32x128x256` (B8, B16) and `_t64x256x256` (B24-B40). The e2e calib window
(bs 36-38, bucket 40) ran BLOCK_M_32 and t128x64x128, so compare tool3 B40 with it, not B32. The draft 1280x5120 FP8
GEMM uses aiter's default (untuned) config at every M (D log `not found tuned config`). Every tool3 grid point is a
sweep across these kernel switches.

## Measurements over time (tool3 decode-step A/B, added 2026-12-06 in v2, revised in v4 and v5)

Same tool3 shape in every row: L 131072, OSL 256, simulated accept 3.51 (realized 3.569 in every completed run, both arms;
one planned overlay4 A run exited rc=137 with no result), unprofiled, metric = per-run median step ms over iterations
after the first 3, mean over runs of the same (B, arm). A = native nightly image; X = the overlay of that round (kernels
in sibling handoff `dsv41-decode-kf-campaign`). "Ops hit" = overlay keys in the rank-0 per-process hit sample of the X
runs at that B (last column of the cited table).

| date (UTC) | node | X = overlay | ops hit (rank-0 sample) | B8 A -> X | B32 A -> X | B40 A -> X | reps A/X (B8, B32, B40) | source |
|---|---|---|---|---|---|---|---|---|
| 12-03 13:50-14:30Z | node D (cluster A) | r1: Forge round-1 best of mHC, smla, GEMM | B8: mHC, smla, GEMM; B32 / B40: mHC, GEMM only (no smla key) | 21.150 -> 20.464 (-3.25 %) | 33.284 -> 32.221 (-3.19 %) | 37.223 -> 36.076 (-3.08 %) | 1/1, 2/2, 1/1 | packup `parts/3_forge_r1/results/t3_abc/ab_table_abc2.md` |
| 12-03 23:22-23:46Z | node D (cluster A), other scheduler job | overlay4: mHC e1e5921 + smla 7c59eef + GEMM 950c607 (round 2) | B8: mHC, smla, GEMM; B32 / B40: mHC, GEMM only (no smla key) | 21.143 -> 20.099 (-4.94 %) | 33.315 -> 31.797 (-4.56 %) | 37.074 -> 35.329 (-4.71 %) | 1/1, 1/2 (2nd A run rc=137, no result), 1/1 | packup `parts/4_forge_r2/results/t3_r2_ab/ab_table_abr2.md` |
| 12-04 03:10-04:02Z | node E (cluster A) | r5: overlay5, 5 ops round-2 heads + aiter-main router top-k | all 6 at B8 / B32 / B40 | 21.245 -> 19.613 (-7.68 %) | 33.373 -> 31.475 (-5.69 %) | 37.251 -> 35.318 (-5.19 %) | 1/1, 4/2, 1/1 | packup `parts/5_overlay5_ab/results/r5_summary.md`, hits in `parts/5_overlay5_ab/results/nfs_*_r5/ab_table_r5.md` |
| 12-05 12:25-12:55Z | node C (cluster B) | r3: overlay6, 5 ops round-3 heads + router top-k | all 6 at B8 / B32 / B40 | 21.163 -> 19.368 (-8.48 %) | 33.664 -> 31.303 (-7.01 %) | 37.515 -> 34.814 (-7.20 %) | 1/1, 2/2, 1/1 | `items/codes/r3_cluster_b_20261205/ab_table_r3o.md` |

In r1 and overlay4 the B32 / B40 deltas are therefore mHC + GEMM; only their B8 delta includes smla. First-hand: no smla key
at B32 / B40 in the rank-0 hit sample (`parts/4_forge_r2/README.md`, `notes.md` N8). Second-hand: that overlay4's smla plan
covers rows <= 120 is quoted there from the mission log ("per mission log"), not from the packup's own check.

Leave-one-out at B32 L128k (ms the op saves = LOO arm - X):

| date | node | runs per arm | X ms | indexer | router top-k | others | source |
|---|---|---|---|---|---|---|---|
| 12-04 (r5) | node E (cluster A) | LOO arms 1, X 2 (the A/B X runs) | 31.475 (31.474 / 31.476) | 0.222 | 0.124 | mHC 0.734, smla 0.708, GEMM 0.561, MoE 0.189 (sum 2.538 > X saving 1.898: not additive) | `r5_summary.md` |
| 12-05 (r3n) | node C (cluster B) | 3, rotated order | 31.320 (31.290-31.364) | 0.174 (31.457-31.520) | 0.145 (31.435-31.488) | not run | `items/codes/r3_cluster_b_20261205/loo_table_r3n.md` |

Read with care: "packup" = infera `626535bab` path `yihou/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261204/`.
The four rows ran on three different nodes (D, E, C) and the overlays differ in op coverage and heads, so no row-to-row
difference is attributable to one cause; compare deltas within a row, not X values across rows. Arm A at B32 per node:
33.284 and 33.315 ms (node D, two jobs), 33.373 (node E), 33.664 (node C). Rows with 1 rep per arm have no noise estimate
of their own. Repeat spreads measured at B32 (max - min, % of the mean): arm A r1 33.200 / 33.368 = 0.168 ms (0.50 %,
the largest A spread measured), r5 4 runs 33.310-33.432 = 0.122 ms (0.37 %), r3 33.640 / 33.688 = 0.048 ms (0.14 %);
arm X r1 32.246 / 32.195 = 0.051 ms (0.16 %), overlay4 31.784 / 31.810 = 0.026 ms (0.08 %), r5 31.474 / 31.476, r3 31.321 /
31.284 = 0.037 ms (0.12 %); r3n LOO ranges 0.053-0.074 ms per arm (X 0.074). These are within-round repeats only; no
same-node repeat of a whole round was run. Step deltas are not e2e: the c320 PD e2e results of these overlays are in
`dsv41-decode-kf-campaign`. Round-3 protocol, gates, arm-composition check and the copied scripts:
`items/codes/r3_cluster_b_20261205/README.md`.

## Environment

Variables used in this handoff (defined once here; the original values are internal and are not reproduced):

- `${OWNER_TAG}` (default `yihou` in every script, override it): your own name tag. Prefix of every container
  (`${OWNER_TAG}-inproc-*`, `${OWNER_TAG}-dsv41-*`), value of the docker label `owner`, and the string the kit's path
  guard (`common/lib.sh kit_yihou_path`, `sync_kit*.sh`) requires in `WORK_DIR`, `CACHE_DIR` and the kit destination.
- `${NFS_ROOT}`: your own dir on cluster A's shared NFS (launch chain, run dirs, overlays, kit staging, packup backup).
  `${NFS_ROOT_B}`: the same on cluster B (`scripts/e2e/launch_cb_nt1s_prof_yihou.sh` and the round-3 scripts in `items/codes/r3_cluster_b_20261205/`).
- `${NODE_SCRATCH}`: your own dir on the GPU node's local disk (docker runtime dirs, staged model, tool3 work dir; must
  not be NFS on cluster A).
- `${LOCAL_SCRATCH}`: your own dir on a GPU host's local disk used by the pre-port defaults and by `sync_kit_nt.sh`'s
  default destination; `${LOCAL_TMP}`: your own local staging dir for `sync_kit*.sh`.
- `${HOME_REPO}`: an infera checkout holding commit 626535bab (the worktree where the packup was built);
  `${REF_REPO}`: a checkout of the GLM-5.2 decode bench reference repo the tool3 parity table was read against.
- `${SHARED_MODELS}`: the cluster's shared model store. `${MODEL_DIR}`: the DeepSeek-V4.1-Flash weights as mounted.
- `${LOGIN_HOST}`: the cluster A login host; `${REMOTE_SH}`: a wrapper that runs a command on it; `${NODE_EXEC}`: the
  scheduler's command that executes inside a held job (`<job>`).
- `${PROFILER_FORK_URL}`: a teammate's rocm-systems fork with the calibrated rocprofiler-sdk (branch
  `diag/rocm72-capture-node-map-v35` @ `ae7c95f4aa81330c1c5e05a5ee3ebc7977d8496b`); used by the sibling calibprof
  handoff, second-hand here.
- `${IMAGE}`: `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` (public), digest
  `sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d`; full component list in `items/env/environment.md`.
- Nodes: node A = the cluster A node of 2026-12-02 (8x MI355X, all tool3 / tool2 grid points and the reference e2e);
  node B = the cluster B host where the pre-port 0.5.23 tools were validated (`scripts/tool*_nt/PARITY_*.md`,
  `VALIDATION_tool3.md`). `<job>` = the scheduler job id.
- Node D (added 2026-12-06 in v4) = the cluster A node (8x MI355X) of the round-1 A/B/C (12-03, one scheduler job) and the
  overlay4 A/B (12-03, a later job); node E = the cluster A node (8x MI355X) of the r5 A/B + LOO (12-04). Both differ from
  node A.
- Node C (added 2026-12-06) = a cluster B node (8x MI355X) of 2026-12-05 that ran the round-3 A/B and LOO; shared
  storage `${NFS_ROOT_B}`, node-local `${NODE_SCRATCH}`, model copied from `${SHARED_MODELS}` to node-local disk.
  Host driver / firmware not captured.

## Watch out

- The hybrid-SWA allocator on 5d521f0d2a: `available_size` = min(full, swa) when the SWA pool is not a per-request ring;
  tool3's capacity check died with "KV capacity insufficient" (28160 SWA vs 67584 needed). Fix: use
  `allocator.full_available_size()`, allocate synthetic context one request at a time, release SWA peers with
  `allocator.free_swa` (PORTING 15). GPUs 0-3 sat idle ~30 min before this was noticed.
- Synthetic prefix + SWA: set each window sub-pool's evicted-seqlen cursor to the prefix length after the tail extend
  (`req.kv.set_evicted_seqlen` via `tree_cache.window_retention`), else `retire_window_rows` re-frees released SWA peers
  (swa.py:696 assert, PORTING 17).
- tool2's SWA requirement is one request's ISL on 5d521f0d2a (the old ISL x CONC check blocked CONC >= 64 at ISL 32k,
  PORTING 18); even so the MTP real-prefill bootstrap ran out of SWA at L 32k.
- Per-step sampling rows: call `Scheduler._set_sampling_step_state` before each forward, else
  `sampling_info.temperatures` is None in `dspark_accept_split.py:240` (PORTING 16).
- Removed CLI flags in 1.0: `--enable-dp-attention --dp-size N` -> `--attn-dp-size N`; `--disable-cuda-graph` ->
  `--disable-decode-cuda-graph` (PORTING 5-6). Args files split on whitespace: JSON without spaces (`--engram-config {"placement":"cpu"}`).
- `common/lib.sh` must not override `AITER_JIT_DIR` (a `/cache/aiter_jit` override forced a full aiter JIT rebuild).
- Every tool3 grid point is a profiled run (`is_performance_measurement: false`); step times come from the unprofiled
  iterations of the same run, not from a separate unprofiled run.
- MoE at small B disagrees between the tools: tool2 11.05 ms vs tool3 7.94 ms at B8 (balanced vs model routing on
  random ids); which matches served traffic at B <= 20 is not measured.
- Kernel variants depend on the graph bucket (above). The original `results/HOT_OPS.md` s3 sentence "BLOCK_M switches
  16 -> 32 between B16 and B24 and time jumps 1.5 -> 2.6 ms" contradicted the per-point kernel tables; the copy here is
  corrected in place (annotated) to: 32 -> 16 between B16 and B24 and back to 32 at B40; sparse-MLA ms/step at L128k
  1.47 (B16) -> 2.54 (B24), 2.65 (B32), 2.91 (B40), from `results/t3/t3g_b*_l128k/kernel_table.txt`.
- Cluster A specifics: `--pid=host` denied (`PIDHOST=0`); runtime dirs on `${NODE_SCRATCH}`, not NFS; never replace a
  script on NFS while it runs.
- Gap (headline metric generator lost): the script that produced `results/t3_grid_steptime.md` was not saved.
  `items/codes/regen/step_table.py` is a reconstruction from the stated rule. Run over the 17 shipped point dirs it
  reproduces 13 of 17 rows exactly; 4 rows differ by 0.01 ms: t3s4_b8_l8k p50/mean 18.08/18.08 vs 18.07/18.07,
  t3g_b32_l32k mean 32.96 vs 32.97, t3g_b8_l128k p50/mean 21.20/21.21 vs 21.19/21.20, t3p_b32_l128k mean 34.98 vs 34.99.
  The cause of these 0.01 ms differences is not identified (rounding or a slightly different exclusion are candidates,
  not checked). The calibration rows (B32 L128k 33.33, L300k 34.06, t3p 34.96, B40 L128k 37.19) reproduce exactly.
- Gap: `items/command` was assembled from the kit's steps and never run as one script; a cold run off the original
  node is unverified.
- Gap: not cold-reproducible off the original cluster. The reference e2e chain (`launch_nt1s_*` -> `go_ca_nightly.sh`)
  calls `s3_pd_2p1d4_8.sh` / `s3_pd_lib8.sh`, the GEM allocator dir `gem_main_r10` and an NFS Triton cache warm dir under
  `${NFS_ROOT}` that are not in this handoff; tool3 / tool2 themselves only need the files in `items/codes/`.
- Desensitized copies: every copied script and note here was edited on 2026-12-04 (paths -> the variables in
  Environment, host names -> node A / node B, cluster names -> cluster A / cluster B, scheduler login / exec ->
  `${LOGIN_HOST}` / `${REMOTE_SH}` / `${NODE_EXEC}`, job id -> `<job>`, a teammate's name and fork URL -> "a teammate" /
  `${PROFILER_FORK_URL}`, owner guards -> `${OWNER_TAG}`). They are therefore NOT byte-identical to commit 626535bab, and
  md5 / sha256 values quoted for copied scripts (e.g. `go_ca_nightly.sh` md5 878b710d in REPRODUCE.md) refer to the
  originals. Logic was not changed; `bash -n` passes on every script; the edited scripts were not re-run.
  Second pass (2026-12-06, v5): the cluster B nickname in the e2e launcher's file name and comments and in `results/PORTING.md`
  -> `cb` (`scripts/e2e/launch_cb_nt1s_prof_yihou.sh`, which calls the unshipped `go_cb_nightly.sh`; both originals carry the
  nickname instead of `cb`), and internal note paths in comments and notes -> a description of the note.
  Third pass (2026-12-06, v6): the cluster A nickname in the reference chain script's file name, comments and callers
  -> `ca` (`scripts/nfs_chain/go_ca_nightly.sh`; the original carries the nickname instead of `ca`; callers in
  `launch_nt1s*_yihou.sh`, REPRODUCE.md, ASSETS.md and patches/PATCHES.md updated), and the scheduler's job-id env var
  that this script passes to the unshipped `s3_pd_*` scripts -> `SCHED_JOB_ID`. This rename changes the interface: the
  original `s3_pd_*` scripts read the original variable name (see the copy of this script in commit 626535bab), so a
  run against them must use that name.
  The NFS / node directory `<...>_repro` that held the staged model is named after a teammate; it is written
  `ref_repro` / `dsv41_ref_repro` here, so those paths do not match the real directory name.
- Not rewritten (would break the artifact): `patches/*.diff` must apply to the originals at infera `02a3ff5f8` and keep
  the original literal `yihou-*` container guards, `owner` label value and `_yihou` identifiers; the reference log
  `results/e2e_v200mp/s3.log` keeps the original container names; the `_yihou` part of output / script file
  names (`*_yihou.json`, `steps_yihou.jsonl`, `profiling_yihou.py`, `launch_*_yihou.sh`), run tags and the branch
  `dev/yihou/dsv41` are as in commit 626535bab. Two shipped script file names are NOT the real names there (renamed for
  desensitization, see above): `scripts/e2e/launch_cb_nt1s_prof_yihou.sh` and `scripts/nfs_chain/go_ca_nightly.sh`; the
  other `launch_*_yihou.sh` names are unchanged.
  No git bundle is shipped and the patches carry no author lines. The public Docker Hub image tag is kept as `${IMAGE}`'s value.
- Porting tool3 to another host (node C, 2026-12-05; scripts and logs in `items/codes/r3_cluster_b_20261205/`):
  1. Pinned-image check on a containerd image store: the local `docker image inspect -f '{{.Id}}'` differs from the
     registry digest, and `create_container.sh` and the per-run `t3_check_container` (`lib_t3.sh`) both compare the
     container's image with `PINNED_DIGEST`. First runner start: STOP "image digest differs" (12:05:37Z). Fix used:
     check that `RepoDigests` contains the registry digest, then set `PINNED_DIGEST` to this host's local Id - in every
     runner that calls `run_decode.sh`, not only the one that creates the container: LOO attempt r3m (16:57:19Z, `ab_seq_v3.sh`
     run directly in the main A/B container) failed 9/9 items in 0 s with rc=2 "is not the pinned image"; the relaunch r3n
     37 s later in the same container ran 9/9 rc=0. Neither command line was saved; `r3n_loo_reconstructed.sh` is a
     labelled reconstruction (not re-run).
  2. Router top-k JIT dir: `build_topk_main.sh` sets `AITER_JIT_DIR` to its own dir, so `import aiter` tries to
     JIT-build `module_aiter_core` there and fails; seed that dir with the image's prebuilt aiter `jit/*.so` (140 files
     on node C). The runner's success marker (`SHIM_LOAD_OK` in the build log) still logged "topk build failed" twice
     (12:06:34Z unseeded, 12:09:00Z seeded) while the `.so` existed at the next start (build skipped), the GPU unit
     smoke loaded it ("topk main module loaded", "FAILS: none", `logs/smoke6_unit.log` lines 33-34) and every X run of
     the A/B has topk hits in its rank-0 per-process hit sample (320 / 560 / 640 at B8 / B32 / B40, last column of
     `ab_table_r3o.md`; a one-process sample, not a total). Judge by the unit smoke and the hit counts; note the runner
     drops topk from X when it believes the build failed, so check the arm name in the table.
  3. Hit-check file set: overlay6 writes per-process `kfov_state_<pid>.json` next to `kfov_<pid>.json`; the 12-04
     `check_hits.py` globs `kfov_*.json`, reads the state files, finds no `isolation` field and FAILs ("isolation {}",
     e.g. 33 of 38 files at B8, `logs/check_hits_hitsmoke.log`) although all 5 `kfov_<pid>.json` reports had isolation ok
     and every expected route key. The main A/B does not gate on it and ran; the LOO runner `r3_loo_cb.sh` does: its
     log `logs/r3l_loo_stopped.log` has three launches under the same tag ("waiting" lines at 12:11:49Z, 12:12:05Z,
     12:12:51Z; no PID logged) and two STOP lines. The 12:11:49Z STOP is in the same second as the first launch and came
     before the check ran, when the main runner's latest start (12:10:01Z) had logged no `STOP:` or `not clean` line; its
     cause is not identified from the logs. The 12:25:11Z STOP ("main hit smoke not clean; LOO not started") came 13 s after
     the main runner logged `check_hits B8/B32/B40 not clean` (12:24:58Z); the log does not say whether it belongs to the
     12:12:05Z or the 12:12:51Z launch, and the other of those two left no further line (no STOP, no "LOO start"); how it
     ended is not recorded in any shipped or packed source. No launch ran an item. Glob `kfov_[0-9]*.json`, and keep the
     checked file / key set in step with the overlay round
     (`kfov_arm_check.py` is the check used for r3n).

## Open directions

- Direct calibration at >= 2 more batch bins: run tool3 at B12 and B37/B40 with L matching the served context
  (~160k / ~195-250k) and compare with D-log bins of an unprofiled e2e run; add a same-node repeat pair for the noise floor.
  (Partly done 12-03..12-05 for the A/B use only: B32 arm-A repeat spreads 0.14-0.50 %, see Measurements over time; no new
  calibration against a D log was run.)
- Repeat the 1-rep A/B points (B8, B40) and the LOO for the other ops (mHC, smla, GEMM, MoE) with >= 3 rotated reps.
- Settle bin-S MoE cost (7.9-11.1 ms): a calibrated-profiler window at D running ~8-16, or the D-log expert-touch count.
- tool2 at long L: the MTP real-prefill bootstrap SWA shortfall at L 32k is unresolved.
- Exact wrapper commands for tool2 workset (`t2wsc*`), shape export (`t2x*`) and capture runs were not saved beyond
  `command.json` / node logs.

## Related

- `handoff:tool-inprocess-step-bench`, `handoff:tool-perop-microbench`, `handoff:decode-bench-tools-overview` (GLM-5.2 originals of the two families).
- Sibling handoff of this campaign: `dsv41-calibprof-c320-decode` (calibrated rocprofiler e2e profile v200c2).
- `pdx:sim-acceptance-waiver`, `pdx:decode-kv-capacity`, `pdx:decode-max-running-graph-bs`.

## Sources

Copied from part 1 "measure" of the packup at infera `626535bab` and then desensitized, so NOT byte-identical to that
commit (see the "Desensitized copies" bullet; edited files include `README.md`, `REPRODUCE.md`, `ASSETS.md`,
`results/PORTING.md`, `results/decode_op_shapes.md`, `results/HOT_OPS.md` and several scripts). Decimal numbers in the
copied notes listed next were compared with the commit: identical, except one sentence in `results/HOT_OPS.md` that is
corrected in the copy and marked inline "[Corrected 2026-12-04 ...]". Files: (`README.md`, `REPRODUCE.md`, `notes.md`,
`ASSETS.md`, `LARGE_FILES.md`, `results/PORTING.md`, `results/HOT_OPS.md`, `results/t3_grid_steptime.md`,
`results/t3_grid_families.md`, `results/t2_perop_l4k.md`, `results/e2e_v200mp/steptime_bins.txt`, per-point `results/t3/*`,
`results/t2/t2m4_l4k`); deltas above are arithmetic on those numbers (written 2026-12-04).
Added 2026-12-06: "Measurements over time" and the node C traps, from the packup files named in that table and the
round-3 runner tables / logs copied to `items/codes/r3_cluster_b_20261205/` (the B32 r5 delta is -5.69 % as computed in
`r5_summary.md`; the round-3 originals are in infera commit `44084a898`, `dsv41_decode_kf_20261202.packup_20261206/parts/16_*/`;
nodes per round from the packups' part READMEs). Revised 2026-12-06 (v4) after an adversarial review: op coverage per
row, node per row, all repeat spreads, the LOO-runner stops, the unsaved r3n command, and the copied smoke / hit logs.
Revised 2026-12-06 (v5) after a second review: version labels, r5 LOO run counts, the three r3l launches, the overlay4
smla-coverage source, cluster nickname and note paths in the part-1 copies, and the trimmed aiter tuned-file list in
`smoke6_unit.log`. Revised 2026-12-06 (v6) after a third review: the "Not rewritten" bullet (two renamed script files),
the "verbatim" wording of this section, and the cluster A nickname and scheduler env var name in the part-1 copies.
vN = the version of this handoff in the producer's handoff store, the same as META `source` and the
PR commit titles (v2 = first 12-06 update; v3 was an intermediate seal that was not published).
