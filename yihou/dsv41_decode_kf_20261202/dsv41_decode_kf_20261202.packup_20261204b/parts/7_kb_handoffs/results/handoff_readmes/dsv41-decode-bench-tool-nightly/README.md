# DSv4.1-Flash decode bench tools (tool3 whole-step, tool2 per-op) ported to SGLang 1.0 nightly 5d521f0d2a, MI355X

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
-> `go_cru_nightly.sh` -> `s3_pd_2p1d4_8.sh` / `s3_pd_lib8.sh`; D step per running bin from the D log with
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

## Environment

Variables used in this handoff (defined once here; the original values are internal and are not reproduced):

- `${OWNER_TAG}` (default `yihou` in every script, override it): your own name tag. Prefix of every container
  (`${OWNER_TAG}-inproc-*`, `${OWNER_TAG}-dsv41-*`), value of the docker label `owner`, and the string the kit's path
  guard (`common/lib.sh kit_yihou_path`, `sync_kit*.sh`) requires in `WORK_DIR`, `CACHE_DIR` and the kit destination.
- `${NFS_ROOT}`: your own dir on cluster A's shared NFS (launch chain, run dirs, overlays, kit staging, packup backup).
  `${NFS_ROOT_B}`: the same on cluster B (only `scripts/e2e/launch_oai_nt1s_prof_yihou.sh`).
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
- Gap: not cold-reproducible off the original cluster. The reference e2e chain (`launch_nt1s_*` -> `go_cru_nightly.sh`)
  calls `s3_pd_2p1d4_8.sh` / `s3_pd_lib8.sh`, the GEM allocator dir `gem_main_r10` and an NFS Triton cache warm dir under
  `${NFS_ROOT}` that are not in this handoff; tool3 / tool2 themselves only need the files in `items/codes/`.
- Desensitized copies: every copied script and note here was edited on 2026-12-04 (paths -> the variables in
  Environment, host names -> node A / node B, cluster names -> cluster A / cluster B, scheduler login / exec ->
  `${LOGIN_HOST}` / `${REMOTE_SH}` / `${NODE_EXEC}`, job id -> `<job>`, a teammate's name and fork URL -> "a teammate" /
  `${PROFILER_FORK_URL}`, owner guards -> `${OWNER_TAG}`). They are therefore NOT byte-identical to commit 626535bab, and
  md5 / sha256 values quoted for copied scripts (e.g. `go_cru_nightly.sh` md5 878b710d in REPRODUCE.md) refer to the
  originals. Logic was not changed; `bash -n` passes on every script; the edited scripts were not re-run.
  The NFS / node directory `<...>_repro` that held the staged model is named after a teammate; it is written
  `ref_repro` / `dsv41_ref_repro` here, so those paths do not match the real directory name.
- Not rewritten (would break the artifact): `patches/*.diff` must apply to the originals at infera `02a3ff5f8` and keep
  the original literal `yihou-*` container guards, `owner` label value and `_yihou` identifiers; the reference log
  `results/e2e_v200mp/s3.log` keeps the original container names; output / script file names (`*_yihou.json`,
  `steps_yihou.jsonl`, `profiling_yihou.py`, `launch_*_yihou.sh`), run tags and the branch `dev/yihou/dsv41` are the real
  names in commit 626535bab; the env var name `SPUR_JOB_ID` in `go_cru_nightly.sh` is what the unshipped launcher reads.
  No git bundle is shipped and the patches carry no author lines. The public Docker Hub image tag is kept as `${IMAGE}`'s value.

## Open directions

- Direct calibration at >= 2 more batch bins: run tool3 at B12 and B37/B40 with L matching the served context
  (~160k / ~195-250k) and compare with D-log bins of an unprofiled e2e run; add a same-node repeat pair for the noise floor.
- Settle bin-S MoE cost (7.9-11.1 ms): a calibrated-profiler window at D running ~8-16, or the D-log expert-touch count.
- tool2 at long L: the MTP real-prefill bootstrap SWA shortfall at L 32k is unresolved.
- Exact wrapper commands for tool2 workset (`t2wsc*`), shape export (`t2x*`) and capture runs were not saved beyond
  `command.json` / node logs.

## Related

- `handoff:tool-inprocess-step-bench`, `handoff:tool-perop-microbench`, `handoff:decode-bench-tools-overview` (GLM-5.2 originals of the two families).
- Sibling handoff of this campaign: `dsv41-calibprof-c320-decode` (calibrated rocprofiler e2e profile v200c2).
- `pdx:sim-acceptance-waiver`, `pdx:decode-kv-capacity`, `pdx:decode-max-running-graph-bs`.

## Sources

Copied verbatim from part 1 "measure" of the packup at infera `626535bab` (`README.md`, `REPRODUCE.md`, `notes.md`,
`ASSETS.md`, `LARGE_FILES.md`, `results/PORTING.md`, `results/HOT_OPS.md`, `results/t3_grid_steptime.md`,
`results/t3_grid_families.md`, `results/t2_perop_l4k.md`, `results/e2e_v200mp/steptime_bins.txt`, per-point `results/t3/*`,
`results/t2/t2m4_l4k`); deltas above are arithmetic on those numbers (written 2026-12-04).
