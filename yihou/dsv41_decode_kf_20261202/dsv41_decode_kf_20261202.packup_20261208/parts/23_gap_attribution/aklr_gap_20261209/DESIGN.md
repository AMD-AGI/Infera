# DESIGN: per-kernel D profile to attribute the AKLR-on vs Forge-overlay D-step gap (2026-12-09)

Goal (user 2026-12-09): accuracy ignored, confirm quickly that smla is ~80% of the bin 21-40 D-step gap between AKLR-on
and the full Forge overlay, and attribute >= 90% of that gap to named components.
Starting point (part 20, `dsv41_decode_kf_20261202.packup_20261208/parts/20_aklr_force_dispatch/RESULT.md`; numbers in
`results_r13_r14/all.r13.4way.md:23-33`, `all.r14.overlay.md:19-22`): bin 21-40 median on 30.11 / forces 28.45 /
overlay 27.88 ms. Gap 2.23 ms, forced smla closes 1.66 ms (74%), 0.57 ms not attributed. Single runs.
Evidence marks: [F] read or run by me, [S] second-hand (another agent's file), [I] inference to be checked on the node.
Nothing in this file was run on a GPU. Status: design only.

## 0. Summary

- Method: the team-calibrated rocprofiler-sdk fork's json-tool in **window mode** inside the D engine (the "calibprof"
  kit of part 1_measure), the same method that produced the v200c2 per-kernel table of this D config on 2026-12-02.
  It records every kernel dispatched by graph replays. SGLang's own `--enable-profile-cuda-graph` profiles the graph
  **capture**, not replays, so it is not used. Fallback: SGLang `/start_profile` (torch profiler, GPU activity only).
- Arms on ONE crusoe node, in order: [prep: SDK build + 1-GPU smoke] -> **on** -> **forces** -> **overlay** ->
  optional **forces_p256**. Each arm = the part-20 arm unchanged + one profile window of 40 VERIFY steps per D rank,
  opened when every D rank has 22-34 running requests, finalized after the scored bench ends. ~4 h for 3 arms,
  ~5 h with forces_p256.
- Analyzer: kernel -> op family (kernel_table.py rules + AKLR/Forge names) -> component; DSPARK iteration
  = VERIFY t0 to next VERIFY t0 per rank, VERIFY bs 21-40 only, bs-matched across arms; per-component us/iteration
  table for on, forces, overlay and their diffs, with residual lines (wall vs GPU, overlap, unmapped, bs mismatch).
- forces_p256 is feasible without a kernel change (the smla kernel takes the compressed page size from the tensor
  shape), but needs a new schema file in a local commit and copied (not measured) qualification numbers; accuracy at
  256 is unverified. Recommended only if the overlay profile shows that the 256-pool calls run a different kernel in
  overlay than in forces (the profile answers this directly).

## 1. (a) Profiling method and evidence it sees kernels inside graph replay on this image

### 1.1 What SGLang 0.5.23 (297e54f) offers [F, source /var/tmp/yihou/aklr_pr/mhc/sglang_0523]

| facility | what it does | code |
|---|---|---|
| `--enable-profile-cuda-graph` | torch profiler around graph **capture** (and per-bs capture traces with `SGLANG_GRAPH_BATCH_CAPTURE`); nothing at replay | `arg_groups/fields/exec_.py:675-678` ("Enable profiling of cuda graph capture"); `model_executor/runner/decode_cuda_graph_runner.py:1272-1315` (profile context wraps `_capture_one_stream`, `_post_process_after_profile` after capture); `model_executor/runner_backend/full_cuda_graph_backend.py:146-166` (profiler.step() over capture warmups) |
| `/start_profile` (HTTP, D port 6200) | torch.profiler on every scheduler rank; `num_steps` auto-stop; `profile_by_stage` + `SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS` waits for a decode batch of >= N requests; activities CPU/GPU/MEM/RPD; output `SGLANG_TORCH_PROFILER_DIR` (default /tmp) | `entrypoints/http_server.py:1221-1229`; `managers/io_struct.py:2374-2400` (ProfileReq fields); `managers/scheduler_components/profiler_manager.py:131-171` (num_steps), `:238-266` (torch.profiler.profile with `ProfilerActivity.CUDA`), `:413-447` (by-stage decode min bs, :431); `environ.py:456-471` |
| `SGLANG_PROFILE_V2` | alternative profile manager | `environ.py:458`, `profiler_manager.py:105` (not examined further) |

Graph replay itself is one launch from Python, so a per-kernel view inside the replay must come from the GPU-side
activity record (rocprofiler dispatch records), not from SGLang code. Neither SGLang path adds anything for replays.

### 1.2 Chosen: calibprof json-tool, window mode (part 1_measure `scripts/calibprof`)

How it works [F, `parts/1_measure/scripts/calibprof/hook_pth/calib_site.py`]:
- Fork rocprofiler-sdk (jiejingzhangamd/rocm-systems `diag/rocm72-capture-node-map-v35`, SDK 1.5.0) json-tool
  injected by `ROCP_TOOL_LIBRARIES` (`hook_pth/calib_env.json`), records `KERNEL_DISPATCH_BUFFERED` + `HIP_API_BUFFERED`
  + `CODE_OBJECT`. Kernel dispatch records come from the HSA queue, so graph-replayed kernels are recorded individually
  (STUDY.md 2.3: "Stock SDK only had per-dispatch kernel names; replays carry no capture context"; the fork adds
  graph_exec_id / capture ids) [S, team PR #14887 validation: 6,270/6,270 graph dispatches resolved on SGLang TP4
  DSv4.1, image `rocm/sgl-dev:v0.5.23-rocm10-mi35x-20261101`].
- Tracing is paused from process start through graph capture (`json_tool_pause_until_graph`, calib_site.py:83-86,
  re-paused every 2 s while state "pre", :219-223); `touch /tmp/calib/start_window` arms it (:224-228); the next
  `ModelRunner.forward` opens it (`json_tool_start`, :145-151); each forward is recorded with t0/t1 (CLOCK_BOOTTIME),
  stage (VERIFY = `TARGET_VERIFY`, DRAFT = `is_draft_worker`) and `batch_size` (:155-166); after CALIB_STEPS VERIFY
  forwards it syncs and stops (:167-169, close_window :110-126) and writes `steps-<pid>.json`; `touch finalize` makes
  the idle worker write `trace-<pid>.json` (:236-243).
- Boot through a `.pth` file in site-packages (`hook_pth/calib_boot.py`), because the scheduler ranks may not inherit
  docker `-e` env; gated by `/tmp/calib/ENABLE` that exists only in D's /tmp.

Evidence it captures kernels inside graph replay on a DSv4.1 D engine [F, `parts/1_measure/results/calib_v200c2/`]:
- `summary.json`: 4 ranks, 20 VERIFY steps each, unattributed 0, causality violations 0, missing symbol 0, worst
  unassigned fraction 1.7%, provisional false.
- `table.md`: rank 31326 window 776 ms, 34,238 dispatches; VERIFY 20 steps bs 37, GPU span 33.54 ms/step, kernel sum
  33.67 ms/step, with per-kernel rows (MoE `mfma_moe1_*`, `_sparse_mla_*`, NCCL, aiter all-gather, mHC ...).
  `d0_decode_batch_lines.log` shows `cuda graph: True` for these decode batches, i.e. the kernels came from replays.
- HOT_OPS.md section 0: VERIFY 33.5 + DRAFT 2.7 = 36.2 ms GPU vs D-log step 37.3 ms at running ~37: the kernel sum
  reproduces the logged step time to ~1 ms, so the window sees the whole step, not one opaque launch.

What differs on the AKLR image and must be checked on the node (prep step P1/P2 below) [I]:
- v200c2 ran on `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` (ROCm 10.0.0, image rocprofiler-sdk 1.3.5,
  `results/calib_v200c2/build.log` lines 1-8). The AKLR arms run `lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45e...`
  (`kit_force_v2/env.sh:7`). Same "rocm10" tag family; ROCm version and the TheRock wheel layout
  (`_rocm_sdk_core/lib`, `_rocm_sdk_devel/lib` used for the SDK bind mounts, `calibprof/node/env.sh:11-16`) are not
  verified for this image. Verified: it has `/opt/venv/lib/python3.12/site-packages` (overlay6 `mounts.txt` mounts
  `zz_kfov6_0523.pth` there [F, ssh spur005 cat]). `ModelRunner.forward(self, forward_batch, ...)` exists at
  `model_executor/model_runner.py:1813` and `ForwardMode.TARGET_VERIFY` at `forward_batch_info.py:210` [F], so the hook's
  patch point and labels hold.
- Therefore: rebuild the SDK inside the 0.5.23 image (in_container_build.sh prints the image facts first) and run the
  existing 1-GPU torch-graph smoke (`smoke/probe_torch_graph.py` + `validate_probe.py`, gating checks G*) in that image
  before the first arm. The NFS build `/shared_nfs/yihou/dsv41_kf_20261120/calib-build` (11-20, vLLM era) is not reused.
- Stock `rocprofv3` is not an option on these ROCm 10 torch images: `import torch` under it aborts
  (`Option 'spirv-expand-step' registered more than once`) [S, AKLR KB profile.md:27-31, E1 at :102; Forge reports
  `round3_refs/.../dsv41_sparse_mla_decode/.../report.md:41-42`: only the core-stack rocprofv3 works].

### 1.3 Fallback: SGLang torch profiler

If the build or smoke fails: D env `SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS=22`, `SGLANG_TORCH_PROFILER_DIR=/tmp/tprof`,
then at the same trigger `curl -s -X POST localhost:6200/start_profile -H 'Content-Type: application/json' -d
'{"num_steps":40,"activities":["GPU"],"with_stack":false,"record_shapes":false,"profile_by_stage":true}'`.
Kineto traces of CUDA-graph replays did show per-kernel GPU time on the nightly ROCm 10 image [S: tool3 per-kernel
tables `results/t3/*`; Forge reports "torch.profiler (Kineto) kernel traces of CUDA-graph replays"]; not verified on
the 0.5.23 image, so the fallback also needs the 1-GPU probe (`tool3_nt/scripts/graph_visibility_probe.py --mode graph`,
expects >= 3 distinct kernels). Weaker than calib: the trace export runs in the scheduler while the bench is live
(stall risk; Muse: windows of 50+ steps hung [S, STUDY.md 5b]) and it has no per-forward bs labels, so bin matching
falls back to the coarser `Decode batch` lines.

## 2. (b) Arms, order and time for ONE crusoe node

Kit = copy of `aklr_force_20261208/kit_force_v2` (copy-on-write, new name `kit_gap`), rid 15, new NFS dir
`/shared_nfs/yihou/aklr_node_20261204/gap_20261209/` staged with `tar -c ... | ssh spur005 'tar -x -C ...'` and
sha256 checked on both ends. The calibprof files are copied into it as `kit_gap/calib/` (hook v2, see 2.3).

| # | arm | tag | D | difference to part 20 | profile |
|---|---|---|---|---|---|
| P0 | prep | - | - | force_pass `prep` (bundle clone of merge 648f7597, measured dirs), image pull, model copy | - |
| P1 | SDK build | - | CPU container `yihou-dsv41-gap-calib-build` (0.5.23 image) | new | prints image facts (ROCm version, SDK .so paths, torch) |
| P2 | smoke | - | 1 GPU, 0.5.23 image | new | torch-graph probe must PASS (G* checks) |
| 1 | on | gn15 | merge 648f7597, measured_rid6, AKLR_DISABLE=0 | = aln13 | window |
| 2 | forces | gs15 | same checkout, measured_merged | = afs13 | window |
| 3 | overlay | gk15 | no AKLR, Forge overlay `overlay6_0523_idx2` (race fix; first GPU run) after forge2's gate | = alk14 except idx2 | window |
| 4 (opt) | forces_p256 | gp15 | forces + p256 schema commit + measured entry | new | window |

Arm `force` (afo13, GEMM opt-out) is dropped: it added nothing (+0.24 ms vs forces, RESULT.md). Same order as part 20
for comparability. If overlay idx2 dies at startup, rerun arm 3 with `overlay6_0523_idx` (alk14 passed with it).

Time estimate:
- Arms took ~55 min each in part 20 (afs13 window 11:42, afo13 12:34, alk14 13:33 in `all.r13.4way.md`/`all.r14`).
- Profile cost per arm: window ~1.5 s of tracing inside the 1200 s scored phase (40 VERIFY + 40 DRAFT forwards at
  ~30 ms); the json-tool finalize after the bench (D idle) writes ~4 x 150 MB JSON (v200c2: 4 x 76 MB for 20 steps,
  `traces.sha256`) - not timed in v200c2, budget 5 min; per-arm analysis in a throwaway container ~5 min (can overlap
  the next arm, CPU). Overlay gate as in part 20 (~10 min).
- Prep: SDK build duration was not recorded in v200c2 (`build.log` has no timing); budget 40 min, CPU-only, run while
  the model copies; smoke 10 min (GPU 7, before arm 1).
- Total: ~4 h for prep + 3 arms; ~5 h with forces_p256. Machine request is not part of this task.

### 2.1 Window trigger and finalize (per arm, background waiter `calib_window.sh`)
- Trigger: poll `localhost:6200/metrics` `sglang:num_running_reqs{...}` every 10 s (as `step2_profile_pd.sh:running_min`);
  fire when the scored phase has run >= 5 min (client.log `[realtime MM:SS profiling]`) and every D rank is in 22-34 for
  3 polls in a row; after 12 min of scored time without that, relax to every rank in 21-40. Part 20: running mean per
  rank 22.6-23.4 and 2,762-3,044 of ~4,400 log lines in bin 21-40 (`all.r13.4way.md:23-33`), so the band is common.
- One window per process (hook design); CALIB_STEPS=40 (v200c2 used 20; 40 doubles the samples, ~1.5 s), 
  CALIB_MAX_WINDOW_S=30.
- Finalize: a copy of `s3_pd_2p1d4_8k.sh` (`s3_pd_2p1d4_8g.sh`) runs `PD_BEFORE_STOP` between the last `pd_point` and
  `pd_stop` (`s3_pd_2p1d4_8k.sh:27-28`); it touches `finalize`, waits <= 10 min for `finalized-<pid>` of every window
  pid, records sizes + sha256, then the chain stops the engines as before. D's /tmp is the host dir
  `$LBASE/d0/tmp` (`s3_pd_lib8k.sh:150-152,168`), so ENABLE/start_window/finalize are host-side touches.
- The window seconds are excluded from the arm's decode_steps bins in the analyzer (reported both ways); the scored
  AgentX numbers are kept but flagged "profiled".

### 2.2 Chain changes (copy-on-write, all in kit_gap)
- `chain_env_gap.sh` (copy of chain_env.sh): when CALIB=1, append to `DRO` (D read-only mounts) the SDK build at
  /calib/build, `calib/hook_pth` at /calib/hook_pth, the boot file as
  `/opt/venv/lib/python3.12/site-packages/zzz_calib_boot.pth` (sorts after `zz_kfov6_0523.pth`, so the overlay's
  sys.path/env setup runs first), and the fork `librocprofiler-sdk.so.1.5.0` over the image's SDK .so in the lib dirs
  that P1 reports (v200: both wheel lib dirs, `step2_profile_pd.sh:31`); add `LD_LIBRARY_PATH=/calib/build/lib:<image
  lib dir>` to D env; create `$LBASE/d0/tmp/calib/ENABLE` before D starts. Applies to all arms (overlay too).
- `go_cru_gap.sh`, `run_ab_gap.sh` (tags gn/gs/gk/gp + rid), `gap_pass.sh` (= force_pass.sh steps `prep calib_build
  calib_smoke arms overlay p256 table`, preflight refuses used tags/dirs), `wait_gap.sh` (= wait_force.sh with the new
  tags and marker GAP_PASS_DONE/FAIL, stall exit kept).
- Traces stay node-local (`$LOC/results_gap_20261209/calib/<tag>/`); only tables, steps json, calib logs and sha256
  go to NFS (env.sh rule "small files only").

### 2.3 Hook v2 (copy of calibprof/hook_pth)
- `calib_boot.py`: additionally require `/proc/self/cmdline` to contain `sglang` or `multiprocessing` so the AKLR
  install step's python/pip processes in D (`chain_env.sh` DPRE) do not load the tool. v200 had no AKLR install step.
- Nothing else changes (labels, window logic, outputs).

### 2.4 forces_p256 feasibility (no kernel change) [F unless marked]
- D calls the smla contract with two scenarios per row: `..._extra_page_size128_n_extra_indices512` and
  `..._extra_page_size256_n_extra_indices512` (aln6 server.log, pid 30771: 40 points each; the 256 one is
  `no_workload` at every row). Only the inv_rope variant has a 256 scenario.
- Kernel: `kernel.py::run` passes `extra_cache.shape[1]` as `extra_block` (`kernel.py:316`) into
  `EXTRA_BLOCK_SIZE` (constexpr, `_launch_config` `kernel.py:196-197`; `sparse_mla.py:3025`). Page size is a
  compile-time specialization from the tensor shape, not hard-coded 128. Whether indexing is correct at 256 is not
  verified (accuracy ignored per the user).
- Contract: the schema axis `extra_page_size` is `const 128` and part of the name
  (`9312457ff07117de.json`). `AKLR_MEASURED_DIR` only replaces committed files (`aklr/core/contract/registry.py:126-132`),
  so a 256 schema must be committed in the checkout: a local commit on a copy of the 648f7597 checkout (no push)
  adding the copied schema with `extra_page_size` 256 and the new name, plus its measured copy with every workload
  `accuracy passed / speedup >= 1.05` (the `build_measured_force.py` rule). File hash name, `schema_errors` and the
  served set are checked on CPU with AKLR's own code (`ContractRegistry.parse_schema` + `schema_errors`;
  `tools/sim_dispatch.py` on the aln6 points must show the 256 rows 180/192/240 and 6-168 served). The numbers in it are
  copied from 128, not measured.
- Recommendation: build and dry-check it before the node (CPU, ~1-2 h), but run arm 4 only if the profiles of
  forces and overlay show a sparse-attention difference attributable to the 256-pool calls (forces: aiter
  `sparse_decode` kernels at ~half the smla calls; overlay: Forge kernel for both).

## 3. (c) Analyzer design (`kit_gap/analysis/gap_attrib.py`, stdlib; reuses calib_trace.py loader)

Inputs per arm: `trace-<pid>.json` + `steps-<pid>.json` (4 window pids), D `server.log` (`Decode batch` lines),
`client.log` (scored window), `aklr_arm.txt`; overlay `kfov` report (which Forge ops served).

1. Kernel -> family: ordered regex rules of `measure_scripts/kernel_table.py` DEFAULT_RULES (lines 19-38, written
   against 5d521f0d2a kernel names), extended for names first seen on the 0.5.23 arms: AKLR smla `_sparse_mla*`,
   `_sparse_mla_reduce`, `_inverse_rope` -> sparse_attention; aiter `sparse_decode_fwd` kernels -> sparse_attention;
   AKLR/Forge mHC (`hc_boundary`, `mhc_*`) -> mhc_norm; Forge/aiter-main router topk -> moe_router_topk; indexer page8 /
   reindex kernels -> indexer_*; AKLR MoE kernels -> moe_experts. The run prints every kernel's family; any kernel in
   `other` above 1% of iteration time stops the table (rules must be extended first).
2. Family -> component (the user's candidate list): smla (sparse_attention, split by kernel name into served-Forge/
   AKLR and aiter-fallback, which separates the 128 and 256 pools when only one is served), mhc (mhc_norm), router_topk,
   indexer (logits_q + topk_select), moe (experts + act_quant inside MoE), gemm (fp8 dense + wo_a + bf16), collective,
   elementwise/copy/sampling, kv_write, engram, other.
3. Step attribution (calib_table.py rule): dispatch -> correlation id -> launching HIP call CPU time -> enclosing
   forward. Iteration k on a rank = [VERIFY_k.t0, VERIFY_{k+1}.t0): its DRAFT forward(s) + VERIFY + eager kernels
   between forwards ("outside-forward", kept as its own row: AKLR eager dispatch, accept/commit, DSpark folds).
4. Bin and match: keep iterations whose VERIFY bs (per-forward `batch_size`, the per-rank #running) is 21-40.
   Matched comparison uses only bs values present in all three arms (per-bs mean per component, then averaged with
   common weights); report mean bs per arm and a flag if the arms' mean bs differs by > 3. Cross-check the bs against
   the `Decode batch, #running-req` lines of the same rank and seconds (format `metrics_reporter.py:963`).
5. Per arm, per component: us/iteration (rank mean, and max rank). Columns: on, forces, overlay, [p256];
   diffs on-overlay, on-forces, forces-overlay; share of the measured gap.
6. Gap lines at the bottom:
   - KPI gap: bin 21-40 median D step on - overlay from `decode_steps_b20.py` (this pass, window seconds excluded).
   - Wall gap in the window: iteration wall on - overlay (VERIFY t0 to t0).
   - GPU gap: sum of component diffs (kernel time).
   - Residual 1 = wall gap - GPU gap (host gaps / launch / eager CPU, incl. AKLR dispatch overhead).
   - Residual 2 = KPI gap - wall gap (window bs vs whole-bin distribution, run-to-run noise).
   - Overlap check: GPU span vs kernel sum per iteration (multi-stream overlap double counts).
   - Noise floor: diff of kernels with identical names and identical code in all arms (NCCL, aiter all-gather,
     sampling) - their arm-to-arm spread bounds what a single run can resolve.
   - Collectives: shown separately; collective time includes waiting for the slowest rank, so a compute change on
     one rank can appear as collective time on others. Attribution is reported with and without the collective row.
7. Pass criterion of the question: "smla share" = (on - forces) sparse_attention diff / GPU gap and / KPI gap;
   "attributed" = sum of named component diffs / KPI gap >= 0.90. Both computed, nothing is concluded beyond them.
8. Self-test on synthetic json-tool documents (extend `calibprof/analysis/selftest.py`), run on this host before
   staging; the v200c2 `table.json` is used to check the family mapping of known names.

## 4. Open risks (to check, not assumed)
- 0.5.23 image ROCm layout differs from the nightly (SDK bind-mount paths): P1 prints it; adjust chain_env_gap before
  arm 1.
- json-tool overhead on step time inside the window: not measured; iteration wall inside the window vs the arm's
  bin median shows it.
- idx2 overlay never ran on a GPU (RESULT.md); fallback idx.
- One window per arm and single runs: the noise-floor line decides whether a component diff below it is reportable.
