# Calibrated rocprofiler fork on a live Muse TP4 server — 20-VERIFY-step window (historical node, 2026-11-13)

## Purpose

Show that the team-calibrated rocprofiler-sdk fork (github.com/jiejingzhangamd/rocm-systems,
`diag/rocm72-capture-node-map-v35` @ ae7c95f4aa) builds and runs on our serving stack (1106 image, ROCm 7.2.0,
MI355X gfx950), and use it to produce a per-rank, per-phase (VERIFY / DRAFT / EXTEND), per-kernel table of the
Muse base stack (1106 TP4/EP4 C40 + scratch-reclaim off + FOOWW) under AgentX load. Requested by the user on
2026-11-13 ("学习分析这个校准后的profiler，然后在muse模型上profile一下"). What "calibrated" means is in
`items/kit/STUDY.md` §1-3: graph-replay attribution + ROCm 7.2 workarounds + opt-in strict timestamps; it is
not a numeric clock factor.

## Tree position

- Tags: `sglang`, `muse`, `mi355x`, `rocm7.2`, `profiling`, `rocprofiler-sdk`, `calibrated-profiler`, `cuda-graph`, `kernel`, `agentx`, `layout:aggregated`, `aggregated`, `mix`.

## Propose reason

Graph-replayed kernels were hard to attribute using the existing server tools. Establish a live-window measurement with explicit rank, phase, dispatch and causality gates before using it to choose kernel work.

## How to run

Replay the retained closed-window tables and smoke result on CPU via `items/command`. The original capture used a one-GPU smoke, a four-rank server, a C40 AgentX replay and a manually opened 20-VERIFY-step window. The raw traces and the deployment harness are external historical artifacts.

## Result

- Smoke (GPU 7): mode window PASS (G1-G5; 0 causality violations of 170), mode capture PASS (capture-site
  resolution 0.875), team native HIP probes PASS (18/18 capture IDs; memcpy 30 dispatches), stock rocprofv3 rc 0.
- Server window, 4 TP ranks: ~797 ms each, 26,672 dispatches/rank, unattributed 0, outside-forward 1,602
  dispatches (~12 ms = 1.7% of VERIFY kernel time; unattributed 0 ms), causality violations 0; `summary.json` provisional = false.
- VERIFY (20 steps, bs median 20, 19-21), rank of pid 1227: GPU span 36.17 ms/step; summed kernel ms/step by
  bucket: moe_mxfp4 11.97, dense_gemm 7.20, attn_full 7.17, allreduce 4.64, moe_bf16 2.51, norm_rope_elem 1.70,
  attn_swa 1.24. DRAFT 2.25 ms/step. Top kernels: `_expert_a4` (120 calls, 11.67 ms), `muse_verify_fly`
  (62 calls, 7.84 ms), `muse_finalize_allreduce` 2.42 ms, `cross_device_reduce_2stage` 2.21 ms.
- Graph visibility: in the VERIFY window of pid 1227, 21,900 of 21,940 dispatches were launched by `hipGraphLaunch`
  (1,095 per step, 20/20 steps) and all of them carry a non-zero `graph_exec_id`; DRAFT 134 graph-replayed kernels
  per step. `DEBUG_CLR_GRAPH_PACKET_CAPTURE` was not set (not in the image env, the config or the launcher). The
  handbook's Kineto runs lost the live verify graph without that flag; why this tracer did not is not established.
- Files: `items/result/summary.json` (gates + per-rank numbers), `table.md`/`table.json` (all ranks, top kernels),
  `smoke/`, `steps/` (window + step labels per rank), `driver.log`, `traces.sha256` (traces stay on NFS).

## Environment

`items/env/environment.md` (node, job, image digest, ROCm 7.2.0, fork commit, binary sha256s, build log,
external artefact paths, secrets by name). Server log and 496 MB of traces are on
`historical-archive/artifact` (paths in environment.md).

## Watch out

- Not a profiler A/B: the torch-profiler reference column in `table.md` was bs 26 on another node (historical node);
  this window is bs ~20 on historical node. Bucket differences are not tool error until bs and node are matched.
- The trigger at `running >= 20` x3 did not hold reliably at C40; the window was opened by a manual
  `touch start_window` at running 23 (the script also fired 18 s later). Both are in `driver.log`.
- Strict-window timestamp checking (the fork's opt-in `ROCP_FATAL` mode) was NOT enabled; timestamps are the
  fork's default handling. Causality was checked after the fact (0 violations).
- `tp_rank` is `None` in the table (the hook did not read the rank); ranks are identified by pid only.
- Every Python process loads the hook and writes a small trace; only 4 steps files have a closed window.
  `calib_table.py` skips the others (that fix was needed once: TypeError on `w1 - w0`).
- Profiler overhead outside the window was not measured; never score a run with this env.
- Mode `capture` (capture-site attribution in the server) was not run here; only the probe shows it works
  (queued as calibprof-tp4-c40-v180p2).
- The kit was revised after the run (PR review dorado269/infera_knowledge#8): `prep_source.sh` resolves its root
  from its own directory; `step0_build.sh` keys extracted source and the build by the archive sha256;
  `step2_profile.sh` prints `driver exit rc=<n>` on every exit; `items/command` waits on that line with a
  deadline; `calib_table.py` records unattributed duration and `calib_summary.py` gates on durations and on the
  full rank set of the config. The run itself used the earlier scripts; table and summary were regenerated
  with the revised analysis from the same traces (sha256 unchanged), with identical numbers.

## Feed back

Window mode provided a reusable C40 VERIFY profile. The follow-up capture-mode run v180p3 resolved all observed capture sites after fixing finalize behavior. That evidence is archived in the separate capture packup and knowledge PR #9 (merged into branch `historical-archive/source-path` at commit 961cb6e, not into `main`). Profile the eventual higher-concurrency stack again because the binding phase can move.
