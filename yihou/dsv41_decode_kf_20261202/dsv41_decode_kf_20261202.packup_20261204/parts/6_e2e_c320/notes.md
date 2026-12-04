# Notes part 6: traps, wrong turns, caveats (what / why / how / context)

## N1. TRAP: overlay never activated in the D engine (k5x182) -- 'sglang' is a namespace package under cwd /sgl-workspace
- What: X1 k5x182 ran with ab_overlay5 mounted on D (zz_kfov5.pth loads /kfov5/sitecustomize.py in every python process),
  but no D scheduler rank activated it: no module_moe_topk_kfmain in /proc/<pid>/maps of the rank pids 30425-30428, no
  kfov report dir (team-polls 04:51Z). Its numbers equal a native run (tok/s/GPU -0.3%, step bins +0.5..+0.7% vs A).
- Why (root cause, mission.md ~05:58Z, forge2 first-hand on the node): the image's engine runs `python3 -m
  sglang.launch_server` with cwd /sgl-workspace, so sys.path[0]='' and find_spec("sglang") resolves to the repo root
  /sgl-workspace/sglang as a NAMESPACE package (loader None, no __init__.py executed). ab_overlay5's meta-path hook waited
  for the top-level `sglang` module load, which never happens through a loader -> `_activate()` never ran. Submodules
  still resolve via the editable finder, so sglang works normally. The offline tool3 runs used another cwd, so the overlay
  activated there; that is why the bug appeared only in serving. Per the same entry, sglang/__init__.py never runs in D
  in either arm.
- Evidence in this packup:
  - scripts/node_tools/n182_dbg3.log + results/dbg_activation/dbg_0541/ (dbg3, ab_overlay5p with state dumps, D-only):
    every process loads /kfov5/sitecustomize.py with normal sys.flags (not isolated, site enabled), the rank processes have
    8 site modules imported, but done=[] ready=[] patched=[] hits=[] (results/dbg_activation/kfov_hits_summary_dbg3_dbg4.md
    shows no row for dbg3 = no process with done or hits).
  - results/dbg_activation/probe_find_spec.py: the probe used (prints find_spec("sglang") loader/origin and whether
    importing sglang activates). Its OUTPUT was not found in any file (GAP); the conclusion is recorded only in mission.md.
  - Fix verified: dbg4 (ab_overlay5q, cwd /sgl-workspace like the e2e) -> 4 rank pids done=[1], 8 patched modules, all 6 op
    families hit (topk 1480-1520, gemm ~10.7k, mhc ~3.6k, moe 1920, smla 1824, idx_*). Then X2 k5q182 D dumps: same pattern.
- How to avoid: (1) never trust an overlay e2e without an in-serving activation proof (verify_kfov5.sh maps check during
  the run + kfov_state dumps); (2) activation hooks must not rely on the top-level package being loaded by a loader;
  ab_overlay5q activates on the first sglang.* submodule when sglang is a namespace package (patches/PATCHES.md).
- Context: cost one full e2e (k5x182, ~50 min of an 8-GPU node) plus dbg2 (failed: --engram-config JSON quotes lost when
  passing argv; fixed with NUL-separated argv, dbg_args.nul) and dbg3.

## N2. Hit counters are Python-call counts
- What: kfov hits count calls into the shim in Python. forge2 (team-polls 03:10Z): "hit counters count eager+capture
  calls, not graph replays". The k5q182 rank dumps show identical counts across the 4 ranks for most families (e.g.
  topk 11760, mhc_boundary 9324, moe_R* 240 each) at 06:57Z.
- Why it matters: a non-zero hit proves the overlay kernel was selected for that shape (and captured), not how often it
  replayed. Fallback counters (`*_orig_*`, e.g. smla_orig_untuned, smla_orig_swa_only, moe_orig_rows, topk_orig_e128 =
  128-expert MoE stays on the image kernel) show the shapes that stayed on the original kernels.

## N3. Step-time estimate, bins, and composition
- step_ms is derived from D "Decode batch" log lines (running x accept / gen_tput), not a kernel timer.
- The running-request distribution differs between arms (X2 running mean 23.8 vs A 25.4 per rank), so bin medians mix a
  within-bin composition shift. Not separated. Medians used; bin 1-20 means are outlier-dominated.
- accept len is SIMULATED (SGLANG_SIMULATE_ACC_LEN=3.51, match-expected) in all arms; TPOT is proportional to step time.

## N4. Serving gain > tool3 offline gain: cause unknown
- tool3 r5 (same overlay, L128k OSL256): -7.68% B8, -5.69% B32, -5.19% B40. Serving: -9.1% (1-20), -11.1% (21-40).
- Not explained by any file here. Measurements that would answer it: per-kernel D trace X2 vs A in serving (calibrated
  rocprofiler fork, KB task calibprof_server_profile), or tool3 at the serving context-length distribution.

## N5. Run hygiene facts from the round
- Same node (v3-182), same image, identical cmd.txt / router_cmd.txt / benchmark_command.txt across the three runs after tag
  substitution (checked at packup). cmd.txt does not record docker -v mounts.
- Errors: A 4 dropped (InvalidInferenceResultError), X1 1, X2 1; requests ok 14263 / 14207 / 14531.
- D GPUs idle ~1-2 min during AgentX warmup drain in every arm (team-polls 05:10Z): normal.
- GPU burn on idle GPUs 6,7 was used between runs to keep the node from idle release (user-approved 12-02); dbg_d4
  stops yihou-gpu-stress-* containers before starting.

## N6. AKLR 12-02 (A) caveats
- Version gate (all DSv4 routes pinned to 0.5.23) bypassed via the admit patch for 3 routes only; other routes are not
  portable to 1.0 (EP, KV layout V41, removed DSpark targets, no aiter.plugin). Details: results/aklr_e2e/PLAN.md s2.
- n633ab was requested to be stopped but had already completed; the watchdog's "stopped before any result" line was wrong
  (team-polls 13:18Z); copied result files are authoritative.
- Single runs, no spread; user closed the track (mission 12-02 ~10:10Z).
