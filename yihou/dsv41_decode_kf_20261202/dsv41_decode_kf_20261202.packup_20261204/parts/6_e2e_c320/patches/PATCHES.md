# Patches of part 6 (what / why / how / context)

## launch_nt1s_to_kfov5.diff, go_cru_nightly_to_kfov5.diff, s3_pd_lib8_to_kfov5.diff (+ s3_pd_2p1d4_8 -> _kfov5: source line only)
- What: the native-nightly c320 control chain (base packup scripts/nightly: launch_nt1s_yihou.sh -> go_cru_nightly.sh ->
  s3_pd_2p1d4_8.sh -> s3_pd_lib8.sh) forked to *_kfov5 with exactly two functional changes: (1) model from SGL_MODEL
  (node-local copy, 48-safetensors check) instead of stage_model.sh; (2) PD_D_VOLS: extra read-only bind mounts on the
  DECODE container only.
- Why: user first principle 12-02: overlays on D only; A and X must otherwise be the v226nq control (same flags/env/router/client).
- How: launch_kfov5_e2e.sh <job> <tag> X|A sets PD_D_VOLS for X (empty for A). Resulting engine cmd.txt, router_cmd.txt and
  benchmark_command.txt are byte-identical across k5a182/k5x182/k5q182 after tag substitution (checked at packup).
  Note: cmd.txt does not record docker -v mounts, so the arm difference is not visible in the run dir; the D kfov/ dump dir
  (present only in k5q182) is the run-dir evidence.
- Context: base chain = /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_sglang_pd_20261127/dsv41_sglang_pd_20261127.packup_20261201
  (REPRODUCE Part C3), copies in scripts/nightly_base/.

## launch_kfov5_to_5q.diff
- What: X2 launcher = X1 launcher with kit_t3/ab_overlay5 -> kit_t3/ab_overlay5q. Nothing else.

## ab_overlay5_to_5q_sitecustomize.diff
- What: (a) ab_overlay5p: daemon thread dumping kfov_state_<pid>.json every KFOV_DUMP_S (default 60 s) (activation state,
  patched modules, hits, argv, sys.flags, KFOV_* env). (b) ab_overlay5q: when `sglang` is already in sys.modules as a
  namespace package (`__file__ is None`), the meta-path finder wraps the loader of the first `sglang.*` submodule and calls
  `_activate()` before that submodule executes; the Loader wrapper forwards unknown attributes to the inner loader (runpy
  calls get_code() on it for `-m sglang.launch_server`).
- Why: X1 (k5x182) ran with the overlay mounted but never activated in the D ranks (notes.md N1). Root cause found on the
  node: cwd /sgl-workspace + sys.path[0]='' makes `sglang` resolve to the repo root /sgl-workspace/sglang as a namespace
  package (loader None), so ab_overlay5's top-level `sglang` hook never fired.
- How: full file scripts/overlay5q/sitecustomize.py (the only file that differs from ab_overlay5; the X2 kit was
  ab_overlay5 with this sitecustomize.py, per dbg_d4_kfov5q.sh which checks kit_t3/ab_overlay5q/root_r2/... exists).
- Context: verified by dbg4 (D-only, cwd /sgl-workspace): all 6 ops hit (results/dbg_activation/kfov_hits_summary_dbg3_dbg4.md),
  then by the X2 e2e D dumps (results/k5q182_kfov_hits_summary.md).

## aklr_admit_targets.patch (12-02 AKLR e2e)
- What: AKLR 7ce3f94 hook.py: env AKLR_SGLANG_ADMIT_TARGETS=<comma targets> admits named routes on any sglang version.
- Why: every DSv4 SGLang route in AKLR is pinned to sglang 0.5.23; the image reports 1.0.0.dev20261201.
- How: applied to the AKLR clone, wheel rebuilt (aklr-0.1.dev0+g7ce3f94.yihou), pip-installed in each engine container
  before launch_server (s3_pd_lib8a PD_PRE). Context: results/aklr_e2e/PLAN.md section 3.
