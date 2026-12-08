# Part 20: AKLR forced-dispatch e2e pass (c320, 0.5.23 image, 4 arms) — IN PROGRESS

**Status at pack time (2026-12-08 ~10:30Z): IN PROGRESS.** Pass rid 13 runs on crusoe `crsuse2-m2m-v3-027` (pool request
r-1208175347-7a1e, job 395795, granted 10:07:37Z; `/home/yihou/machine-pool/grants/r-1208175347-7a1e.json`), launched
10:16Z. At the snapshot (10:26:00Z) arm 1 `aln13` had just started (`results/nfs_snapshot_20261208/crsuse2-m2m-v3-027/force_pass_r13.log`
last line "run_ab: all arm=on tag=aln13" at 10:16:25Z). No result numbers exist yet. How to refresh: `STATUS.md`.
This packup did not touch the job, its containers or the node.
Paths `kit_force*/`, `tools/`, `measured_*`, `RUNPLAN*.md`, `sim_dispatch.out.json` below are under `aklr_force_20261208/`.

## Goal (user 2026-12-08, `aklr_force_20261208/RUNPLAN.md` l.9-12)
c320 AgentX AKLR arms on the 0.5.23 image with FORCED dispatch of our smla (`dsv4_sparse_decode@1.0`) and GEMM
(`mxfp8_linear@1.0`) kernels, perf only (inaccurate smla workloads included), to measure how much of the D-step gap
between AKLR-on and the full Forge overlay comes from AKLR's dispatch rules: bin 21-40 D step median aln6 30.30 ms vs
alk12 28.17 ms (packup_20261205 part 13 table 2a, as quoted in RUNPLAN.md l.11). No `no_workload` Points added
(user: "no_workload later only if needed", `mission.md` 07:39:45Z line).

## How dispatch is forced (no AKLR code change for smla; knobs: top-level README "AKLR dispatch rules")
- `AKLR_MEASURED_DIR` takes one directory whose files replace the committed schema files of the same repo path
  (`aklr/core/contract/registry.py` l.130-132 at AKLR 648f7597/7cf8a017). `measured_merged` = `measured_rid6` (the rid-6
  validate output) with its 7 GEMM/smla files replaced by `measured_force`.
- `measured_force` (`aklr_force_20261208/tools/build_measured_force.py`, `measured_force/EDITS.json`, `SUMMARY.json`):
  mxfp8_linear 5 files / 118 workloads, 112 already qualifying, 6 not_qualified edited to speedup 1.05;
  dsv4_sparse_decode 2 files / 42 workloads, 25 qualifying, 11 not_qualified + 6 inaccurate edited (accuracy failed ->
  passed, speedup -> 1.05). 23 edits; only accuracy/speedup lines change.
- CPU dispatch simulation (`tools/sim_dispatch.py`, real `DispatchTable.from_schemas`, min_speedup 1.05;
  `sim_dispatch.out.json`): keys served measured_rid6 -> measured_merged: mxfp8_linear 112 -> 118, dsv4_sparse_decode
  25 -> 42.
- GEMM additionally needs the b2 opt-out (part 19): the route returns `out_of_contract` for a preshuffled weight and
  #515 preshuffles every aiter-route weight, so aln6 served 0 GEMM calls although 112 keys were in the table (RUNPLAN.md
  "GEMM" bullet). AKLR merge `7cf8a017` = `648f7597` (rid 6: AKLR main 13fecdce + 5 PR heads) + `4db3492a` (b2).

## Reviewer HIGH finding and the plan change (v1 -> v2)
v1 (`RUNPLAN.v1.md`, `kit_force/`, NFS `force_20261208/`, never run) had 3 arms on / force / overlay. Reviewer (prep
workflow wf_6634dbcb-86c, `mission.md` 09:10:42Z line; RUNPLAN.md l.3-7): **the b2 per-(N,K) opt-out also moves every M
of those 5 (N,K) that has no GEMM workload (n5120_k8192 covers only M 130-156; gaps in n4608_k5120 and n1792_k5120; all
M > 240) from aiter's preshuffled GEMM to plain unshuffled aiter**, which part 18 measured ~15% slower
(aiter_plain/aiter_ps 0.851). So arm "force" alone does not isolate "our kernels served". v2 adds arm `forces`
(smla-only force) that differs from `on` in exactly one thing, the measured dir.

| # | arm | tag | D AKLR tree | AKLR_MEASURED_DIR | reads as |
|---|---|---|---|---|---|
| 1 | on | aln13 | 648f7597 (rid 6) | measured_rid6 | control (= aln6 config) |
| 2 | forces | afs13 | 648f7597 | measured_merged | forces - on = smla forcing only (GEMM stays out_of_contract) |
| 3 | force | afo13 | 7cf8a017 (+ b2) | measured_merged | force - forces = GEMM forcing incl. the b2 preshuffle confound |
| 4 | overlay | alk13 | none | none | Forge reference (alk12 config, `OVL_DIR=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx`) |
Source: RUNPLAN.md "Arms" table; order in `kit_force_v2/force_pass.sh` l.70 and l.92/l.105. All arms: AKLR_DISABLE=0,
AKLR_TRACE=all, AKLR_SGLANG_PLUGIN=1, AKLR_AITER_PLUGIN=1 (`kit_force_v2/pd/chain_env.sh` l.12, l.23); AKLR_MIN_SPEEDUP
not set (default 1.05).

**Accept length is simulated:** D runs `SGLANG_SIMULATE_ACC_LEN=3.51 SGLANG_SIMULATE_ACC_METHOD=match-expected
SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token` (`kit_force_v2/pd/s3_pd_lib8k.sh` l.112-113). The summary flags
ACCEPT_DIFFERS if an arm's accept mean differs from arm on by > 0.02 (RUNPLAN.md "Results" item 2).

## Pass criteria (RUNPLAN.md "Results" item 3; `kit_force_v2/pd/pass_criteria.py`)
Expected: forces = smla served 84 (aln6: 40 + 32 + 12), not_qualified 0, inaccurate 0, GEMM served 0, bpreshuffle counts
equal to on; force = GEMM served > 0 and fewer bpreshuffle lines on our 5 (N,K) than on. Caveat in RUNPLAN: aln6's D log
has 204 bpreshuffle lines, all N:1280 K:5120, none on our 5 (N,K); if `on` again logs none there, the summary prints
INFO instead of PASS/FAIL for that check.

## CPU checks before staging
`tools/dry_force_v2.sh` -> `tools/dry_force_v2.last.log` ends "ALL OK" (sandbox
`/var/tmp/yihou/aklr_force_20261208/dry_out/v2_20261208-094808`); v1 `tools/dry_force.last.log` "ALL OK". Further checks
listed in RUNPLAN.md "Checks done before staging" (b2 test 12 passed; plugin tests 46 passed 54 skipped; aklr export
check rc 0) — taken from RUNPLAN, logs not re-read for this packup.

## Files
| path | what |
|---|---|
| `aklr_force_20261208/` | copy of `yihou/dsv41_decode_kf_20261202/aklr_force_20261208/` (141 files): `RUNPLAN.md` (v2, read this first), `RUNPLAN.v1.md`, `kit_force_v2/` (the kit that runs), `kit_force/` (v1), `measured_{rid6,force,merged}/` + `.sha256` (verified at pack time), `tools/`, `sim_dispatch.out.json`, `src/aklr_force_20261208.heads` (branch heads of the AKLR bundle) |
| `results/nfs_snapshot_20261208/` | read-only snapshot at 10:26:00Z of `/shared_nfs/yihou/aklr_node_20261204/force_20261208b/results/crsuse2-m2m-v3-027/` (11 small files, sha256 list `snapshot_remote.sha256.txt` verified 11/11; `prep/sglang_serve_help.txt` 392,823 bytes not copied) |
| `STATUS.md` | how to refresh this part when the pass ends (copy only) |

NFS stages (reference only, not copied): `/shared_nfs/yihou/aklr_node_20261204/force_20261208/` (v1, never run) and
`/shared_nfs/yihou/aklr_node_20261204/force_20261208b/` (v2, running; `SHA256SUMS` 93 files per RUNPLAN.md l.14-17).
AKLR bundle with all heads: `/var/tmp/yihou/aklr_force_20261208/aklr_force_20261208.bundle` (dev host; heads in
`aklr_force_20261208/src/aklr_force_20261208.heads`).
