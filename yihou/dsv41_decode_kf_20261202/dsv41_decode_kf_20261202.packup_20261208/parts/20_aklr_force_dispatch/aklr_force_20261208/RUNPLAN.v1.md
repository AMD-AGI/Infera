# RUNPLAN: AKLR forced-dispatch arm (force kit, 2026-12-08)

Goal (user 2026-12-08): one c320 AKLR-on arm on the 0.5.23 image with FORCED dispatch of our GEMM (mxfp8_linear@1.0)
and smla (dsv4_sparse_decode@1.0) kernels, perf only (inaccurate smla workloads included), to measure how much of the
1.50 ms D-step gap (bin 21-40, aln6 vs alk12, the task's figure; see note) comes from AKLR's dispatch rules. No
no_workload Points added. One node runs three arms back to back: on (control), force, overlay (alk12 config).
Note: packup 05 part 13 table 2a gives D step median bin 21-40 aln6 30.30 ms / alk12 28.17 ms (difference 2.13 ms); the
source of the 1.50 ms figure was not checked here.

NFS: `/shared_nfs/yihou/aklr_node_20261204/force_20261208/` (= `$FNFS`; new dir; nothing else on NFS was modified).
Local source of truth: `yihou/dsv41_decode_kf_20261202/aklr_force_20261208/` (kit_force/, measured_*/, tools/).

## Arms (run id 13; tags must be unused on NFS, force_pass.sh refuses otherwise)
| arm | tag | D engine AKLR tree | AKLR_MEASURED_DIR | other |
|---|---|---|---|---|
| on | aln13 | merge 648f7597 (= rid 6) | measured_rid6 (= rid-6 validate's schemas, sha256 equal to NFS v3-158 copy) | AKLR_DISABLE=0, AKLR_TRACE=all |
| force | afo13 | merge 7cf8a017 = 648f7597 + 4db3492a (forge2 b2 per-shape preshuffle opt-out, local) | measured_merged | identical to on otherwise (dry run A checks the D docker run) |
| overlay | alk13 | none | none | OVL_DIR=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx (alk12), after forge2's gate |

measured_merged = measured_rid6 with its 7 GEMM/smla files replaced by measured_force (AKLR_MEASURED_DIR takes ONE
directory, aklr/core/platform/env.py:113-116; per committed schema, registry.py:130-132 reads
`<measured_dir>/<repo path>` if that file exists, else the committed file). Edits: measured_force/EDITS.json, SUMMARY.json.

## Commands (run HERE, from this workspace; JOB = the granted crusoe job id; one crusoe node at a time)
```bash
K=/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/aklr_force_20261208/kit_force
bash $K/launch.sh $JOB node_prep.sh              # image pulls + weights to node NVMe (+ stack record)
bash $K/launch.sh $JOB force_pass.sh $JOB 13     # may start at once: it waits for the image and $MODEL/.complete
# waiter (Bash run_in_background; no time limit; exits 0 DONE / 1 FAIL / 2 pass died / 3 job ended):
bash $K/wait_force.sh $JOB 13
bash $K/status.sh $JOB                           # ad-hoc snapshot
```
Steps subset: `bash $K/launch.sh $JOB force_pass.sh $JOB <rid> "prep arms"` (no overlay), `GATE=0` skips the overlay gate.
launch.sh copies `$FNFS/kit_force` (not KIT_LATEST) to a node-local `kit_force_run<stamp>` before running.

## Expected durations
- node_prep: image pulls (3 images; on a node without them: not measured here), weights copy 192-209 s on v3-158/v3-221
  (`parts/13_aklr_closing/results/nfs_results/results/*/prep/prep.log`).
- each arm: 54-56 min incl. boot on v3-158 (alf6 04:55->05:50Z, aln6 05:50->06:46Z, alm6 06:46->07:40Z, combined.log);
  the task's estimate was ~45 min/arm.
- overlay gate: 2.3 min (gate_idx5, 09:37:53->09:40:11Z).  Total after weights: about 2 h 55 min.

## Results
- node: `/mnt/m2m_nobackup/yihou/aklr_node/results_force_20261208/` (`force_pass_r13.log`, `pd/all.r13.on-force.md`
  = AgentX table + D step bins + AKLR_TRACE served/fallback per contract for on and force (as all.r6.off-on.md),
  `pd/all.r13.overlay.md`, `pd/all.r13.3way.md`, `pd/go_<tag>.log`, `gate_force_r13/`).
- NFS copy: `$FNFS/results/<host>/` (sync_results, cp -rup, never deletes).
- run dirs: `/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-{aln13,afo13,alk13}-2p1d4-stickyp2-mr1024-m085d084[-c320]`.
What to read: D step median bin 21-40 force vs on vs overlay; trace rows `dsv4_sparse_decode@1.0` (aln6: 40 served /
32 not_qualified / 12 inaccurate / 236 no_workload) and `mxfp8_linear@1.0` (aln6: 0 / 0); D server.log count of
"mxscale bpreshuffle ... N:1280, K:5120" lines (aln6: 204) and of "mxfp8_linear".

## Checks done before staging (CPU)
- `tools/dry_force.sh <stage dir>`: chain_env on vs force, real go_cru_aklr.sh both arms on real clones, force_pass.sh
  end to end with stubbed engines (+ refuse on reused rid), wait_force.sh states, launch.sh command; `bash -n` all.
- `pd/test_chain_env.sh` (base harness, arms off/on/native/overlay): ALL OK.
- AKLR (merge 7cf8a017, CPU venv torch 2.15 cpu): b2 test file 12 passed; `aklr export check` rc 0; SMALL_POINTS no dups;
  tests/plugins/sglang/{test_hook.py, models/test_routes.py, speculative/test_dsv41_glue.py} 46 passed 54 skipped.

## measured_force and the CPU dispatch simulation (inputs to this arm)
- `tools/build_measured_force.py` (AKLR's own parse_schema / schema_text / schema_errors; all 7 files re-load clean):
  mxfp8_linear@1.0: 5 files, 118 workloads, 112 already qualifying, 6 edited not_qualified (speedup 0.905-1.028 -> 1.05);
  dsv4_sparse_decode@1.0: 2 files, 42 workloads, 25 already qualifying, 11 edited not_qualified, 6 edited inaccurate
  (failed -> passed, speedup -> 1.05). 23 edits, `measured_force/EDITS.json`; only accuracy/speedup lines change.
- `tools/sim_dispatch.py` (real DispatchTable.from_schemas, min_speedup 1.05, placeholder runnables, target gfx950/MI355X;
  toolchain `requires` and the device probe not reproduced): keys served before (measured_rid6) -> after (measured_merged):
  mxfp8_linear 112 -> 118 (6 not_qualified -> 0); dsv4_sparse_decode 25 -> 42 (11 not_qualified + 6 inaccurate -> 0).
  `sim_dispatch.out.json`.
- aln6's trace (D server.log in packup 05 run_dirs/s16-aln6-*): the 32 not_qualified + 12 inaccurate smla points are 11
  distinct points x 4 DP ranks, all in the inv_rope schema, n_tokens {6,12,18,24,30,36,42,60} (not_qualified) and
  {180,192,240} (inaccurate) = exactly the 11 inv_rope workloads edited. The 236 no_workload points stay unserved.
- GEMM: the table already held 112 served keys in rid 6; aln6 served 0 because the route returns out_of_contract for a
  preshuffled weight (mxfp8_linear/api.py `weight_preshuffled`), which #515 turns on for every aiter-route weight. The
  opt-out (4db3492a) answers sglang's `aiter_preshuffle_supported(n, k)` False for the 5 schema (n, k) while the contract
  is enabled; sglang 0.5.23 fp8_hip.py:58-63 imports that function at call time, so the module-level route applies.
