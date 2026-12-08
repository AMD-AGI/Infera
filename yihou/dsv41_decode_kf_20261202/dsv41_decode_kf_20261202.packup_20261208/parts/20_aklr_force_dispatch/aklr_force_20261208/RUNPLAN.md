# RUNPLAN v2: AKLR forced-dispatch pass, 4 arms (force kit v2, 2026-12-08)

Supersedes v1 (RUNPLAN.v1.md, kit_force/, NFS force_20261208/, not run). Why v2 (reviewer, HIGH confound in v1 arm
"force"): the GEMM per-(N,K) preshuffle opt-out (AKLR merge 7cf8a017 = 648f7597 + 4db3492a) also moves every M that has
no GEMM workload (n5120_k8192 covers only m 130-156; gaps in n4608_k5120 and n1792_k5120; all M>240) from aiter's
preshuffled GEMM to plain unshuffled aiter, ~15% slower in the 12-08 bench. So "force" alone does not isolate "our kernels
served". v2 adds arm forces (smla-only force) with exactly ONE difference from arm on.

Goal (user 2026-12-08): c320 AKLR arms on the 0.5.23 image with FORCED dispatch of our smla (dsv4_sparse_decode@1.0) and
GEMM (mxfp8_linear@1.0) kernels, perf only (inaccurate smla workloads included), to measure how much of the D-step gap
(bin 21-40, aln6 vs alk12; packup 05 part 13 table 2a: 30.30 vs 28.17 ms) comes from AKLR's dispatch rules. No
no_workload Points added. One node runs four arms back to back, in this order: on, forces, force, overlay.

NFS: `/shared_nfs/yihou/aklr_node_20261204/force_20261208b/` (= `$FNFS`; new dir; v1's force_20261208/ untouched).
Staged 2026-12-08 ~09:50Z from /var/tmp/yihou/aklr_force_20261208/stage_v2_20261208-094807/force_20261208b by
`tar | ssh spur005 'tar -x'` (spur_remote.sh's probe ssh eats stdin: a 3 MB stream arrived with a different sha256);
on NFS `sha256sum -c SHA256SUMS` 93 files OK, SHA256SUMS sha256 c4d57646... equal to the local stage, measured_* sha OK.
Local source of truth: `yihou/dsv41_decode_kf_20261202/aklr_force_20261208/` (kit_force_v2/, measured_*/, tools/).

## Arms (run id 13; tags must be unused on NFS, force_pass.sh refuses otherwise)
| # | arm | tag | D engine AKLR tree | AKLR_MEASURED_DIR | other |
|---|---|---|---|---|---|
| 1 | on | aln13 | merge 648f7597 (= rid 6) | measured_rid6 (= rid-6 validate's schemas) | AKLR_DISABLE=0, AKLR_TRACE=all |
| 2 | forces | afs13 | merge 648f7597 (same checkout as on, no b2) | measured_merged | ONLY difference from on: the measured dir. Under #515 the GEMM route stays out_of_contract, so the GEMM edits in measured_merged have no effect; only smla changes |
| 3 | force | afo13 | merge 7cf8a017 = 648f7597 + 4db3492a (b2 opt-out) | measured_merged | smla + GEMM forced (v1 arm, unchanged) |
| 4 | overlay | alk13 | none | none | OVL_DIR=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx (alk12), after forge2's gate |

measured_merged = measured_rid6 with its 7 GEMM/smla files replaced by measured_force (AKLR_MEASURED_DIR takes ONE
directory, aklr/core/platform/env.py:113-116; per committed schema, registry.py:130-132 reads
`<measured_dir>/<repo path>` if that file exists, else the committed file). Edits: measured_force/EDITS.json, SUMMARY.json.

## Commands (run HERE, from this workspace; JOB = the granted crusoe job id; one crusoe node at a time)
```bash
K=/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/aklr_force_20261208/kit_force_v2
bash $K/launch.sh $JOB node_prep.sh              # image pulls + weights to node NVMe (+ stack record)
bash $K/launch.sh $JOB force_pass.sh $JOB 13     # may start at once: it waits for the image and $MODEL/.complete
# waiter (Bash run_in_background; no time limit):
#   exits 0 DONE / 1 FAIL / 2 pass died / 3 job ended / 4 STALL (no log growth for 25 min; STALL_MIN=<n> to change)
bash $K/wait_force.sh $JOB 13
bash $K/status.sh $JOB                           # ad-hoc snapshot
```
Steps subset: `bash $K/launch.sh $JOB force_pass.sh $JOB <rid> "prep arms table"` (no overlay), `GATE=0` skips the gate.
launch.sh copies `$FNFS/kit_force_v2` (not KIT_LATEST) to a node-local `kit_force_v2_run<stamp>` before running.
Stall watch: the waiter sums the bytes of the pass log, `$RES/pd/*.log`, `$RES/gate_force_r13/`, and the 4 arms' run dirs
(s3.log, p0/p1/d0 server.log, -c320/bench client.log); force_pass.sh prints a heartbeat every 10 min while it waits for
image / weights / a free node.

## Expected durations
- node_prep: image pulls (3 images; on a node without them: not measured here), weights copy 192-209 s on v3-158/v3-221
  (`parts/13_aklr_closing/results/nfs_results/results/*/prep/prep.log`).
- each arm: ~55 min incl. boot (54-56 min on v3-158: alf6 04:55->05:50Z, aln6 05:50->06:46Z, alm6 06:46->07:40Z, combined.log).
- overlay gate: 2.3 min (gate_idx5, 09:37:53->09:40:11Z).  Total after weights: about 3 h 45 min (4 x 55 min + gate),
  i.e. ~4 h with node_prep.

## Results
- node: `/mnt/m2m_nobackup/yihou/aklr_node/results_force_20261208b/` (`force_pass_r13.log`,
  `pd/all.r13.on-forces-force.md` (run_ab: AgentX table + D step bins + AKLR_TRACE per contract, arms on/forces/force),
  `pd/all.r13.overlay.md`, `pd/all.r13.4way.md` (THE summary, below), `pd/go_<tag>.log`, `gate_force_r13/`).
- NFS copy: `$FNFS/results/<host>/` (sync_results, cp -rup, never deletes).
- run dirs: `/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-{aln13,afs13,afo13,alk13}-2p1d4-stickyp2-mr1024-m085d084[-c320]`.

`pd/all.r13.4way.md` (also written on an arm failure, with the arms that finished):
1. AgentX table (compare.py) for on / forces / force / overlay.
2. D decode step by #running-req bin: 1-20, 21-40, 41-64 (+ larger bins), median/mean step ms and accept mean per bin;
   then accept mean per arm vs arm on, flag ACCEPT_DIFFERS if |diff| > 0.02 (the 7 c320 runs of 12-05 spread 3.504-3.514).
   Accept must match between arms (the forced inaccurate smla rows could change it).
3. Pass criteria for every AKLR arm (pd/pass_criteria.py on each arm's D server.log; distinct points per process):
   - count of `[aiter] mxscale bpreshuffle` lines, per (N,K), and the subset on our 5 (N,K)
     {(1792,5120), (32768,1280), (4608,5120), (5120,2304), (5120,8192)} (= 4db3492a's `_schema_shapes()`);
   - mxfp8_linear@1.0 served / fallback (reasons) from AKLR_TRACE ([aklr op]) + plugin target aiter_mxfp8_blockscaled_linear;
   - dsv4_sparse_decode@1.0 (smla) served / not_qualified / inaccurate / no_workload.
   Expected: forces = smla served 84 (aln6: 40 + 32 + 12), not_qualified 0, inaccurate 0, GEMM served 0, bpreshuffle
   counts equal to on; force = GEMM served > 0 and fewer bpreshuffle lines on our 5 (N,K) than on (smla 84 too).
   Caveat (read, not run): aln6's D log has 204 bpreshuffle lines, ALL N:1280 K:5120 (none on our 5 (N,K)); if arm on
   again logs none on our 5, "fewer than on" cannot be shown from this log and the summary prints INFO instead of PASS/FAIL.
   The arm-on reference values (aln6): smla 40 / 32 / 12 / 236 no_workload; mxfp8_linear 0 op lines, plugin out_of_contract 4.
What to read: bin 21-40 (and 1-20, 41-64) forces vs on = smla-only effect; force vs forces = GEMM forcing incl. the
b2 preshuffle confound; overlay = the Forge reference.

## Checks done before staging (CPU)
- `tools/dry_force_v2.sh <stage dir>` (sections A-F): chain_env on/forces/force (D docker run on vs forces differs ONLY in
  the measured mount after normalising per-tag names; P0/P1/router identical), real go_cru_aklr.sh three arms on real
  clones, force_pass.sh end to end with stubbed engines (order, tags, SRC/MDIR per arm, 4-way table, refuse on reused rid
  and on a used afs tag, arm failure still writes the table), wait_force.sh states incl. STALL exit 4 and growth reset,
  launch.sh command, pass_criteria.py / decode_steps_b20.py on synthetic and the real aln6 D log; `bash -n` all.
- v1 checks still apply to the unchanged parts: `pd/test_chain_env.sh` (arms off/on/native/overlay) ALL OK; AKLR (merge
  7cf8a017, CPU venv torch 2.15 cpu): b2 test file 12 passed; `aklr export check` rc 0; SMALL_POINTS no dups;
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
