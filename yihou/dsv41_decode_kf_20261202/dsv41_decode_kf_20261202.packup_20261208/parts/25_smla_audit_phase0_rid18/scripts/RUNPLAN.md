# RUNPLAN v3b (2026-12-10): AKLR-on vs Forge overlay idx2 / idx4 / idx3, D only, c320, interleaved, K profile windows

The v3 plan for rid 15 is kept below the line. The v3b kit is `kit_force_v3b/`. Its NFS dir is
`/shared_nfs/yihou/aklr_node_20261204/gap_20261209b/`. The bundle and measured dirs in that dir are unchanged copies.
Nothing in v3b has run on a GPU. Every check listed here ran on CPU on this workstation.

## 12-10 02:15Z state (supersedes the defaults below where they differ)
- **Staged kit for rid 17:** `/shared_nfs/yihou/aklr_node_20261204/gap_20261210d/` (env.sh FNFS = gap_20261210d).
  gap_20261210c is an identical earlier stage and is unused.
- **Run order:** `ORDER=repeat` (default) runs A B C D A B C D. `ORDER=mirror` runs ABCD-DCBA. `GAP_SEQ="a b c a"` gives
  an explicit sequence.
- **Phase 0 (P0):** `bash $K/launch.sh <job> p0/p0_run.sh`.
  - Runs the overlay smla kernels eagerly at n=180/192/240 on GPUs 0-3, on the schema's >2 GiB pool plus the
    small-pool variant.
  - `p0/override_idx2|idx4/sparse_mla.py` are the NFS overlay files rewritten by `p0/to_aklr_override.py`. They are
    byte-identical to forge2's c00_orig / c02_exact64; this was checked with cmp on 12-10.
  - idx3 = the idx2 kernel with MX off (mxqk mode mx_off).
  - gap_pass waits for p0_run.sh and for the `yihou-dsv41-aklr-p0-*` containers.
- **New in the staged kit:**
  - arm `onfix` plumbing (ONFIX_SRC + ONFIX_MDIR; tag gm);
  - post-arm overlay smla sha256 + Triton cache scan (`calib/triton_smla.md`);
  - ALL raw traces to NFS (`<run>/calib/traces/`, TRACE_SYNC=1);
  - the GAP_PASS_DONE marker is written before the last sync.
- **Offline tools in tools/, newer than the staged kit:**
  - `step_by_graphbs.py`: D step by the max-over-DP graph-bs key.
  - `gap_attrib.py --match graphmax`: matching on the DPA graph key, plus a per-call table for smla / moe /
    router_topk / indexer / mhc / gemm. It reads `<run>/calib` with `traces/`.
  - Run them on the NFS run dirs after the pass, e.g.:
```bash
T=/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/aklr_gap_20261209/tools; N=/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs
r() { echo "$N/s16-$1-2p1d4-stickyp2-mr1024-m085d084"; }
python3 -I $T/step_by_graphbs.py --arm on=$(r gn17),$(r gn17b) --arm ovl2=$(r k217),$(r k217b) --arm ovl4=$(r k417),$(r k417b) --arm ovl3=$(r k317),$(r k317b) --out /var/tmp/yihou/<dir>/graphbs.r17
python3 -I $T/gap_attrib.py --match graphmax --bs 21-40 --arm on=$(r gn17)/calib,$(r gn17b)/calib --run on=$(r gn17),$(r gn17b) \
  --arm ovl4=$(r k417)/calib,$(r k417b)/calib --run ovl4=$(r k417),$(r k417b) ... --out /var/tmp/yihou/<dir>/gap.r17.graph
```
  - Run them on spur005 or against an ssh-streamed copy. Traces are about 0.5-2 GB per run; not measured.
- **Final-spec items (E1-E4), state:**
  - E1:
    - arms ovl2 / ovl4 / ovl3: yes.
    - onfix (AKLR-on with b5edcc4d9): NOT built. The mxfix tgz is a different tree base (1002 files differ from the
      648f7597 tree), so it needs a merge checkout and a measured dir with the mxfix schemas (ca6f2449/3cc8e8e3).
    - D step by graph-bs key: offline tool.
    - Per-call MoE / smla / topk: offline gap_attrib.
  - E2:
    - sha256 of the node-local overlay smla files: yes, per overlay arm.
    - Kernel hash / LDS / v_mfma_scale count: yes, from the Triton cache scan per arm and in P0.
    - cfg.MX_QK: P0 (mx_on / mx_off modes).
    - fmt.EXACT: not read directly.
    - The startup eager SQNR in D on the live pool is NOT done. P0 measures the same kernels eagerly on AKLR's >2 GiB
      draw instead.
  - E3:
    - Per-layer expert counts per arm and window: yes (MOE_REC; mode stat, summed over passes).
    - Split into MX vs non-MX steps, and target vs draft MoE: NOT done. The stat dump has no per-pass batch size; whether
      draft-model MoE layers land in the same layer rows is not known.
  - E4: needs onfix, so NOT done.
    - With the current arms, gap_attrib --match graphmax gives on vs ovl4 at a matched graph key with 3 windows x 2
      rounds per arm.

## Questions this pass answers (team lead, 12-10; scope = D TPOT only)
1. Is each overlay op active, per row?
   - Profiler: the per-kernel rows of `gap.r<rid>.md` list the kernel names and constexpr suffixes per arm. A '-' marks
     a kernel absent in that arm.
   - The overlay's own hit counters (`kfov_hits.py`).
   - The kfov files were already written to NFS in rid 15, under `<run dir>/d0/kfov/`. `kfov_state_<pid>.json` is
     rewritten every 60 s; for gk15 the last write was at 17:30:45.
   - It is not established whether these Python-side counters count CUDA-graph replays or only capture/eager calls.
2. Does broken MX_QK change downstream cost?
   - MoE expert load per arm, from the SGLang expert distribution recorder. It runs on D only, in mode stat, started
     right before every profile window and stopped + dumped right after it.
   - `moe_load.py` reports per-layer imbalance (max/mean), the EP4 max-rank share, and the L1 distance of the routing
     distribution to arm `on`.
   - A post-bench text sample per arm (`<run>/calib/text_sample.jsonl`, 4 prompts, temperature 0). The pre-bench
     `aklr_chat*.json` from aklr_check.sh stay as before.
3. Per-component cost per arm, with SE/CI across ranks × windows × rounds (`gap_attrib.py`).

## Arms (GAP_ARMS, default `on ovl2 ovl4 ovl3`), ROUNDS=2 (default), interleaved ABCD-DCBA
| arm | tag (round 1 / 2) | D engine |
|---|---|---|
| on | gn<rid> / gn<rid>b | merge 648f7597 + measured_rid6, AKLR_DISABLE=0 (= aln13 / gn15) |
| ovl2 | k2<rid> / k2<rid>b | Forge `overlay6_0523_idx2`, no AKLR (= gk15). Broken MX_QK per the 12-09 micro bench |
| ovl4 | k4<rid> / k4<rid>b | Forge `overlay6_0523_idx4`, no AKLR (= alk16 dir). Fixed MX_QK |
| ovl3 | k3<rid> / k3<rid>b | Forge `overlay6_0523_idx3`, no AKLR. F1, MX off |

- idx2 vs idx4 differ in two lines of `ab_overlay6/root/src/dsv41_sparse_mla_decode/.../sparse_mla.py`: line 739
  (`USE_BUFFER_LOAD or cfg.MX_QK.value`) and line 2091 (`and not fmt.EXACT`). This is a diff read on NFS on 12-10.
- On the item-6 review ("keep overlay6_0523_idx2: it matches part-20's overlay kernels, idx2 differs from idx only by
  the JIT temp-file write helper"):
  - kept as arm ovl2;
  - the idx-vs-idx2 claim was not re-checked by me;
  - the part-20 set is still available as `GAP_ARMS="on forces overlay"`.
- Every arm run: CALIB=1 (GAP_WINDOWS windows), MOE_REC=1, TEXT_SAMPLE=1. P0/P1/router are unchanged (dry A).
- An overlay arm whose gate (forge2's smoke, GPU 0) fails is dropped and the pass ends PARTIAL. A failed arm run is
  recorded, the pass goes on, and it ends PARTIAL.

## Commands (run HERE; JOB = the granted crusoe job id; rid 17 or higher, because tags gn15/gs15/gk15 are used)
```bash
K=/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/aklr_gap_20261209/kit_force_v3b
bash $K/launch.sh $JOB node_prep.sh                  # fresh node only: image pulls + weights to NVMe
bash $K/launch.sh $JOB gap_pass.sh $JOB 17           # may start at once: waits for the image, builds the profiler
#   (CPU; skipped when a verified build exists), waits for the weights and for other kit passes, then runs everything
# waiter (Bash run_in_background; exits 0 DONE / 1 FAIL / 2 pass died / 3 job ended / 4 STALL / 5 PARTIAL / 6 unreachable):
ON_END='python3 ~/.claude/skills/machine-pool/scripts/pool.py release <request-id>' bash $K/wait_gap.sh $JOB 17
```
- Variants:
  - `ROUNDS=1` (no interleave).
  - `GAP_ARMS="on ovl4"`.
  - `GAP_WINDOWS=2x60`.
  - `MOE_REC=0`, `TEXT_SAMPLE=0`, `GATE=0`.
  - `BURN=0` (no idle guard).
  - `GAP_PAIRS=on:ovl4,ovl2:ovl4`.
  - `GAP_KPI_REF=on=30.11,ovl4=30.14`.
- `OVL_DIR_ovl2/3/4=<dir>`: other overlay dirs.
- CPU-only build next to a running pass: `bash $K/launch.sh $JOB calib_build_only.sh`. It writes the markers
  CALIB_BUILD_OK / CALIB_BUILD_FAIL to `results_gap_20261209/calib_build_only.log`.
- `ON_END` runs on this workstation once, on any terminal exit, and gets the exit code as `$1`. It is the self-release
  hook: gap_pass itself does not release the node.

## Expected duration (from rid 15 on v3-117, s3.log init..done)
| part | estimate | source |
|---|---|---|
| arm `on` | 58.5 min (31 min boot + warmup to the scored phase, 20 min scored, stop) | gn15 14:43:44-15:42:11 |
| overlay arm | 49.7 min | gk15 16:43:08-17:32:47 |
| finalize | 10 s for 1 window. 3 windows give about 3x the trace size; not measured | gn15 calib/FINALIZE.txt |
| gates | 2.3 min each, 3 overlay arms | gate_gap_r15 16:40:12-16:42:30 |
| build | 238 s on a fresh node (skipped if the build verifies) | v3-117 calib_build_only |
| table | gap_attrib over 8 runs x 4 ranks x 3 windows: not measured. r15 (3 x 4 x 1 window) took 11 s | gap.r15.json 17:32:59 |
- Default (4 arms x 2 rounds): 2 x 58.5 + 6 x 49.7 = 415 min of arms, plus about 15 min of gates, smoke, table and
  checks. **About 7 h 10 min after node_prep.**
- ROUNDS=1: about 3 h 45 min.
- No idle gap: one run_ab per arm, back to back. Burn on GPUs 6,7 runs during the build, the waits, the smoke and the
  gates.
- After the marker, ON_END releases the node.

## Results (node `$RES` = /mnt/m2m_nobackup/yihou/aklr_node/results_gap_20261209, synced to $FNFS/results/<host>)
- `gap_pass_r<rid>.log`. The marker now comes BEFORE the last sync. In rid 15 the NFS copy lacked GAP_PASS_DONE
  because sync_results ran first.
- `pd/all.r<rid>.gap.md`: AgentX table over all arm runs, D step bins + accept, calib/moe lines, and
  `windows=[...] failed=[...] dropped=[...]`.
- `pd/gap.r<rid>.md/.json`: per-kernel attribution with:
  - a Statistics section (SE, 95% CI);
  - KPI median AND mean;
  - reference rows and KPI_SHIFT;
  - the 'other' gates.
- `pd/moe.r<rid>.md/.json` (MoE load) and `pd/kfov.r<rid>.md/.json` (overlay hits).
- Run dirs `<runs>/s16-<tag>-...`:
  - `calib/` (steps, logs, window_wall.txt with moe_rec_<k> HTTP codes, expert/*.pt, text_sample.jsonl);
  - `d0/kfov/` (overlay counters, already on NFS).

## Review items (12-09) and what changed in v3b
1. **CPU-only build.**
   - `calib_build_only.sh` (no GPU, no other container).
   - gap_pass skips the build if `verified()`: BUILD_OK, SOURCE_SHA256, SDK_SO_REAL, FORK_SO, and the fork .so exists.
   - calib_build.sh holds a flock.
   - FORK_SO is now written by the build container as a host path; v3-117 failed on the root-owned file.
   - The build also moved before the wait for other kit passes.
2. **Idle guard.**
   - `burn_node.sh`: a copy of the gpu-burn skill's stress_host.py ("local") on GPUs 6,7, hard-coded.
   - It runs from "node free" through smoke and gates. It is stopped before any engine: SIGTERM to each recorded
     container's main PID, then verified, with docker stop of the exact name as fallback.
   - If stop fails, the pass ends with FAIL and no engine starts. The EXIT trap also stops it.
   - The smoke moved to GPU 0.
3. **Statistics.**
   - Windows: GAP_WINDOWS 3x40, spaced ≥ 180 s. Hook v3b pauses tracing between windows, using the same pause call
     as before window 1, so code objects stay traced.
   - The smoke has a multiwin probe (3 windows, replays during the paused gaps must be absent). If it fails, the
     windows become 1x120.
   - gap_attrib reports per-component diff ± SE and a Welch 95% CI over units = (round, rank, window). With 1 window
     per rank it falls back to 3 contiguous pseudo-blocks, which are flagged as autocorrelated.
   - KPI gap as median and as mean.
   - Reference rows: part-20 on 30.11 / forces 28.45 / overlay 27.88, plus ovl4 30.14 (alk16). KPI_SHIFT is flagged
     when |window-excluded median - ref| > 0.3 ms.
4. **Markers.**
   - GAP_PASS_DONE / GAP_PASS_PARTIAL carry windows per arm run, failed, dropped and gap_attrib_rc.
   - wait_gap.sh exits 5 on PARTIAL and 6 after UNREACH_MAX (15) unreachable polls, even while squeue says RUNNING.
   - It also takes the ON_END hook.
5. **Mapping.**
   - p0v2_kernel / p1_count_kernel / p23_kernel / p0_scatter_kernel map to moe.
   - `_eplb_map_record_hist_kernel` maps to a new component, recorder.
   - Aggregate gate: if all 'other' kernels together exceed 2% of the mean iteration wall, exit 3 (`--other-agg-gate`).
6. **Overlay.** idx2 is kept (arm ovl2); see the Arms section.
7. **Tests.**
   - `tools/test_gap_attrib.py`, 48 checks: T1-T4 as v3, plus T5 multi-window/SE/CI/multi-run/KPI and T6
     mapping/aggregate gate.
   - `tools/test_hook_multiwin.py`: the hook state machine.
   - `tools/test_moe_load.py`: in the image, CPU.
   - `tools/dry_gap_b.sh <stage>`: see the Checks section.
8. **Staging.** `tools/build_stage_gap_b.sh push` streams the stage via `tar | ssh spur005 'tar -x'` into
   gap_20261209b and checks `sha256sum -c`. gap_20261209/ is not touched.

## Checks done (CPU, this workstation)
See the final dry run log `/var/tmp/yihou/aklr_gap_20261209/dry_gap_b.final.log`.

## Open risks / not done (v3b)
1. **Multi-window behaviour is unverified on a GPU.**
   - The json-tool start-after-pause between windows is the same call sequence the window-mode hook already does
     once (pause, then start). The capture-mode probe does start-stop-start.
   - Whether the trace of 3 windows writes correctly at finalize is not known; the smoke multiwin probe decides.
2. **The expert distribution recorder is checked only against SGLang nightly 20261119 (b1970bc) source.**
   - That source has: flag, endpoints, mode stat, buffer, a dump to SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR on rank 0,
     and the hook enabled during CUDA-graph capture.
   - The AKLR image (sha256 cff45e...) was not read. gap_pass checks the flag and endpoint in the image (CPU) and sets
     MOE_REC=0 if they are missing.
   - Whether the overlay or AKLR MoE paths call `select_experts` (and so are counted) is not known. Zero counts are
     reported as such.
   - With the flag on, the counting kernel runs in every forward (`recorder` component). Its cost lands in all arms
     alike, but the KPI vs part-20 references then includes it (KPI_SHIFT).
3. **kfov counters are Python-side.** Whether replays are counted is not known.
4. **Arms p256 and "AKLR-on + overlay topk"** are still not built.
5. **Trace volume.** 8 runs x 4 ranks x 3 windows x 40 steps per rank (r15: 1 window of 40, ~63k dispatches per
   rank). Table time and finalize time are not measured. FIN_MIN stays at 10.

---
# RUNPLAN: per-kernel D profile of the AKLR-on vs Forge-overlay D-step gap (gap kit kit_force_v3, 2026-12-09)

Goal (user 2026-12-09): ignore accuracy. Confirm quickly whether smla is about 80% of the bin 21-40 D-step gap between
AKLR-on and the full Forge overlay, and attribute at least 90% of that gap to named components.
Part-20 numbers (`dsv41_decode_kf_20261202.packup_20261208/parts/20_aklr_force_dispatch/RESULT.md`): on 30.11, forces
28.45 and overlay 27.88 ms. The gap is 2.23 ms; forcing smla closes 1.66 ms of it.
Design: `DESIGN.md`, sections 1-3. This plan carries the design out. Nothing here has run on a GPU yet. Every check
below was run on CPU on this workstation.

NFS dir (new): `/shared_nfs/yihou/aklr_node_20261204/gap_20261209/` (= `$FNFS`)
Local source of truth: `yihou/dsv41_decode_kf_20261202/aklr_gap_20261209/`
- `kit_force_v3/`
- `tools/`
- `DESIGN.md`, `RUNPLAN.md`
- The measured dirs and the bundle are unchanged copies from `aklr_force_20261208` (sha256 lists staged with them).

## Arms (rid 15; one crusoe node; tags must be unused, gap_pass.sh refuses otherwise)
| # | step | tag | D engine | difference to part 20 |
|---|---|---|---|---|
| 0 | prep | - | clone merge 648f7597 from the force bundle (head + origin/main checked), measured_rid6 + measured_merged (sha256 -c) | same as force_pass prep (no 7cf8a017 clone) |
| 0 | calib_build | - | fork rocprofiler-sdk json-tool built in the AKLR image, CPU only, container `yihou-dsv41-aklr-calib-build-*` | new; overlaps the weights copy |
| 0 | calib_smoke | - | 1-GPU torch CUDA-graph probe (GPU 7), same mounts/env as D | new; must PASS (validate_probe G1-G5) or the pass stops before any arm |
| 1 | on | gn15 | merge 648f7597, measured_rid6, AKLR_DISABLE=0, AKLR_TRACE=all | = aln13 + profile window |
| 2 | forces | gs15 | same checkout, measured_merged | = afs13 + window; ONLY the measured mount differs from gn15 (dry A) |
| 3 | overlay | gk15 | no AKLR; Forge `overlay6_0523_idx2` (race fix), after its gate | = alk14 except idx2; automatic fallback to `overlay6_0523_idx` as **gb15** if the idx2 gate fails or gk15 dies at startup |
| 4 opt | p256 | gp15 | forces + a page-256 smla schema checkout | plumbing only: needs `P256_SRC` + `P256_MDIR`, which are NOT built (see risks) |

The profiler (CALIB=1, all arms) runs on D only, with the same settings in every arm:
- One window of 40 VERIFY forwards per D rank. It opens when the scored phase has run at least 5 min and every D DP rank
  has 22-34 running requests for 3 polls. After 12 scored min the band relaxes to 21-40, and after 18 min to 15-50.
  `pd/calib_window.sh` does the trigger.
- The traces are written after the last point and before the engines stop (`pd/s3_pd_2p1d4_8g.sh` PD_BEFORE_STOP,
  `pd/calib_finalize.sh`).
- Traces stay node-local in `/mnt/m2m_nobackup/yihou/dsv41_sgl/s16-<tag>-2p1d4-stickyp2-mr1024-m085d084/d0/tmp/calib/`.
  The run dir gets `calib/` on NFS, which holds the steps json, calib logs, window_wall.txt, SHA256SUMS and ls.txt.

## Commands (run HERE; JOB = the granted crusoe job id; one crusoe node at a time)
```bash
K=/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/aklr_gap_20261209/kit_force_v3
bash $K/launch.sh $JOB node_prep.sh              # image pulls + weights to node NVMe (+ stack record) -> results_gap_20261209/prep
bash $K/launch.sh $JOB gap_pass.sh $JOB 15       # may start at once: waits for the image; builds the profiler while the weights copy
# waiter (Bash run_in_background; no time limit):
#   exits 0 DONE / 1 FAIL / 2 pass died / 3 job ended / 4 STALL (no log growth for 25 min; STALL_MIN=<n> to change)
bash $K/wait_gap.sh $JOB 15
bash $K/status.sh $JOB                           # ad-hoc snapshot
```
Variants:
- Subset of steps: `bash $K/launch.sh $JOB gap_pass.sh $JOB <rid> "prep calib_build calib_smoke arms table"`.
- `GATE=0` skips the overlay gates. `SMOKE_GPU=<n>` changes the smoke GPU. `OVL_FALLBACK=<dir>` changes the fallback overlay.
- Re-run only the summary/attribution of rid 15 (no preflight): `bash $K/launch.sh $JOB gap_pass.sh $JOB 15 table`.
  - Use this when gap_attrib.py stops with "BLOCKED: kernels in family 'other' above the gate" (exit 3).
  - First add rules: write a JSON list `[["<regex>", "<family>"], ...]` to a node path, then pass `GAP_RULES=<that path>`.
  - Families and components are listed in `tools/gap_attrib.py` (COMPONENT).
- launch.sh copies `$FNFS/kit_force_v3` to a node-local `kit_force_v3_run<stamp>`, so re-staging never touches a running
  script.

## Expected duration (about 4 h 10 min after the node is granted; about 5 h with p256)
| part | estimate | source |
|---|---|---|
| node_prep | weights 192-209 s; image pulls not measured on a fresh node | part 13 prep.log (RUNPLAN v2) |
| calib_build | budget 40 min, overlaps the weights; not timed in v200c2 | part 1_measure `build.log` has no timing |
| calib_smoke | <= 15 min (timeout 900 s) | calib_smoke.sh |
| each arm | ~55 min incl. boot (54-56 min on v3-158; part 20 r13 similar) + finalize <= 10 min (FIN_MIN) | RUNPLAN v2 |
| overlay gate | 2.3 min each (one or two) | gate_idx5 |
| table + gap_attrib | about 1 min: the v200c2 window, 4 ranks x 76 MB, is analyzed in about 3 s per arm on this workstation; here 3 arms x 4 x about 150 MB | tools/test_gap_attrib.py T3 |

## Results
- Node: `/mnt/m2m_nobackup/yihou/aklr_node/results_gap_20261209/`
  - `gap_pass_r15.log`, `calib/` (image_facts.env, BUILD_OK, build.log, smoke logs)
  - `pd/all.r15.gap.md`: AgentX table, D step bins + accept, pass criteria, calib finalize lines
  - **`pd/gap.r15.md` / `.json`: the attribution**
  - `pd/go_<tag>.log`
- NFS copy: `$FNFS/results/<host>/` (sync_results, cp -rup).
- Run dirs: `/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-{gn15,gs15,gk15[,gb15]}-2p1d4-stickyp2-mr1024-m085d084[-c320]`.

`pd/gap.r15.md` (gap_attrib.py; arithmetic only) contains:
- **Ranks:** per D rank, the window, the VERIFY bs, iterations kept and per-rank wall/kernel us. It also lists unattributed
  dispatches, causality violations and missing symbols, which should be 0.
- **D log KPI:** bin 21-40 median step, with and without the profile window ±5 s. It also gives the D-log #running per DP
  inside the window, a cross-check of the per-forward bs.
- **Components:** us per DSPARK iteration (VERIFY t0 to the next VERIFY t0) for on / forces / overlay, matched on the
  batch sizes common to all arms.
  - Diffs are given for on-overlay, on-forces and forces-overlay, and as a share of the KPI gap.
  - Components: smla (sparse attention + inverse-rope quant), mhc, router_topk, indexer, moe, gemm, act_quant, act_silu,
    collective, kv_write, engram, sampling, elementwise, copy, other.
- **Gap lines:**
  - KPI gap, window wall gap, kernel-sum gap, busy gap
  - host residual = wall gap - kernel gap
  - bin/noise residual = KPI gap - wall gap
  - noise floor: kernels of the noise families present in all arms
  - **smla share**
  - **attributed share**: named components / KPI gap, with and without collective, and incl. host residual
- **Breakdowns:** Phase (VERIFY / DRAFT / OUTSIDE), Families, and, per component, the kernels with us and calls per
  iteration in each arm. A '-' marks a kernel absent in that arm, which is how served vs fallback kernels show up.

How to read the target question:
- "smla share" on the on-overlay column is the smla component diff divided by the KPI gap.
- The on-forces smla diff is the forced-smla effect.
- "attributed" >= 0.90 is the user's bar.
- A component diff below the noise-floor line is not resolvable from one window.

## Checks done before staging (CPU, this workstation)
`tools/dry_gap.sh <stage dir>`: **ALL OK, 139 checks**. Log in `/var/tmp/yihou/aklr_gap_20261209/dry_gap.final.log`.
Docker, pgrep, curl and spur are stubbed; git is real; sandbox under `/var/tmp/yihou/aklr_gap_20261209/dry_out/`.

- **A. chain_env.sh with CALIB=1** (arms on / forces / overlay / p256)
  - D gets read-only mounts of the fork build, hook v2, `zzz_calib_boot.pth` in site-packages, and the fork SDK over every
    image SDK file (from image_facts.env).
  - D also gets `LD_LIBRARY_PATH=/calib/build/lib:<image>`, and DPRE re-exports it after `aklr.env`. ENABLE is created
    in D's /tmp/calib.
  - P0/P1/router are identical to CALIB=0. CALIB=0 D has no profiler.
  - D on vs forces differs only in the measured mount. D CALIB=1 vs 0 differs only by added profiler tokens.
  - A missing build is refused before any engine starts.
- **B. Real go_cru_aklr.sh**, on / forces, on real clones of the bundle: calib_window.sh starts and is stopped, s3 8g
  runs the before-stop hook, and finalize without a window writes NO_WINDOW.
- **C. calib_finalize.sh:** copies the small files only, writes SHA256SUMS for 4 traces + 4 steps, and FINALIZE.txt.
- **D. calib_window.sh:**
  - In band at 6 scored min it fires on the 3rd poll.
  - One rank out of band means no fire.
  - At 13 min the relaxed band applies.
  - If D is gone it exits 2.
  - It writes window_wall.txt after 4 closed ranks.
- **E. calib_build.sh / calib_smoke.sh:**
  - Build: sha256 of the archive is checked (wrong one refused), the source is extracted, the build container uses the
    AKLR image with its mounts, image facts + FORK_SO are written, and a second call is idempotent.
  - Smoke: the fork is mounted over each SDK file on one GPU, and a smoke FAIL propagates.
- **F. gap_pass.sh end to end** (stubbed engines):
  - order: build, smoke, on/gn, forces/gs, overlay/gk, with the right checkout, measured dir and CALIB per arm;
  - the gap_attrib docker call: per-arm trace mounts, `--arm/--run/--pairs on:overlay,on:forces,forces:overlay --bs 21-40`;
  - idx2 gate FAIL → overlayb (gb) with the fallback; startup death → gb rerun;
  - reused rid refused; arm failure → FAIL marker + table; smoke FAIL → no arm;
  - p256 without inputs refused; "table" rerun on a used rid with GAP_RULES works.
- **G. wait_gap.sh:**
  - DONE → exit 0; FAIL → 1; dead → 2; STALL → 4.
  - A calib build log that keeps growing keeps the waiter alive.
  - "run_ab: STOP" alone is not terminal, because the overlay fallback continues.
- **H. launch.sh:** copies `$FNFS/kit_force_v3` and passes the arguments through.
- **I. Hook v2:**
  - CALIB_STEPS 40; AITER_LOG_TUNED_CONFIG is dropped (v1 set it; part-20 arms did not).
  - The pth content is identical to v1.
  - The cmdline gate allows `sglang` / `--multiprocessing-fork` and skips a plain python (the install step).
  - calib_site.py = v1 apart from the added `ranks` (gpu_id ...) field.
- **J. Analyzer:** `tools/test_gap_attrib.py` passes **31 checks** under Python 3.13 and 3.10 (the image has 3.12). The
  kit copy is identical.
  - T1 (synthetic, 3 arms × 2 ranks):
    - exact component diffs, phases and bs filter;
    - bs matching (a bs present in one arm does not leak);
    - unattributed count;
    - KPI with window exclusion.
  - T2: the unmapped-kernel gate gives exit 3, and `--allow-other` overrides it.
  - T3 (real v200c2 window, arm vs itself):
    - 0 diffs; VERIFY 33.66 ms vs calib_table 33.67, DRAFT 2.70 vs 2.70;
    - iteration wall 37.85 ms vs D log 37.3;
    - nothing above 1% unmapped.
  - T4: real rank 31326 vs a copy with `_sparse_mla*` halved gives an smla diff of exactly half its smla time, 0 for
    every other component, and host residual = -kernel gap.
- **K. Syntax:** `bash -n` on all kit scripts, Python parse on all kit .py files, and pd/test_chain_env.sh (arms
  off/on/native/overlay, runner 8g) ALL OK.

## Kit changes (kit_force_v3 vs kit_force_v2)
**New files:**
- `gap_pass.sh`, `wait_gap.sh`
- `calib/` with:
  - hook_pth v2 = part 1_measure calibprof hook_pth + cmdline gate, `ranks` field, CALIB_STEPS 40, no
    AITER_LOG_TUNED_CONFIG, boot file renamed `zzz_calib_boot.pth`;
  - node/{calib_build,calib_smoke,in_container_build,in_container_smoke}.sh;
  - smoke/ and analysis/ (incl. gap_attrib.py);
  - stage.SHA256.
- `pd/{calib_window,calib_finalize}.sh`, `pd/s3_pd_2p1d4_8g.sh`

**Edited files:**
- `env.sh`: FNFS=gap_20261209, RES=results_gap_20261209, CAL_STAGE, CAL_LCP, SGL_LOCAL_ROOT.
- `launch.sh`: copies kit_force_v3; passes CALIB, SMOKE_GPU, OVL_FALLBACK, P256_*, GAP_RULES.
- `pd/chain_env.sh`: CALIB block, arm p256, runner 8g.
- `pd/go_cru_aklr.sh`: arm p256, calib_window start/stop.
- `pd/run_ab.sh`: tags g*; arm overlayb runs go arm overlay.
- `pd/dry/dry_s3.sh`: sources 8g.
- `pd/test_chain_env.sh`: sandbox path.

**Left from v2, not used by this plan:** force_pass.sh, wait_force.sh and the older drivers.

## Open risks (not verified; each is checked by the run itself or needs a decision)
1. **The profiler build and the SDK mount points on the 0.5.23 image are unverified.**
   - What is verified: the image has `/opt/venv/lib/python3.12/site-packages` (overlay6 mounts.txt), torch
     2.11.0+rocm10.0.0 and hip 7.15 (part 20 image_stack.txt).
   - calib_build stops the pass if the build fails or no `librocprofiler-sdk.so.1` is found. The smoke stops it if graph
     replays are not seen.
   - The torch-profiler fallback (DESIGN 1.3) is NOT in this kit.
2. **The json-tool's own cost inside the 40-step window was not measured.**
   - The Ranks table gives the window iteration wall against the D-log bin median of the same arm. The gap lines use the
     window-excluded KPI.
3. **AKLR and Forge kernel names are only predicted from sources** (schema kernels, overlay6 src), not seen in a trace.
   - Unmapped kernels above 1% block the table: exit 3 with a list. Then rerun with `table` + GAP_RULES.
   - AKLR smla, Forge smla and the stock path may all be named `_sparse_mla*`. Served vs fallback then shows only through
     the constexpr suffix in the per-kernel rows.
4. **Fusions move time between components.**
   - The AKLR inv_rope smla variant fuses `inverse_rope_group_quant`. That is why the smla component includes the
     smla_inv_rope_quant family.
   - AKLR hc_boundary_norm_mxfp8 fuses the mxfp8 quant. The table has a merged "mhc + act_quant" row for this.
   - Other fusions not known now would show as opposite-sign diffs. The "sum of |component diff|" line flags this.
5. **Collective time includes waiting for the slowest rank,** so attribution is given with and without it.
6. **One window per arm (about 39 iterations × 4 ranks) and single runs.** The noise-floor line bounds what is
   resolvable.
7. **Finalize time is unknown** (not timed in v200c2). It is capped at 10 min. A timeout leaves partial traces, reported
   in FINALIZE.txt.
8. **overlay6_0523_idx2 has never run on a GPU.** The gate and the startup-death fallback to `_idx` are automated, and
   the arm used is recorded in the tag (gk vs gb).
9. **Arm p256 (and "AKLR-on + overlay topk") are not built.** The plumbing exists, but no page-256 schema commit or
   measured dir was made in this task. DESIGN 2.4 estimates 1-2 h CPU. Run it only if the forces vs overlay kernel rows
   show the 256-pool calls on different kernels.
10. **Accuracy is ignored, as the user asked.** forces runs the MX_QK rows 180/192/240 that fail validation (5 dB SQNR,
    research/q20261208/smla_aklr_gap.md), and D uses a simulated accept 3.51.
11. **The node-local D /tmp/calib files are written by root in the container.** Cleaning them later needs the
    root-container method used in part 20; the dir names contain `yihou`.
    - Traces (about 2 GB total, estimated) are not copied to NFS. To keep them, stream them before the node is released:
      `ssh ... | tar -x` into `/var/tmp/yihou/aklr_gap_20261209/`.
