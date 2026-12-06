# Part 16 - round-3 tool3 decode-step A/B (t3ab_r3o) and LOO (t3loo_r3n) on the openai node, 2026-12-05

**Ran:** 2026-12-05 12:05:37Z (first runner start) -> 17:30:54Z (last LOO run end), UTC. Node `smci355-ccs-aus-n04-29`
(openai cluster, Compute-DCPT, MI355X x8; pool request r-1205114453-5ed9, job 37659, granted 11:58:33Z, released 18:42:36Z;
part 17). Runner: teammate forge2 (scripts below); lead re-planned the LOO at 16:57Z (mission.md 16:57:05Z).
**Status: DONE** (A/B 8 runs rc=0; LOO 9 runs rc=0, `AB_DONE r3n errors=0`). No GPU job of this part is running.

## 1. What was measured
In-process decode step (tool3 `profile_decode.py`, SGLang 1.0 nightly image, TP4 EP4 DPA, GPUs 0-3, L = 131072 context
tokens, synthetic prefix tail 2048, OSL 256, accept 3.51 -> realized 3.569 in every run, 3 warmup steps) for:
- **A** = native image kernels; **X** = the six round-3 overlays (`moe,indexer,smla,mhc,gemm,topk` via `ab_overlay6_r3o`):
  mhc 3391e7d, smla 5385992, gemm 02f7f9d, moe 43cfc93, indexer 7a52496 (round-3 HEADs, packup_20261205 part 14), router
  top-k = aiter main 826369e9a JIT module (`module_moe_topk_kfmain.so`). Heads per run: `kfov/kfov_<pid>.json` "entries".
- **LOO** at B32 L128k: X, X minus indexer (Xi), X minus top-k (Xt), 3 reps each, rotated order (X Xi Xt / Xi Xt X / Xt X Xi).

## 2. Results
### 2a. A/B (`results/results_oai/t3ab_r3o/ab_table_r3o.md`; reproduced byte-identically in the summary rows by
`results/ab_table_recomputed_20261206.md` from the packed `steps_yihou.jsonl`)
| B/rank | A ms (runs) | X ms (runs) | delta |
|---|---|---|---|
| 8 | 21.163 (1) | 19.368 (1) | -8.48% |
| 32 | 33.664 (2: 33.688, 33.640) | 31.303 (2: 31.321, 31.284) | -7.01% |
| 40 | 37.515 (1) | 34.814 (1) | -7.20% |
Per run = median of decode-step seconds for iterations > 3 (`scripts/ab_table.py`); per arm = mean over its runs.

### 2b. LOO B32 L128k (`results/results_oai/t3loo_r3n/loo_table_r3n.md`; recomputed with `scripts/loo_table.py` ->
`results/loo_table_recomputed_20261206.md`, same numbers)
| arm | reps | mean step ms | min-max | delta vs X |
|---|---|---|---|---|
| X (6 ops) | 3 | 31.320 | 31.290-31.364 | 0 |
| Xt (no top-k) | 3 | 31.464 | 31.435-31.488 | +0.145 ms (+0.46%) |
| Xi (no indexer) | 3 | 31.494 | 31.457-31.520 | +0.174 ms (+0.56%) |
The X range does not overlap the Xt or Xi ranges. **How computed:** per run the median of `steps_yihou.jsonl` "seconds"
for iteration > 3 (x 1e3); per arm the mean of the 3 run medians; contribution = arm mean - X mean.
**Arm composition verified by kfov** (`loo_table_recomputed_20261206.md` first table, column "arm check"): every X run
has idx_* hits 448 and topk hits 2240; every Xi run idx_* 0 / topk 2240; every Xt run idx_* 448 / topk 0. A run whose
hits contradicted its arm would be dropped by the script; none was.
The original `loo_table_r3n.md` has a different column layout than `loo_table.py` prints; the command that wrote it is
not recorded (r3_oai_clean.sh, which would have written it with loo_table.py, never ran). The numbers agree.

### 2c. Against earlier measurements (same tool, same image, different node / heads; for orientation only)
| when / where | heads | B8 | B32 | B40 | source |
|---|---|---|---|---|---|
| 12-04 crusoe v3-182, r5 | round-2 | -7.68% | -5.69% | -5.19% | packup_20261204 `parts/5_overlay5_ab/README.md` |
| 12-05 openai n04-29, r3o | round-3 | -8.48% | -7.01% | -7.20% | this part |
LOO single-run B32 r5 (round-2 heads): indexer 0.222 ms, top-k 0.124 ms (packup_20261204 part 5). This part (round-3
heads, 3 reps): indexer 0.174 ms, top-k 0.145 ms. Projection before the run: indexer r3 at B32 L128k 0.200 ms (0.61%)
(`research/q20261205/indexer_topk_contribution.md` line 92). Bar (mission): >= 2x per op, decode step -30%: not met.

## 3. Contents
| path | what |
|---|---|
| `results/results_oai/` | verbatim copy of `forge/kit_r3/round3/results_oai/` (== `/perf_apps/yihou/dsv41_decode_kf/round3_oai/{t3ab_r3o,t3loo_r3n}`, `diff -rq` clean 12-06): A/B table, logs, per-run result/config/kfov/check_hits; `t3loo_r3n/work_r3o_copy/work_r3o/` = node work dir copy (9 LOO + 8 A/B + 5 hit-smoke iteration dirs; the 2 smoke dirs without `-topk` are from the runner starts where the top-k build had failed incl. `steps_*.jsonl`, `runtime.log`, env/versions/container-inspect, topk build log, smoke6) |
| `results/results_oai/failed_loo_attempts/` | `t3loo_r3l/r3_loo.log` (12:11-12:25Z, STOP on the false hit-smoke verdict) and `t3loo_r3m/r3m.log` (16:57Z, 9 x rc=2 "not the pinned image") |
| `results/{ab,loo}_table_recomputed_20261206.md` | tables recomputed at pack time from the packed data (read-only scripts) |
| `scripts/` | runner scripts verbatim from `/perf_apps/yihou/dsv41_decode_kf/round3_oai/`: `r3_t3ab_oai.sh`, `r3_loo_oai.sh`, `ab_seq_v2.sh`, `ab_seq_v3.sh`, `ab_table.py`, `loo_table.py`; `r3_oai_clean.NOT_RUN.sh` (forge2's end script; never executed, see notes) |
| `overlay_ref/` | the overlay files that matter for reading results: `check_hits.py`, `HITS_EXPECTED.md`, `smoke_kfov5.py`, `build_topk_main.sh`, `topk_main_manifest.sha256`, `sitecustomize.py`, `_ov_*.py`, `root/rebuild_report.json` copied as `rebuild_report.json` |
| `REPRODUCE.md`, `notes.md` | reproduction steps; setup traps and node state |

By reference (not copied; sha256 taken 12-06):
- `kit_t3.tgz` (tool3 kit) `cacdbdea962f3dd10a636f92cac4cb4e991c4b0bff27211d8058efe95a0a1085`, 239,816 B, at
  `/perf_apps/yihou/dsv41_decode_kf/round3_oai/kit_t3.tgz`; identical copies in packup_20261204 `parts/5_overlay5_ab/scripts/nfs_round2_kit/`
  and packup_20261204b `parts/10_forge_r3/scripts/t3ab_inputs/`.
- `aiter_main_826369e9a_topk.tar` `8f6cc01c2bd916ddfa8930f9ded284251462be223dbeca1e2e02a4a6773276e2`, 2,785,280 B, same
  dir; identical copy in packup_20261204b `parts/10_forge_r3/scripts/t3ab_inputs/`.
- Full overlay dir `/perf_apps/yihou/dsv41_decode_kf/round3_oai/ab_overlay6_r3/` (root/src rebuilt from `kit_stage/` +
  `final_r3_20261204/patches`; the final pack is packup_20261205 `parts/14_forge_r3_final/results/final_r3_20261204/`).
  Check at pack time: all 93 `ab_overlay6_r3o/*` entries of the LOO run's `kit_hashes.sha256` equal the NFS files, and
  `ab_seq_v2.sh`, `ab_seq_v3.sh`, `ab_table.py` hashes there equal `scripts/` here.
