# Historical decode GEMM configuration harvesting and merge procedure

Completed diagnostic/reproduction procedure and selected observed outputs.

An example of the `gemm_tuned_configs` handoff (task package `gemm_retune`): the complete decode-side GEMM retune done on GLM-5.2, written as a recipe for a new model. It covers the procedure (harvest -> tune -> check -> mount -> verify -> A/B), the two tuned csvs and what the tuner chose, the e2e A/B, a code read of how aiter merges and looks up tuned rows, and the traps.

What the method is: aiter's BF16 `a16w16` GEMM dispatcher (`aiter/tuned_gemm.py`) looks every GEMM up in a tuned table and, on a miss, runs a default (`torch` solution 0 for these shapes) and logs one line per (process, shape): `shape is M:.., N:.., K:.. ... not found tuned config in ..., will use default config! using <lib> solution:<idx>`. Those lines, taken from the decode engine log of a real benchmark run, are exactly the shapes worth tuning. They are tuned offline with aiter's own tuner in the same image, and the result is mounted as a data file into `aiter/configs/model_configs/`. No engine change.

When it applies: any model served through SGLang/aiter on ROCm whose decode leg logs fallback lines. Decode is the good case for exact-M tuning: M = per-rank batch x verify tokens plus the captured graph batch sizes, a small and stable set at a fixed operating point (75 and 49 rows here). Prefill (M = arbitrary chunk length, thousands of shapes) needs bucketed tuning: see `handoff:gemm-retune-prefill-bucketed`.

## Source and conditions

Original recorded handoff: `gemm-retune-decode`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

The retained code, configuration and measured task output document the successful diagnostic/reproduction procedure.

## Procedure

Everything is in `items/command` (bash, placeholders) and `items/code/`:

| step | command / knob | what to read | GLM-5.2 value |
|---|---|---|---|
| 0 pre-check | `grep -c "not found tuned config" decode.log` | any lines at all; which (N,K) | 196 lines / 49 shapes before csv #2 |
| 1 harvest | `items/code/harvest_untuned.py <log> --out <dir> [--exclude <earlier tuned csvs>]` | per (N,K): M set, fallback lib | csv #2: 1024x6144 42 M (torch 168 lines), 6144x512 7 M (torch 28) |
| 2 tune | `python3 csrc/gemm_a16w16/gemm_a16w16_tune.py --input_file <untuned> --tuned_file <name>_bf16_tuned_gemm.csv -o2 <prof> --mp 4 --libtype all --with-hipblaslt` (in `${IMAGE}`, `-w /sgl-workspace/aiter`, 4 free GPUs) | `TUNE_DONE rc=0`; tuned csv rows = input rows | 65 shapes: 166,095 candidate rows, ~1 h 20 min; 10 shapes ~34 min; 49 shapes: 266,696 rows; all rc=0 |
| 3 check | `items/code/check_tuned_csv.py --aiter-configs <aiter>/aiter/configs --mine <tuned> --shapes <untuned>` | name ok, overlap 0, duplicates 0, lookup tier per shape | re-run 11-02 against a local aiter 5ce8f6218 (13 csvs = default + 12 model csvs): overlap 0, duplicates 0, 65 (K5) / 42 (K3) / 49 (FP8 draft) shapes all `exact`; in the serving image: 0 key overlap at tune time and engine start-up did not raise |
| 4 mount | `-v <tuned>:/sgl-workspace/aiter/aiter/configs/model_configs/<same name>:ro` on the decode container; `AITER_CONFIG_GEMM_BF16` unset | - | harness var `DECODE_MOUNT_EXTRA` (space-separated mounts) |
| 5 verify | `grep "merge tuned file under model_configs/"` lists the file; `grep -c "not found tuned config"` -> 0 for tuned shapes; optional `AITER_LOG_TUNED_CONFIG=1` (per-hit lines) and `grep "not recognized by the current catalog"` (FlyDSL rows dropped) | engagement | llr35: 0 untuned BF16 GEMMs left |
| 6 A/B | one variable vs the parent run | score, qps, TPOT, per-rank decode step p50/p90 | see Result |

Procedure notes:
1. Run the reference at the real operating point (concurrency, MTP width, draft precision, TP/DP/EP layout) and keep
   the full decode log. Fallback lines appear at graph capture and during serving.
2. When the operating point changes, re-harvest and pass the earlier tuned csvs with `--exclude`; tune only the new
   shapes (GLM-5.2: K5 -> K3 left 10 new M on 6144x16384; tuned in ~34 min and merged into csv #1).
3. Tune in the serving image on GPUs of the same model. Always pass `--tuned_file` (its default is the image's own
   `configs/bf16_tuned_gemm.csv`).
4. Run the check tool before mounting; a duplicate key fails start-up (Watch out 1).
5. Decision rule: keep if the merge line lists the file, the tuned shapes no longer log fallbacks, and the per-rank
   step p50 is not worse; count a score gain only beyond the replicate spread (~1 % on this stack). Keeping a neutral
   csv is fine (no run-time cost) but it is not a gain.

Cheap analysis first (no GPU run needed): (a) count/group the fallback lines; (b) check whether an upstream
`model_configs/*bf16_tuned_gemm*.csv` (a sibling model with the same hidden size) already covers your (N,K) — the
check tool's lookup simulation answers it offline; (c) take a graph-mode kernel ranking of one decode step (e.g. with
`handoff:tool-inprocess-step-bench`) to see the time share of each fallback shape; (d) read the tuner's `-o2` file:
the `torch` solution-0 candidate is the default you are replacing, so tuned-vs-torch microbench ratios per shape come
for free (table below). If the fallback shapes are a small share of the step, or the tuned kernel equals the default
on the hottest shapes, the e2e A/B can be skipped.

## Watch out

1. Check the union of default and model CSVs for duplicate keys before mounting. The loader combines all matching bf16_tuned_gemm files unless AITER_CONFIG_GEMM_BF16 overrides that scan.
2. Use the same image and GPU configuration for tuning and serving. Restart the processes to clear cached lookups and confirm the hot runtime shapes are in the merged table.
