# Decode GEMM retune from live-log fallbacks (aiter BF16 a16w16): csv #1 75 shapes +0.9 %, csv #2 49 FP8-draft shapes neutral

**Tags** `scope:di` `goal:max-tput` `kind:handoff` `stage:d` `bottleneck:kernel` `method:gemm-tuning` `method:exact-m` `evidence:historical` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Source** Infera Knowledge handoff `gemm-retune-decode` from the original `gemm_retune` task package (draft, historical).

## Purpose

An example of the `gemm_tuned_configs` handoff (task package `gemm_retune`): the complete decode-side GEMM retune done
on GLM-5.2, written as a recipe for a new model. It covers the procedure (harvest -> tune -> check -> mount -> verify
-> A/B), the two tuned csvs and what the tuner chose, the e2e A/B, a code read of how aiter merges and looks up tuned
rows, and the traps.

What the method is: aiter's BF16 `a16w16` GEMM dispatcher (`aiter/tuned_gemm.py`) looks every GEMM up in a tuned
table and, on a miss, runs a default (`torch` solution 0 for these shapes) and logs one line per (process, shape):
`shape is M:.., N:.., K:.. ... not found tuned config in ..., will use default config! using <lib> solution:<idx>`.
Those lines, taken from the decode engine log of a real benchmark run, are exactly the shapes worth tuning. They are
tuned offline with aiter's own tuner in the same image, and the result is mounted as a data file into
`aiter/configs/model_configs/`. No engine change.

When it applies: any model served through SGLang/aiter on ROCm whose decode leg logs fallback lines. Decode is the
good case for exact-M tuning: M = per-rank batch x verify tokens plus the captured graph batch sizes, a small and
stable set at a fixed operating point (75 and 49 rows here). Prefill (M = arbitrary chunk length, thousands of shapes)
needs bucketed tuning: see `handoff:gemm-retune-prefill-bucketed`.

Transferability: workflow [agnostic]; file names, log strings, merge/lookup/padding rules [aiter specific, code read
of 5ce8f6218]; shapes and numbers [specific] (GLM-5.2, MI355X gfx950, cu_num 256).

Takeaway for a new model: run the harvest on the first PD run by default; it costs one grep. If a hot decode GEMM sits
on the `torch` default, a retune is ~0.5-1.5 h of tuning on 4 spare GPUs for 10-65 shapes and a read-only mount. On GLM-5.2 it was a
~1 % lever: csv #1 (decode `o_proj` 6144x16384 and three indexer/attention-projection classes) gave 47,447 vs 47,014
tok/s/chip (+0.9 %, n=1, inside the noise band) with the decode step p50 down on all four ranks (43.2-43.4 -> 41.9-42.2
ms); csv #2 (49 shapes that appeared only after the draft experts became FP8) was neutral (-0.2 %).

## Tree position

- Parent: `pdx:aiter-gemm-retune` (the PD-AgentX handoff on the same lever; this example adds the kernel-level detail:
  code read of merge/lookup, pre-mount check tool, tuner microbench vs the default, tuned-csv composition).
- Sibling: `handoff:gemm-retune-prefill-bucketed` (prefill: 3,523 exact-M shapes -> 38 gl=1 bucket rows, not run).
- No children. Inline sub-items: csv #1, csv #2, fused-MoE tuner dead end, aiter merge/lookup code read.

## How to run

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

## Result

Stack for all rows: 4+4 cross-node PD (`<prefill-node>` -> `<decode-node>`), prefill PP4 x TP1 chunk 8192, decode
TP4 / DP4 DP-attention, EAGLE 3/1/4 with `SGLANG_SIMULATE_ACC_LEN=2.99` (timing only), C96, AgentX 3600 s, score =
tok/s/chip over 8 GPUs, one run each. Run ids: llr29 = K3 + FP8-draft stack; llr32 = llr29 + csv #1; llr33 = llr32 +
decode mem 0.95; llr35 = llr33 + csv #2; llr35r = replicate of llr35. Full table: `items/result/decode_retune_runs.csv`.

| run | change | ref (score) | score | delta | qps | TPOT ms | decode step p50 ms per rank | step p90 ms per rank | date | status | evidence |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llr32 | + csv #1, 75 shapes | llr29 (47,014) | 47,447 | +0.9 % | 3.063 -> 3.104 | 14.9 -> 14.7 | 43.2-43.4 -> 41.9-42.2 | 52.1-52.3 -> 51.1-51.6 | 2026-10-26 | kept, n=1 | experiment |
| llr35 | + csv #2, 49 FP8-draft shapes | llr33 (47,957) | 47,843 | -0.2 % | 3.114 -> 3.125 | 14.8 -> 14.8 | 42.7-42.8 -> 42.1-42.6 | 51.3-52.0 -> 50.8-51.1 | 2026-10-26 | neutral, kept (0 fallbacks left) | experiment |
| llr35r | replicate | llr35 (47,843) | 47,950 | +0.2 % | 3.126 | 14.7 | - | - | 2026-10-27 | replicate | experiment |

Noise: the llr35 / llr35r pair differs by 0.2 %; campaign replicates on this stack spread about +-1 %. So +0.9 % is
not resolved by the score; the step p50 moved on every rank, which is the more consistent signal. Why the step moved
by ~1.2 ms is not established (no per-kernel trace before/after). Both csvs stay in the best stack (llr37).

What the tuner chose (`items/result/tuned/`, `items/result/tuned_csv_composition.csv`). Layer roles are a teammate's
mapping of (N,K) to modules (second-hand); the microbench columns are our read of the tuner's `-o2` candidate files:
isolated per-shape timings, not graph mode, not weighted by call counts.

| csv | N x K | role | rows | M | chosen lib | tuned us | torch-native us / tuned us (sum over shapes) | per-shape ratio |
|---|---|---|---|---|---|---|---|---|
| #1 | 6144 x 16384 | decode `o_proj` | 57 | 1-384 | hipBLASLt 53, FlyDSL 4 | 29.9-84.8 | 773.1 / 681.0 = 1.14 (19 shapes with a valid torch time) | 1.09-1.36 |
| #1 | 2624 x 6144 | q_a + kv_a | 6 | 264-384 | hipBLASLt 6 | 23.1-25.6 | 168.9 / 147.2 = 1.15 | 1.06-1.22 |
| #1 | 32 x 6144 | indexer weights_proj | 6 | 264-384 | FlyDSL 6 (splitK 8) | 5.5-6.0 | 67.2 / 34.5 = 1.95 | 1.86-2.03 |
| #1 | 4096 x 2048 | indexer wq_b | 6 | 264-384 | FlyDSL 6 | 13.8-14.6 | 100.4 / 85.0 = 1.18 | 1.12-1.29 |
| #2 | 1024 x 6144 | FP8-draft path (module not traced) | 42 | 4-1024 | FlyDSL 29, hipBLASLt 10, asm 2, torch 1 | 6.2-26.0 | 729.5 / 563.1 = 1.30 | 1.00-2.01 |
| #2 | 6144 x 512 | FP8-draft path (module not traced) | 7 | 640-1024 | hipBLASLt 7 | 9.7-12.4 | 90.3 / 77.1 = 1.17 | 1.07-1.33 |

- csv #1 = 65 shapes harvested from a K5 (EAGLE 5/1/6) C96 run + 10 new M (80-256 on 6144x16384) after the switch to
  K3. All logged `using torch solution:0` before tuning (pack-up record).
- csv #2: all 49 shapes logged `using torch solution:0` (196 lines in the llr32 decode log). One row (M 512, 1024x6144)
  kept `torch` as the winner: tuning such a shape only silences the fallback line.
- 38 of the 57 o_proj shapes have `us=inf`, `err_ratio 1.0` for the torch-native candidate in the tuner output, so no
  microbench baseline exists for them (cause not established).
- Offline lookup simulation (check tool, local aiter 5ce8f6218 csvs): without csv #1 the 65 K5 shapes MISS on all three
  tiers; with the csvs every harvested shape hits `exact`. The image's csvs were not simulated (not copied out).

Other findings in scope:

| item | value | status | evidence |
|---|---|---|---|
| fused-MoE tuner on the BF16 draft MoE (E=257, no quant) | no candidates (stage-1 tasks 0); route taken = FP8 draft | rejected | experiment |
| upstream sibling csv | aiter 5ce8f6218 `glm5_bf16_tuned_gemm.csv` has gfx950 rows for 2624x6144, 32x6144, 4096x2048 at M {1,2,4,8,16,32,48,64,128,256,16384} and none for 6144x16384; csv #1's three small classes start exactly at M 264 (just above that coverage) | info | code/file read (image copy not verified) |
| correctness | no dedicated run with the csvs; in a teammate's garble bisect a `no-gemmcsv` variant still garbled while a clean K3 stack (no csv) was clean -> csv not isolated as a cause either way | open | second-hand |

## Environment

See `items/env/environment.md`. Short form: MI355X (gfx950, cu_num 256), `${IMAGE}` = SGLang v0.5.22-based ROCm image +
local patches (image aiter commit not recorded; e7d2453 is the v0.5.21 image's aiter), tuning on `<tuning-node>` with 4 free GPUs in the same image, InferenceX
AgentX `918524ff94045b3f091115f1051c22a8588edf2b` 3600 s C96. Code read: local aiter checkout 5ce8f6218 (not diffed
against the image).

## Watch out

Full list: `items/watchout`. The ones that bite first:
1. Duplicate keys: aiter merges the default csv and every model's `model_configs/*bf16_tuned_gemm*.csv` (12 files in
   5ce8f6218). A duplicate key rewrites the source csvs to the best row and raises at start-up. Run the check tool.
   With a `:ro` mount the write-back to your own file would fail first (inference from the code read; not run), and
   the image's own csvs may already have been rewritten in that container.
2. `AITER_CONFIG_GEMM_BF16` set => the `model_configs/` scan is off and your mount does nothing. Name must contain
   `bf16_tuned_gemm` and not `untuned`.
3. Verify by the merge line, not by the fallback line's path (it names `/tmp/aiter_configs/bf16_tuned_gemm.csv`).
4. Same image + same GPU model for tune and serve (gfx and cu_num in the key; FlyDSL rows dropped if the serving
   catalog lacks the kernel name; hipBLASLt `solidx` passed through unchecked).
5. Restart after changing a csv (per-process `lru_cache`; merged file in the container's `/tmp/aiter_configs/`).
6. The shape set moves with MTP width, draft precision, layout, image: re-harvest with `--exclude`.
7. ~1 % effects: one run is inside the noise; read per-rank step p50; all runs are simulated-acceptance timing runs.
8. GEMMs outside aiter `tgemm` (triton `q_b_proj`, aiter hgemm `qkv_a`) and split-K / GSU tails never log a fallback.

## Mechanism (code read, aiter 5ce8f6218)

| piece | location | behaviour |
|---|---|---|
| config file | `aiter/jit/core.py` `AITER_CONFIG_GEMM_BF16` (l.135-138), `get_config_file` (l.348-374, `lru_cache`) | env unset: default `configs/bf16_tuned_gemm.csv` + glob `configs/model_configs/*bf16_tuned_gemm*.csv` (skip names with `untuned`), log `merge tuned file under model_configs/ and configs/ <files>`; env set: only the env list |
| merge | `update_config_files` (l.216-346) | single path returned as is; else concat, dedup on untuned-csv columns + `cu_num` + `gfx`; any duplicate -> keep lowest `us`, `to_csv` back into each source file, `RuntimeError(... Please re-run.)`; merged table written to `/tmp/aiter_configs/bf16_tuned_gemm.csv` |
| table load | `aiter/tuned_gemm.py` `get_GEMM_A16W16_config_` (l.158-177, `lru_cache(maxsize=1)`) | key `(gfx, cu_num, M, N, K, bias, dtype, outdtype, scaleAB, bpreshuffle)` |
| lookup | `get_GEMM_A16W16_config` (l.205-298, `lru_cache(maxsize=4096)`) | for `gl in [None, 0, 1]`: exact M, `get_padded_m(M,N,K,0)`, `get_padded_m(M,N,K,1)`; FlyDSL hit discarded if FlyDSL unavailable or kernel not in catalog (warning) -> next tier; `AITER_LOG_TUNED_CONFIG=1` logs each hit |
| default on miss | same function | `bpreshuffle` -> hipBLASLt on gfx942, else `asm` if bf16 in, N%64==0, K%64==0, bf16/fp32 out (else assert); tiny-M skinny shapes -> `skinny` solution 2; else `torch` solution 0; logs the fallback line once per (process, shape) |
| padding | `csrc/py_itfs_cu/gemm_common.cu` `getPaddedM` (l.13-41) | gl=0: round up to 16 (M<=256) / 32 (<=1024) / 64 (<=4096) / 128; gl=1: next power of 2, but 8192 if M>8192 and N>4096 |
| tuner CLI | `csrc/gemm_a16w16/gemm_a16w16_tune.py` (l.400-416, 565-582, 950-985), `aiter/utility/base_tuner.py` | `--tuned_file` default = `$GTUNE_TUNED` or the image's `bf16_tuned_gemm.csv`; shapes already in the output skipped unless `--all`; `--libtype all` = asm, flydsl, skinny, torch, triton, opus; hipBLASLt only with `--with-hipblaslt`; also `--compare --update_improved` (min improvement 3 %), `--errRatio`, `-o2` |

Consequence for decode: with exact-M rows for every harvested M the lookup never needs padding. A decode M not in the
harvest (e.g. a new graph batch size) can still hit a padded row (gl=0 rounds to 16/32 granularity), so a few missing
M after a config change do not necessarily fall back — the fallback count tells.

## Open directions

GLM-5.2 numbers are priors, not rules.
- Not tried / not isolated: replication of csv #1; a per-kernel graph-mode trace before/after (the ~1.2 ms step drop
  is unattributed); why the torch candidate is `inf` for 38 o_proj shapes; the `gemm_tuner.py` wrapper and
  `--compare --update_improved` for a measured per-shape before/after; reading the image's aiter commit and diffing it against
  5ce8f6218; a correctness run with the csvs.
- When the verdict could flip [inference]: a model whose hot decode GEMM (o_proj, MoE shared expert, lm_head) falls
  back to `torch` on a large share of the step — here the tuner microbench shows 1.1-2x per shape but the e2e gain was
  ~1 %; the time share of these shapes in the 43 ms step was not measured, so the gap between the two is not
  explained; a new GPU or image whose default heuristic is worse; a wider verify (more M values) or larger per-rank
  batch.
- Structural alternatives if it stalls: the lever is ~1 %; move to kernel work on the step's dominant ops
  (`pdx:decode-step-anatomy`, KF campaigns such as `handoff:kf-campaign-sparse-mla`), MTP width / draft precision
  (`pdx:mtp-depth`), or decode layout; for GEMMs outside `tgemm`, the owning backend's own tuning (triton configs,
  hipBLASLt offline tuning).
- Cheap analysis before a GPU run: read `get_config_file`, `update_config_files`, `get_GEMM_A16W16_config`,
  `getPaddedM` in the image's aiter (LSP/serena); group the fallback lines; run `check_tuned_csv.py --shapes` against
  the image's configs (does a sibling model's csv already cover you?); rank kernels in graph mode for the time share;
  search the aiter repo issues/PRs for your (N,K) and the fallback log string, e.g.
  `gh search issues --repo ROCm/aiter "not found tuned config"`, `gh search prs --repo ROCm/aiter "bf16_tuned_gemm"`,
  `gh search code --repo ROCm/aiter "<N>,<K>" path:aiter/configs` (none was searched on GLM-5.2; no aiter
  PR was filed for these csvs). The analysis makes the run unnecessary if the fallback shapes are a negligible share
  of the step, and decisive if a top-5 kernel is a `torch`-default GEMM.

## Related

- handoff:gemm-retune-prefill-bucketed (prefill side, bucket plan)
- handoff:tool-inprocess-step-bench (graph-mode kernel ranking of a decode step)
- handoff:kernel-profiling-overview (how to attribute kernel time under graphs)
- handoff:workset-glm52-decode (GEMM rows of the decode operator workset)
- pdx:aiter-gemm-retune (parent lever in the PD-AgentX handbook), pdx:kernels, pdx:decode-step-anatomy,
  pdx:mtp-depth, pdx:measurement-discipline, pdx:case-best-stack-llr37, pdx:best-stack-garble

## Sources

- Pack-up llrepro-k3-mtp (2026-10-26): README (aiter_retune), REPRODUCE "aiter GEMM retune", aiter_retune c96 / k3
  (untuned and tuned csvs, tune script).
- Pack-up llrepro-k3-fp8-gemm-mem (2026-10-27): README result table, REPRODUCE "Re-tuning the GEMMs", notes,
  results summary and per-run bneck (llr29, llr32, llr33, llr35), sites llr29/llr32/llr33/llr35, aiter_retune merged
  csv #1, ptpc csv #2 + untuned input + fallback-line extract + tune script.
- Tuner candidate files (c96, k3, ptpc `-o2` outputs, read 2026-11-02 for the torch-native rows).
- aiter source, local checkout 5ce8f6218: `aiter/jit/core.py`, `aiter/tuned_gemm.py`,
  `csrc/py_itfs_cu/gemm_common.cu`, `csrc/gemm_a16w16/{gemm_a16w16_tune.py,README.md}`, `aiter/utility/base_tuner.py`,
  `aiter/configs/model_configs/glm5_bf16_tuned_gemm.csv`.
- Teammate notes (second-hand): prefill-opt (2026-10-27) GEMM layer roles and garble bisect.
- Research group T9 notes and atoms (T9-retune-method, T9-aiter-config-merge, T9-duplicate-key-raise,
  T9-lookup-padded-m, T9-flydsl-catalog-skip, T9-tuner-defaults, T9-decode-csv1, T9-decode-csv2,
  T9-upstream-sibling-csv, T9-reharvest-triggers, T9-bf16-moe-untunable).
