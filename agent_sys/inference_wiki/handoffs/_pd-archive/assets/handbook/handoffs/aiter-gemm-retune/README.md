# Retune untuned GEMM shapes harvested from the live log

## Purpose

What it is: a data-driven kernel-config workflow. The GEMM library (here aiter's BF16 `a16w16` dispatcher) logs every
(M, N, K) it has no tuned entry for ("not found tuned config ... will use default config! using <lib> solution").
We harvest those lines from the engine log of a real benchmark run at the operating point, turn them into the tuner's
untuned-shape csv, tune the shapes offline on spare GPUs with the library's own tuner, mount the tuned csv read-only
into the library's per-model config directory, and verify in the next run's log that the file was merged and that the
fallback lines are gone.

When it applies: any engine whose GEMMs go through a table-driven dispatcher with a fallback heuristic (aiter on ROCm;
the same idea applies to other tuned-config tables). It matters most where a few hot shapes dominate the step: on a PD
decode leg M is the per-rank batch size times the speculative verify width, so the shape set is small (tens of
shapes) and stable at a fixed operating point. On a prefill leg M is the chunk length, which is arbitrary, so the
shape set is thousands of exact M values and only bucketed tuning can cover it.

Transferability: **[aiter specific, workflow agnostic]**. File names, the log string, the merge directory and the
duplicate-key behaviour are aiter facts; the loop (harvest at the real operating point -> tune offline -> mount ->
verify engagement -> one-variable A/B) is model- and library-agnostic.

Takeaway for a new model: it is cheap (about 1 h of tuning on 4 spare GPUs for 50-65 shapes, no engine change) and
low-risk, but on GLM-5.2 it was a small lever. The first decode csv (75 shapes, incl. the decode `o_proj`
N=6144 K=16384 that fell back to torch) gave 47,447 vs 47,014 tok/s/chip (+0.9 %, single run, inside the ~+-1 % noise
band) with a consistent decode step p50 drop 43.3 -> 42.1 ms; the second csv (49 shapes that appeared only once the
draft experts became FP8) was neutral (-0.2 %). Re-harvest after every change of verify width, draft quantization or
parallel layout, because each changes the shape set. For prefill, check first whether tuned kernels differ from the
library's default choice at all: a teammate tuned the five main prefill shapes at M = 8192/4096 and got the same
hipBLASLt kernel family, < 1 ms per stage per step (< 0.3 %).

## Tree position

- Parent handoff: `kernels` (Kernels and kernel configs). Ancestors: `kernels` -> `root`.
- Child handoffs: none (leaf).
- Sub-items covered inline: none declared in the tree; the sections below cover the decode csv #1, the decode csv #2
  (FP8-draft shapes), the prefill shape harvest and the bucketed-retune question, the MoE tuner dead end, and the
  per-shape backend mix.
- Cross-links (tree edges): none declared. Related nodes worth reading with it: `draft-quantization` and `mtp-depth`
  (both changed the decode GEMM shape set), `kernel-profiling-graphs` (how to attribute GEMM time under graphs),
  `noise-replicates` (why +0.9 % is unresolved), `case-best-stack-llr37` (both csvs are part of the best stack).

## How to run

Knobs (no engine flag; data files only, see `items/command`):

| knob | value used | meaning |
|---|---|---|
| tuned csv mount | `<model>_dpa_bf16_tuned_gemm.csv` (75 rows) and `<model>_ptpc_bf16_tuned_gemm.csv` (49 rows) -> `/sgl-workspace/aiter/aiter/configs/model_configs/<same name>:ro` (decode container only) | aiter merges every `*bf16_tuned_gemm*.csv` in `model_configs/` (name must not contain `untuned`) with its default table at start-up |
| `AITER_CONFIG_GEMM_BF16` | keep unset | if set, aiter uses only that file list and skips the `model_configs/` scan (the mounted csv silently does nothing) |
| tuner | `python3 csrc/gemm_a16w16/gemm_a16w16_tune.py --input_file <untuned> --tuned_file <tuned> -o2 <prof> --mp 4 --libtype all --with-hipblaslt` (inside the same image, `-w <aiter root>`) | candidates from hipBLASLt, FlyDSL, asm and torch; picks the fastest per shape |
| harvest | `items/code/mk_untuned.py <decode log> <out dir>` | parses the aiter fallback lines (and fused-MoE "2stage default" lines) into the tuner input csvs |

Procedure (a guide, not a checklist; adapt the order to what you already have):
0. Analyse before spending GPU hours (see "Open directions" for the code paths and logs): from an existing log and a
   trace, estimate how much of the binding stage's step the fallback shapes can save. The decode pass is cheap
   (~1 h on spare GPUs) and can go straight to step 1; a prefill campaign or a new tuning target is the costly case.
1. Run the benchmark at the target operating point (same concurrency, MTP width, draft precision, parallel layout) and
   keep the full engine log of the leg you want to tune.
2. Count and group the fallback lines: `items/code/untuned_parse.py <log>` prints, per (N, K, out dtype, preshuffle),
   the M values and the fallback library. Decide whether the leg is worth it (decode: tens of shapes; prefill: see
   step 8).
3. Build the tuner input: `items/code/mk_untuned.py <log> <dir>` -> `decode_bf16_untuned_gemm.csv`
   (columns `M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle`) and `decode_bf16_untuned_fmoe.csv`.
4. Tune offline on free GPUs of the same GPU model and the same image (cu_num is part of the key; ours: gfx950,
   cu_num 256). About 1 h for 50-65 shapes with `--mp 4`.
5. Check that no tuned key `(gfx, cu_num, M, N, K, bias, dtype, outdtype, scaleAB, bpreshuffle)` overlaps the image's
   own `aiter/configs/*bf16_tuned_gemm*.csv` or another mounted csv (we had 0 overlap). A duplicate key makes aiter
   raise at start-up (after rewriting the source files to the best row).
6. Mount the tuned csv read-only into `aiter/configs/model_configs/` of the engine container of that leg only.
7. In the next run's log check (a) the line `merge tuned file under model_configs/ and configs/ ...<your file>`,
   (b) the count of `not found tuned config` lines (target 0 for the tuned leg), then compare score, qps, TPOT and
   decode step p50/p90 against the parent run (one variable).
8. Prefill: expect M = every chunk length up to the chunk size. Exact-M tuning does not pay here. First tune two or three of the
   hottest shapes at the largest M and compare with the default kernel; only if the tuned kernel differs and is
   faster, tune the bucket representatives that aiter's padded-M lookup will hit: with the gl=1 rule read below,
   M = 512, 1024, 2048, 4096, 8192 (plus powers of 2 below 512 if small chunks matter) per hot (N, K), i.e. about
   5 rows per (N, K) instead of thousands (see "Watch out").
9. Re-harvest after any change of MTP depth/width, draft quantization or TP/PP/DP layout.

Decision rule: keep the csv if the merge line is present, fallback lines are gone and decode step p50 does not get
worse; treat the score delta as unresolved unless it exceeds the replicate spread (~1-2 % here). Keeping a neutral csv
is acceptable (it removes fallbacks and costs nothing at run time) but do not count it as a gain. The checks in step 7 are a minimum bar for "the csv is engaged"; polishing beyond
that (extra rows for shapes that never appear, cosmetic csv cleanup) costs tokens and buys nothing.

## Result

Score = AgentX 3600 s `request_metrics.throughput.per_gpu.total_tput_tps` (tok/s/chip, 8 GPUs). Topology for all
decode rows: 4+4 cross-node PD, prefill `<prefill-node>` 4 GPUs PP4 x TP1 chunk 8192, decode `<decode-node>` 4 GPUs
TP4 / DP4 DP-attention, EAGLE 3/1/4 (K3) with `SGLANG_SIMULATE_ACC_LEN=2.99` (simulated acceptance: timing only, no
correctness claim), C96, one A1 run each. Run ids: llr29 = K3 + FP8 draft stack; llr32 = llr29 + csv #1;
llr33 = llr32 + decode mem 0.95; llr35 = llr33 + csv #2; llr35r = replicate of llr35.

| run | change vs reference | reference | score | delta | qps | TPOT ms | decode step p50 ms | TTFT p50/p90 s | date | status | evidence |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llr32 | + csv #1, 75 decode shapes (65 from a K5 C96 run + 10 M values only K3 hits, M 80-256 on N=6144 K=16384) | llr29 47,014 (qps 3.063, TPOT 14.9, step 43.3, TTFT 5.17/15.25) | 47,447 | +0.9 % | 3.104 | 14.7 | 42.1 (per rank 41.9-42.2) | 5.15 / 14.65 | 2026-10-26 | kept | experiment, n=1 |
| llr35 | + csv #2, 49 shapes that appear only with the FP8 draft (N=1024 K=6144, N=6144 K=512) | llr33 47,957 (qps 3.114, step 42.75) | 47,843 | -0.2 % | 3.125 | 14.8 | 42.3 | 4.92 / 13.50 | 2026-10-26 | neutral, kept in stack (0 fallback lines left) | experiment, n=1 |
| llr35r | replicate of llr35 | llr35 47,843 | 47,950 | +0.2 % | 3.126 | 14.7 | 42.3 | 4.96 / 12.92 | 2026-10-27 | replicate | experiment |

Noise band: the llr35/llr35r pair differs by 0.2 %; the campaign's replicate policy puts replicates on the same 4+4 cross-node stack at
+-0.8-1.6 % (C80) and +-1 % (C104), so the +0.9 % of csv #1 is not resolved by the score alone. The decode step p50
moved on all four ranks (43.2-43.4 -> 41.9-42.2 ms), which is the more consistent signal. In the step budget of this
stack (55.3 ms at llr24 -> 42.3 ms at llr35), the GEMM retune accounts for -1.2 ms (K3 -10.7, draft FP8 -1.3).
Both csvs are in the best stack (llr37 = this stack at C104, 48,204 mean of 3).

What the tuner chose (from the tuned csvs):

| csv | rows | (N, K) classes: rows, M range | libraries chosen |
|---|---|---|---|
| #1 (decode, K5 C96 + K3) | 75 | 6144x16384 (decode `o_proj`): 57, M 1-384; 2624x6144: 6, M 264-384; 32x6144: 6, M 264-384; 4096x2048: 6, M 264-384 | hipBLASLt 59, FlyDSL 16 |
| #2 (decode, FP8 draft) | 49 | 1024x6144: 42, M 4-1024; 6144x512: 7, M 640-1024 | FlyDSL 29, hipBLASLt 17, asm 2, torch 1 |

The fallback for csv #2 shapes was logged as `using torch solution:0` (196 lines in the fallback-line extract of the llr32 decode log,
e.g. M:256 N:1024 K:6144 during graph capture).

Other findings in scope:

| item | value | date | status | evidence |
|---|---|---|---|---|
| aiter fused-MoE tuner on the BF16 draft MoE (E=257, no quant) | no candidate kernels (stage-1 tasks 0) -> not tunable; the route taken was the FP8 draft | 2026-10-26 | rejected | experiment |
| Prefill harvest, PD PP4 x TP1 prefill, garble-free stack C104 (llr45) | 13,164 fallback lines, 3,523 distinct (M,N,K), all bf16 in/out, no bias; (N,K) = 32x6144 (697, M 281-8192), 2624x6144 (701, M 281-8192), 4096x2048 (697, M 281-8192), 6144x16384 (713, M 1-8192), 24576x6144 (713, M 1-8192), 28672x512 (2, M 664-666) | 2026-10-28 | open (bucketed retune planned, not run) | experiment |
| Prefill harvest, aggregated TP4 + DP4-attention run (a6b, v0.5.21, C64) | 5,542 distinct (M,N,K); (N,K) 32x6144, 2624x6144, 4096x2048 (M 257-8192), 6144x16384 (M 1-8192), 28672x512 (5 M) | 2026-10-16 | info | second-hand (teammate) |
| Teammate exact tuning of 5 prefill shapes (o_proj 6144x16384, dense gate_up 24576x6144, q_a+kv_a 2624x6144, indexer wq_b 4096x2048, weights_proj 32x6144) x M 8192/4096 | same hipBLASLt MT256x256x64 family as the default; M=8192: o_proj 1,045 us (untuned in trace 968), gate_up 1,587 (1,660), q_a+kv_a 228 (250), wq_b 112 (110), weights_proj 21 (20); < 1 ms per stage per step (< 0.3 %), inside the +-0.6 % C104 replicate spread -> no e2e run | 2026-10-27 | rejected | second-hand (teammate) |
| Teammate estimate of the prefill GEMM tuning ceiling | 1-3 % of total time (GEMM ~25 % of a prefill step x prefill ~46 % of time x 10-30 % kernel speedup); a later teammate note put the ceiling at ~1-2 % of prefill compute | 2026-10-19 / 10-27 | open | inference (second-hand) |
| Decode op breakdown, decode-bench tool (rank 0, B=4/rank, ISL 110,000, EAGLE 5/1/6, graph ON, 10-08 image) | `o_proj` [24,16384]x[16384->6144] via aiter -> aten::mm launches a hipBLASLt MT256x32x128 kernel (2,779.4 us, 8.4 %) plus a `PostGSU16` reduction tail (514.2 us, 1.6 %), 78 calls each; `q_b_proj` runs a triton `_gemm_a16_w16` (1,358.1 us), `qkv_a` an aiter hgemm (821.2 us) | 2026-10-08 | info | experiment, n=1 |

## Environment

See `items/env/environment.md`. Short form: 8 x AMD Instinct MI355X (gfx950, cu_num 256) per node; `${IMAGE}`
(SGLang v0.5.22-based ROCm image + local patches; aiter as shipped in the image); tuning on `<tuning-node>` (4 free
GPUs, same image); InferenceX AgentX client `918524ff94045b3f091115f1051c22a8588edf2b`, 3600 s.

## Watch out

- Simulated acceptance (`SGLANG_SIMULATE_ACC_LEN`) makes these runs timing-only; the stack they sit in garbles under
  real acceptance (see `best-stack-garble`). The csvs themselves do not change numerics beyond kernel choice, but no
  correctness run was done with them.
- Both decode results are single runs; +0.9 % is inside the replicate spread. Read decode step p50 per rank, not the
  score alone.
- The shape set depends on the verify width (K5 -> K3 added 10 new M values), on the draft quantization (FP8 draft
  added 49 shapes on new (N, K) classes) and on the parallel layout (TP1 PP4 prefill adds 24576x6144 vs TP4).
  Re-harvest after each such change.
- Duplicate keys across the mounted csvs and the image csvs make aiter raise at start-up; in the aiter code we read
  (a local aiter checkout, not verified to equal the image copy) it first rewrites the source csvs to the best row,
  then raises. Deduplicate before mounting (our files had 0 overlap).
- Setting `AITER_CONFIG_GEMM_BF16` disables the `model_configs/` scan; a csv whose name contains `untuned` is ignored.
- The merged table is written to `/tmp/aiter_configs/bf16_tuned_gemm.csv` inside the container; the fallback log
  line names that file, not your mounted file. Verify via the "merge tuned file under model_configs/" line.
- Tune on the same GPU model and image: the key includes gfx and cu_num, and the library candidates depend on the
  image's hipBLASLt / FlyDSL builds.
- A second 4-GPU job on the tuning node (other half busy) failed with `hipIpcGetMemHandle failed: invalid argument`
  in an RCCL server attempt; cause not investigated (not the tuner itself).
- Prefill lookup (padded M). Two teammate code reads (second-hand) described it differently: (a) exact M, then
  `get_padded_m(M, N, K, gl)` with gl=0 (104 buckets) and gl=1 (5 buckets 512..8192, so 4 x 5 = 20 shapes would cover
  every prefill GEMM); (b) exact M, then M padded to 128, then the next power of 2 (one M = 8192 row covers
  4097-8192). Our own code read of a local aiter checkout (5ce8f6218, `csrc/py_itfs_cu/gemm_common.cu` `getPaddedM`;
  not verified to equal the image copy): lookup order exact M -> gl=0 -> gl=1; gl=0 rounds M up to a multiple of 16
  (M <= 256), 32 (<= 1024), 64 (<= 4096) or 128 (above); gl=1 rounds M up to the next power of 2 (M > 8192 with
  N > 4096 maps to 8192). For M 257-8192 that gives 104 gl=0 buckets and 5 gl=1 buckets (512, 1024, 2048, 4096, 8192),
  so both teammate readings are consistent with this code ((b) describes the M > 4096 range). A tuned row at
  M = 2^k therefore serves every M in (2^(k-1), 2^k] that has no finer row. Re-read `getPaddedM` in your image before
  planning bucket tuning.
- Several GEMM backends serve one layer (hipBLASLt with a split/GSU tail, triton, aiter asm hgemm); list which backend
  each hot shape takes before tuning, and count split-K / GSU tails as part of the GEMM.
- Open: prefill bucketed retune (not run); whether csv #1's gain survives replication.

## Open directions

GLM-5.2 results here are priors, not rules.
- **Not tried / not isolated on GLM-5.2**: replication of csv #1 (+0.9 %, n=1); a per-kernel trace before/after (why
  the step dropped 1.2 ms is not established); the prefill bucketed retune (planned as item 3 of the 10-28 next plan,
  not run); any correctness run with the csvs (all runs used simulated acceptance); the BF16 draft MoE (no tuner
  candidates, sidestepped by the FP8 draft, not tuned); triton / aiter hgemm shapes that never log a fallback
  (`q_b_proj`, `qkv_a`) and split-K / GSU tails are outside this workflow.
- **When the verdict could flip (inference)**: a model or layout whose hot decode GEMM falls back to torch/default on
  a large share of the step (on GLM-5.2, csv #1, 57 of whose 75 rows were the o_proj fallback shapes, coincided with a 1.2 ms drop of a 43 ms step; per-kernel attribution not measured); a prefill-bound stack (the
  garble-free GLM-5.2 stack was prefill-bound at C104) where prefill GEMM is a larger share than the teammate's
  1-3 % estimate; a different GPU/image whose default heuristic picks a worse kernel family than tuning (on GLM-5.2
  the tuned prefill kernels were the same MT256x256x64 family, < 0.3 %).
- **If this lever stalls**: it is a ~1 % lever; re-diagnose the binding stage (`bottleneck-history`) and move to
  structural options: P:D ratio / instance count or DEP decode (`shape-pd-ratio-instances`, untested here), decode
  layout (`decode-dpa-vs-dcp`), prefill parallelism (`prefill-pp4-tp1`), MTP width and draft precision (`mtp-depth`,
  `draft-quantization`, larger step wins), or decode kernels (`kf-decode-overlay`, `moe-kernel-roofline`).
- **Cheap analysis before a GPU run**: read aiter `aiter/tuned_gemm.py` `get_GEMM_A16W16_config`, `get_padded_m` /
  `getPaddedM` (`csrc/py_itfs_cu/gemm_common.cu`) and `aiter/jit/core.py` `get_config_file` / `update_config_files`
  in the image's copy (LSP/serena); count and group the fallback lines with `items/code/untuned_parse.py`; take a
  graph-mode kernel ranking (`kernel-profiling-graphs`) to see each hot shape's backend and time share. Upstream: no
  aiter/sglang issue or PR was searched for this lever on GLM-5.2; the nearest tuned-table precedent is Infera
  PR #209 item 5 (MLA bmm per-M configs: 1.2-2.9x in a microbench, A-28 e2e neutral), so search the aiter repo for
  the fallback log string and tuned-csv changes for your shapes before tuning (suggestion). Unnecessary if the
  fallback shapes are a small share of the binding stage or a tuned kernel equals the default family on 2-3 hot
  shapes; decisive (worth the e2e A/B) if a hot shape falls back to torch and the step p50 per rank is the metric.

## Mechanism (evidenced)

- aiter BF16 dispatch (code read, local aiter checkout 5ce8f6218; image copy not diffed): `get_GEMM_A16W16_config`
  looks up `(gfx, cu_num, padded_M, N, K, bias, dtype, otype, scaleAB, bpreshuffle)` for `gl in [None, 0, 1]`
  (exact M first, then `get_padded_m(M, N, K, gl)`: gl=0 rounds M up to 16/32/64/128 by M range, gl=1 to the next
  power of 2, per `getPaddedM` in `csrc/py_itfs_cu/gemm_common.cu`); on a miss it logs `not found tuned config ... using <libtype>
  solution`. The config loader globs `aiter/configs/model_configs/*bf16_tuned_gemm*.csv` (skipping names containing
  `untuned`) only when the env override is unset, logs `merge tuned file under model_configs/ and configs/ <files>`,
  and writes the merged table under `/tmp/aiter_configs/`.
- Why the decode step got faster: not established beyond "the fallback shapes now use tuned kernels"; no per-kernel
  trace was taken before/after.

## Sources

- pack-up llrepro-k3-mtp (2026-10-26): REPRODUCE "aiter GEMM retune", notes, aiter_retune (harvest scripts, c96 and
  k3 untuned/tuned csvs, tune script).
- pack-up llrepro-k3-fp8-gemm-mem (2026-10-27): README result table and decode-state section, REPRODUCE
  "Re-tuning the GEMMs for a new config", notes, results summary and per-run bneck, sites llr32/llr35, aiter_retune
  (merged csv #1, ptpc csv #2, fallback log extract, tune script).
- pack-up llrepro-garblefree-sweep (2026-10-28): README, analysis prefill_untuned_gemm.llr45.
- patch inventory (2026-10-27): INDEX A01, config findings.
- optimization ledger (rows A-32, A-35, section D/F), campaign debug ledger (10-26 .. 10-27 entries).
- teammate notes: aggregated TP4/DPA4 study (2026-10-15/19, "prefill bf16 GEMM tuning preparation"); prefill-opt
  (2026-10-27, "prefill GEMM tuning result" and "GEMM tuning only covered decode").
- decode-side shape study (2026-10-08), kernel table of the graph-ON decode-bench run.
- aiter source (local checkout 5ce8f6218): `aiter/tuned_gemm.py` `get_GEMM_A16W16_config`, `aiter/jit/core.py`
  `get_config_file` / `update_config_files`.
