# GEMM retune for a new model (harvest -> tune -> merge / mount -> verify -> A/B)

Current campaign procedure: [Hyperloom Forge and external AKLR KB](../../../../../forge-migration.md).
Use `agent-sys-kernel-forge` for new runs; historical tables retain original revisions.

Load this reference on the first PD runs of any new model on ROCm / aiter (the harvest is one grep of a log you already
have), and again whenever the operating point changes (MTP width, draft precision, TP / DP / EP / PP layout, chunk
size, image). It is the cheap, early kernel-level step; the expensive kernel work (profiling, operator worksets,
KernelForge) is in `references/kernel-profiling-and-optimization.md`.

What the method is: aiter's BF16 `a16w16` GEMM dispatcher (`aiter/tuned_gemm.py`) looks every GEMM up in a tuned table;
on a miss it runs a default (for the GLM-5.2 shapes: `torch` solution 0) and logs one line per (process, shape):
`shape is M:.., N:.., K:.. ... not found tuned config in ..., will use default config! using <lib> solution:<idx>`.
Those lines are exactly the shapes worth tuning. Tune them offline with aiter's own tuner in the serving image, mount the
result as a data file into `aiter/configs/model_configs/`, verify that it merged and engaged, then A/B one variable.
No engine change.

Transferability: workflow **[agnostic]** (any table-driven GEMM dispatcher with a padded-M fallback); file names, log
strings, merge / lookup / padding rules **[aiter specific]**, read at aiter `5ce8f6218` (re-read them in your image's
aiter); shapes and numbers **[specific]** (GLM-5.2-MXFP4, MI355X gfx950, cu_num 256). On other GPUs use the engine's own
GEMM tuning path (untested here).

Examples: `handoff:gemm-retune-decode` (decode exact-M retune that ran: csv #1 +0.9 %, csv #2 neutral) and
`handoff:gemm-retune-prefill-bucketed` (prefill bucket plan, not run) - kernel-level examples, published as
`kbk-gemm-retune-decode` / `kbk-gemm-retune-prefill-bucketed`; the PD-level lever is `handoff:aiter-gemm-retune`
(published `pdx-aiter-gemm-retune`). Task package: `gemm_retune` (kind `gemm_tuned_configs`).

All GLM-5.2 scores below use simulated MTP acceptance (timing only, no correctness claim).

---

## 1. When to do it, and what to expect

| situation | do |
|---|---|
| any new model, first PD run | grep both legs' logs for `not found tuned config` (a16w16 GEMM fallbacks) **and** `using 2stage default` (fused-MoE fallbacks, older aiter only: in aiter `5ce8f6218` a fused-MoE miss is silent, so 0 lines there is not coverage; see section 4b item 1); count lines and distinct (M,N,K) per (N,K) and fallback library; a zero a16w16 count is not coverage of quantized linears or experts (section 4b) |
| hot decode GEMM (o_proj, shared expert, lm_head, projections) on a `torch` default | exact-M decode retune: ~0.5-1.5 h of tuning on 4 spare GPUs for 10-65 shapes + a read-only mount |
| prefill GEMMs fall back (M = arbitrary chunk / extend length, thousands of shapes) | bucketed retune on aiter's padded-M buckets, **after** a 2-3 shape spot-check at M = chunk |
| operating point changed | re-harvest with `--exclude <earlier tuned csvs>`; tune only the new shapes |
| fallback shapes are a small share of the step, or the tuned kernel equals the default on the hottest shapes | skip the e2e A/B; keeping a neutral csv costs nothing at run time but is not a gain |

Priors from GLM-5.2: decode csv #1 (75 shapes) 47,014 -> 47,447 tok/s/chip (+0.9 %, n=1, inside the ~+-1 % replicate
spread) with the decode step p50 down on all four ranks (43.2-43.4 -> 41.9-42.2 ms); csv #2 (49 FP8-draft shapes)
-0.2 %; prefill exact tuning of 5 hot shapes at M 4096 / 8192 found the default kernel family already (< 0.3 %,
second-hand). A ~1 % lever on that model; a weak prior for yours (a dense or large-hidden model, or a model whose
default lands on a weak path, can differ).

## 2. The procedure

| step | command / knob | read | GLM-5.2 value |
|---|---|---|---|
| 0 pre-check | `grep -c "not found tuned config" <leg>.log`; `grep -c "using 2stage default" <leg>.log` (fused MoE; older aiter only, silent in `5ce8f6218`: use the section 4b item 1 collection pass there) | any lines at all; which (N,K); which MoE shapes | decode: 196 lines / 49 shapes before csv #2; prefill (llr45): 13,164 lines / 3,523 shapes / 6 (N,K), all `torch solution:0` |
| 1 harvest | `harvest_untuned.py <log> --out <dir> [--exclude <tuned csvs>]` (`handoff:gemm-retune-decode` `items/code/`; also writes `<prefix>_bf16_untuned_fmoe.csv` from the fused-MoE lines, section 4b); prefill census `untuned_parse.py`, `mk_untuned.py` (`handoff:gemm-retune-prefill-bucketed` `items/code/`) | per (N,K): M set, fallback lib | csv #2: 1024x6144 42 M, 6144x512 7 M |
| 1b bucket (prefill only) | `bucket_plan.py <untuned csv> --gl 1 --out bucket_gl1.csv`; `drop_known_keys.py bucket_gl1.csv bucket_gl1.new.csv <already tuned csvs>` | rows per bucket; overlap with existing csvs | 3,523 exact M -> 38 gl=1 rows (gl=0: 522) -> 22 after dedupe |
| 2 tune | `python3 csrc/gemm_a16w16/gemm_a16w16_tune.py --input_file <untuned> --tuned_file <name>_bf16_tuned_gemm.csv -o2 <prof> --mp 4 --libtype all --with-hipblaslt` in `${IMAGE}`, 4 free GPUs of the serving model | rc=0; tuned rows = input rows | 65 shapes: 166,095 candidate rows, ~1 h 20 min; 10 shapes ~34 min; 49 shapes 266,696 rows |
| 3 check | `check_tuned_csv.py --aiter-configs <aiter>/aiter/configs --mine <tuned> --shapes <untuned>` | file name ok, key overlap 0, duplicates 0, lookup tier per shape | overlap 0, duplicates 0; all harvested shapes `exact` |
| 4 mount | `-v <tuned>:<aiter>/aiter/configs/model_configs/<same name>:ro` on the leg's container; `AITER_CONFIG_GEMM_BF16` unset | - | a decode-only harness hook (`DECODE_MOUNT_EXTRA`); a prefill hook is a kit change |
| 5 verify | `grep "merge tuned file under model_configs/"` lists the file; `grep -c "not found tuned config"` -> 0 for tuned shapes; optional `AITER_LOG_TUNED_CONFIG=1` (per-hit lines, `found padded_M: <bucket>`) and `grep "not recognized by the current catalog"` (FlyDSL rows dropped) | engagement | llr35: 0 untuned BF16 GEMMs left |
| 6 A/B | one variable vs the parent run: score, qps, TPOT, **per-rank decode step p50 / p90** (prefill: TTFT, batch rate and step time per PP stage); replicate | see section 5 | - |

Cheap analysis first (no GPU): group the fallback lines; check whether an upstream sibling model's
`model_configs/*bf16_tuned_gemm*.csv` already covers your (N,K) (the check tool's lookup simulation answers it
offline); take a graph-mode kernel ranking of one step for the time share of each fallback shape
(`references/kernel-profiling-and-optimization.md` section 2); read the tuner's `-o2` file: the `torch` solution-0
candidate is the default you are replacing, so per-shape tuned-vs-default ratios come for free. Search upstream:
`gh search issues --repo ROCm/aiter "not found tuned config"`, `gh search prs --repo ROCm/aiter "bf16_tuned_gemm"`.
The analysis makes the run unnecessary if the fallback shapes are a negligible share of the step, and decisive if a
top-5 kernel is a `torch`-default GEMM.

Decision rule (guidance): keep if the merge line lists the file, the tuned shapes no longer log fallbacks, and the
per-rank step p50 is not worse; claim a score gain only beyond the replicate spread of the reference.

## 3. Decode exact-M vs prefill bucketed

| | decode | prefill |
|---|---|---|
| M | per-rank batch x verify tokens, plus the captured graph batch sizes: a small, stable set at a fixed operating point | the chunk / extend length: arbitrary between 1 and the chunk size |
| GLM-5.2 shape count | 75 (csv #1) and 49 (csv #2) | 3,523 distinct exact M over 6 (N,K) |
| tune | every harvested M exactly | one row per padded-M bucket (gl=1: next power of 2; 38 rows) |
| lookup used | `exact` tier; a decode M missing from the harvest (e.g. a new graph batch size) can still hit a gl=0 row (16 / 32 granularity), so the fallback count tells | gl=1 tier: a row at M = 2^k serves every M in (2^(k-1), 2^k] that has no exact or gl=0 row |
| main risk | duplicate keys with the image's or your other csvs; the shape set moving with MTP width / draft precision | a kernel best at 2^k can be worse at 2^(k-1)+1 (e.g. the M=8192 kernel at M=4100): spot-check boundary M first |
| boundary spot-check | not needed | put boundary M (just above 2^(k-1), mid, 2^k) of the 2-3 hottest classes into an untuned csv and run the tuner in benchmark-only mode (`-i <boundary csv> --run_config`, aiter README) once with and once without the bucket csv merged (not run on GLM-5.2) |
| GLM-5.2 status | ran: +0.9 % / -0.2 % | open: never tuned for buckets, never run end to end |

Distinct-M distribution of the five big prefill classes per gl=1 bucket: (256,512] 45-47, (512,1024] 53-55,
(1024,2048] 106, (2048,4096] 131, (4096,8192] 362 - most distinct M sit in the top bucket (chunk 8192), so the M=8192
rows are the ones to check first. Line counts are distinct shapes x ranks (one line per process and shape), not call
frequency: hotness needs a trace.

## 4. aiter facts the method relies on (code read, aiter `5ce8f6218`; re-read in your image)

| piece | location | behaviour |
|---|---|---|
| config env | `aiter/jit/core.py:135-138` `AITER_CONFIG_GEMM_BF16` | default `<aiter>/aiter/configs/bf16_tuned_gemm.csv` |
| config file list | `aiter/jit/core.py:348-374` `get_config_file` (`lru_cache`; model_configs scan at 351-372) | env unset: default csv + glob `configs/model_configs/*bf16_tuned_gemm*.csv` (names containing `untuned` skipped); logs `merge tuned file under model_configs/ and configs/ <files>`; **env set: only the env list, your mount is ignored** |
| merge | `aiter/jit/core.py:216-346` `update_config_files` (duplicate handling 285-321) | concat, dedup on the untuned-csv columns + `cu_num` + `gfx`; any duplicate key -> keep the lowest `us`, write it back into each source csv, raise `RuntimeError(... Please re-run.)`; merged table at `/tmp/aiter_configs/bf16_tuned_gemm.csv` |
| table load | `aiter/tuned_gemm.py:158-177` `get_GEMM_A16W16_config_` (`lru_cache(maxsize=1)`) | key `(gfx, cu_num, M, N, K, bias, dtype, outdtype, scaleAB, bpreshuffle)` |
| lookup | `aiter/tuned_gemm.py:205-298` `get_GEMM_A16W16_config` (`lru_cache(maxsize=4096)`; tier loop 221-222) | for `gl in [None, 0, 1]`: exact M, `get_padded_m(M,N,K,0)`, `get_padded_m(M,N,K,1)`; a FlyDSL hit is discarded if FlyDSL is unavailable or the kernel is not in the serving catalog (warning, next tier; 238-249); `AITER_LOG_TUNED_CONFIG=1` logs each hit |
| default on miss | `aiter/tuned_gemm.py:263-292` | `bpreshuffle` -> hipBLASLt on gfx942, else `asm` if bf16 in and N%64 == K%64 == 0 with bf16 / fp32 out; tiny-M skinny shapes -> `skinny` solution 2; else `torch` solution 0; logs the fallback line once per (process, shape) |
| hipBLASLt solution id | `aiter/tuned_gemm.py:454-473` | `solidx` passed through unchecked: tune and serve on the same image and GPU model |
| padded M | `csrc/py_itfs_cu/gemm_common.cu:13-41` `getPaddedM` | gl=0: round up to 16 (M <= 256) / 32 (<= 1024) / 64 (<= 4096) / 128; gl=1: next power of 2, but 8192 if M > 8192 and N > 4096 |
| tuner CLI | `csrc/gemm_a16w16/gemm_a16w16_tune.py` (400-416, 565-582, 950-985), `aiter/utility/base_tuner.py` (`--run_config` 1351-1390, 581-600) | `--tuned_file` default = `$GTUNE_TUNED` or the image's own `bf16_tuned_gemm.csv` (always pass it); shapes already in the output skipped unless `--all`; `--libtype all` = asm, flydsl, skinny, torch, triton, opus; hipBLASLt only with `--with-hipblaslt`; `--compare --update_improved` (min improvement 3 %), `--errRatio` (default 0.05), `-o2`; `--run_config <tuned csv>` benchmarks only the shapes IN that csv |

GEMMs outside aiter `tgemm` (on GLM-5.2: a Triton `q_b_proj`, an aiter hgemm `qkv_a`) and split-K / GSU tails never
log a fallback: absence of lines is not coverage.

### 4b. Fused MoE and quantized GEMMs

MoE can be the largest kernel class of an MoE model's step (GLM-5.2: MXFP4 MoE 27.4 % at bs 4 / rank, 24.6 % at
weighted bs 8-14, `references/kernel-profiling-and-optimization.md` section 3), and it does not go through the a16w16
table above.

1. **Fused-MoE fallbacks log a different line, or none**: the older aiter in the GLM-5.2 serving image prints
   `using 2stage default for (<gfx>, <cu_num>, token, model_dim, inter_dim, expert, topk, <ActivationType...>, ...)`.
   `harvest_untuned.py` parses it into `<prefix>_bf16_untuned_fmoe.csv` (the original GLM-5.2 regex hard-coded
   `'gfx950', 256`; the shipped tool matches any gfx / cu_num). In aiter `5ce8f6218` a fused-MoE table miss is silent
   (`aiter/fused_moe.py` ~l.1847-1880: `cfg is None` -> default heuristics, no log line), so 0 lines there is not
   coverage. To list the misses on such an image, run one collection-only pass with `AITER_ONLINE_TUNE=1`: each missed
   key is appended to `untuned_fmoe.csv` next to the active `tuned_fmoe.csv` (and the tuner is run inline), or compare
   the routed (token, model_dim, inter_dim, expert, topk, dtypes) keys with `tuned_fmoe.csv` by hand.
   Lookup (code read in the KF MoE campaign, aiter in the KF image; same rule in `5ce8f6218` `aiter/jit/core.py:173-176,
   348-374`): `fused_moe` -> `_fused_moe_impl` -> `get_2stage_cfgs(get_padded_M(M), ...)` in `tuned_fmoe.csv` (env
   `AITER_CONFIG_FMOE`), with `model_configs/*tuned_fmoe*.csv` merged in when the env is unset; GLM-5.2 MXFP4 decode
   shapes hit FlyDSL rows at padded M 256 / 512 (`handoff:kf-campaign-moe-mxfp4`). A fused-MoE retune is therefore keyed
   on padded M (bucketed, not exact-M), and the mount route is the same `model_configs/` merge as for a16w16.
   Tuner = `csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py -i <untuned_fmoe.csv> -o <tuned_fmoe.csv> -o2 <profile>`
   (code read, `5ce8f6218` `aiter/fused_moe.py:1815`; not run on GLM-5.2 except the BF16 draft attempt below).
2. **GLM-5.2 result**: the BF16 E=257 draft MoE produced 0 stage-1 tasks in the BF16 fused-MoE tuner (not tunable);
   the route taken was an FP8 draft (change the dtype instead of tuning), which then produced the csv #2 a16w16 shapes.
3. **Quantized linears and experts are served from tables other than `bf16_tuned_gemm`** (experts: `tuned_fmoe.csv`,
   code read, item 1; quantized dense linears: [inference from the config names; not code-read]): an FP8 / MXFP4 model can show 0 `not found tuned config` lines while its quantized GEMMs and
   experts run on defaults. A zero a16w16 count is not coverage. Its BF16 remnants still use the a16w16 table (the
   FP8 draft added 49 a16w16 shapes on GLM-5.2).
4. **See which tables exist**: list `<aiter>/aiter/configs/*tuned*.csv` and `<aiter>/aiter/configs/model_configs/` in
   your image, and grep the leg log for each table's miss / default line before concluding nothing needs tuning.

## 5. Results (GLM-5.2)

Decode stack: 4+4 cross-node PD, prefill PP4 x TP1 chunk 8192, decode TP4 / DP4 DP-attention, EAGLE 3/1/4 with
`SGLANG_SIMULATE_ACC_LEN=2.99`, C96, AgentX 3600 s, single runs.

| run | change | reference | score | delta | decode step p50 per rank (ms) | status |
|---|---|---|---|---|---|---|
| llr32 | + csv #1, 75 shapes | llr29 47,014 | 47,447 | +0.9 % | 43.2-43.4 -> 41.9-42.2 | kept, n=1 |
| llr35 | + csv #2, 49 FP8-draft shapes | llr33 47,957 | 47,843 | -0.2 % | 42.7-42.8 -> 42.1-42.6 | neutral, kept (0 fallbacks left) |
| llr35r | replicate | llr35 47,843 | 47,950 | +0.2 % | - | replicate |

What the tuner chose (isolated microbench from the tuner's `-o2` files, not graph mode, not weighted by calls): decode
`o_proj` 6144x16384, 57 rows, hipBLASLt 53 / FlyDSL 4, torch-native / tuned 1.14 summed over the 19 shapes with a valid
torch time (38 shapes had `us=inf` for torch, cause not established); q_a + kv_a 2624x6144 1.15; indexer weights_proj
32x6144 FlyDSL split-K 1.95; indexer wq_b 4096x2048 1.18; csv #2 1024x6144 1.30, 6144x512 1.17. One csv #2 row kept
`torch` as the winner: tuning such a shape only silences the fallback line. The ~1.2 ms step drop is unattributed (no
per-kernel trace before / after), and the gap between 1.1-2x per shape and ~1 % e2e is not explained (time share of
these shapes in the 43 ms step not measured).

Upstream sibling csv: aiter `5ce8f6218` `glm5_bf16_tuned_gemm.csv` has gfx950 rows for 2624x6144, 32x6144 and 4096x2048 at
M {1,2,4,8,16,32,48,64,128,256,16384} and none for 6144x16384; csv #1's three small classes start exactly at M 264,
just above that coverage.

Prefill (second-hand unless stated): a teammate's exact tune of 5 hot TP1 shapes x M {4096, 8192} picked the same
hipBLASLt MT256x256x64 family as the default for o_proj, gate_up and wq_b; at M=8192 tuned vs in-trace untuned us:
o_proj 1,045 vs 968, gate_up 1,587 vs 1,660, q_a+kv_a 228 vs 250, wq_b 112 vs 110, weights_proj 21 vs 20 -> < 1 ms per
stage per step (< 0.3 %), so no e2e (mixed microbench / trace sources). The bucket plan (38 -> 22 rows, ours,
computation) was never run. On the stack the shapes came from, the replicate pair llr45 / llr45r scored 42,186 /
37,919 (-10 %): a sub-percent GEMM effect is not measurable from one score.

Correctness: no dedicated run with the csvs; in a teammate's garble bisect a `no-gemmcsv` variant still garbled while a
clean K3 stack without the csv was clean, so the csv is not isolated as a cause either way (second-hand). The tuner's
`--errRatio` is the only per-kernel numeric gate.

## 6. Traps

1. **Duplicate keys raise at start-up** after aiter rewrites the source csvs (all models' `*bf16_tuned_gemm*` files are
   merged; 12 model csvs in `5ce8f6218`). Run the check tool against the image's configs and every other csv you mount
   on the same leg. With a `:ro` mount the write-back to your own file would fail first (inference, not run). On
   GLM-5.2, 6 of the 38 prefill bucket rows equal decode csv #1 keys.
2. **`AITER_CONFIG_GEMM_BF16` set** turns the `model_configs/` scan off: the mount is silently unused. The file name
   must contain `bf16_tuned_gemm` and not `untuned`.
3. **Verify by the merge line**, not by the fallback line's path (it names `/tmp/aiter_configs/bf16_tuned_gemm.csv`).
4. **Same image + same GPU model for tune and serve** (gfx and cu_num in the key; FlyDSL rows dropped if the serving
   catalog lacks the kernel; hipBLASLt `solidx` unchecked).
5. **Restart after changing a csv** (per-process `lru_cache`; the merged file lives in the container's
   `/tmp/aiter_configs/`).
6. **The shape set moves** with MTP width (K5 -> K3 added 10 new M on 6144x16384), draft precision (FP8 draft added
   49 shapes), layout (PP4 x TP1 put the full 24576x6144 gate_up on one GPU), chunk size (above 8192 the
   `M > 8192 and N > 4096 -> 8192` rule applies) and image: re-harvest with `--exclude`.
7. **Mounting the decode csv on the prefill leg changes prefill kernels too**: exact / gl=0 lookups hit decode rows for
   prefill M in the same range before any gl=1 bucket (inference from the lookup order).
8. **~1 % effects**: one run is inside the noise; read per-rank step p50; all runs are simulated-acceptance timing runs.
9. **Publication**: mounted GEMM csvs were read as not allowed in an upstream-image-only publication (second-hand rule
   reading); the route there is an aiter PR (none was filed for the GLM-5.2 csvs).
10. **Non-root container**: aiter's start-up re-merge into a root-owned `/tmp/aiter_configs` fails. Mount a writable
   byte-for-byte copy of the image's `/tmp/aiter_configs` (`handoff:sweep-tp8-ep8-vs-ep1`; an empty dir silently changes
   kernel selection). Do not set `AITER_CONFIG_GEMM_BF16` / `AITER_CONFIG_FMOE` to a pre-merged file as the KF MoE
   campaign did for its kernel driver: that skips your `model_configs/` mount (trap 2). Verify by the merge line.

## 7. Open items

- Replication of decode csv #1; a per-kernel graph-mode trace before / after; why the torch candidate is `inf` for 38
  o_proj shapes; `gemm_tuner.py` wrapper and `--compare --update_improved`; a diff of the image's aiter against
  `5ce8f6218`; a correctness run with the csvs.
- Prefill: the boundary spot-check, the 22-row bucket tune, a prefill-leg mount hook, an e2e A/B with replicates and
  per-stage histograms; gl=0 (522 rows) vs gl=1 granularity.
- Flip conditions [inference]: hot decode GEMMs on `torch` defaults that are a large share of the step; dense or
  large-hidden models where linear layers dominate the prefill step; a smaller chunk (more weight in the 512-2048
  buckets); a new GPU or image with a weaker default heuristic.
- Structural alternatives if it stalls: per-M-range GEMM backend choice, fusing small GEMMs into neighbours, FP8
  linears (leave the a16w16 table altogether), or kernel work on the step's dominant ops
  (`references/kernel-profiling-and-optimization.md`).
