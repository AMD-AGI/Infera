# Prefill GEMM retune by padded-M buckets: 3,523 untuned exact-M shapes -> 38 gl=1 tuner rows (GLM-5.2, plan, not run)

**Tags** `scope:di` `goal:max-tput` `kind:handoff` `stage:p` `bottleneck:kernel` `method:gemm-tuning` `method:bucketed-padded-m` `evidence:historical-plan` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Source** Infera Knowledge handoff `gemm-retune-prefill-bucketed` from the original `gemm_retune` task package (draft, historical).

## Purpose

This handoff is the **prefill** half of the aiter BF16 (a16w16) GEMM retune method (the decode half, which ran and
was measured, is handoff:gemm-retune-decode; the PD-AgentX view is pdx:aiter-gemm-retune). It shows how to size and
prepare a retune when the GEMM M dimension is the prefill chunk / extend length, i.e. arbitrary between 1 and the
chunk size, so that exact-M tuning (the decode recipe) does not scale.

What exists (status `open`: planned, sized, never tuned for buckets, never run end to end):

| Item | Value | Evidence |
|---|---|---|
| Harvest | llr45 prefill log (llr45 = a GLM-5.2 4+4 PD run, prefill PP4 x TP1, chunk 8192, C104, "garble-free" settings: prefill PP comm overlap off, decode custom all-reduce off): 13,164 `not found tuned config` lines, **3,523 distinct (M,N,K)**, 6 (N,K) classes, every line `using torch solution:0` | experiment (log grep) |
| Bucket plan | `items/code/bucket_plan.py` mirrors aiter `getPaddedM`: **gl=1 -> 38 tuner rows**, gl=0 -> 522 rows | computation on the harvest |
| After dedupe | 38 -> **22 new rows** once the 10 rows a teammate already tuned (M 4096/8192) and the 6 small-M rows already in decode csv #1 are removed (`items/code/drop_known_keys.py`) | computation |
| Teammate exact tuning | 5 hot TP1 shapes x M {4096, 8192}: for o_proj, gate_up and wq_b the tuner picked the hipBLASLt MT256x256x64 family, the same as the default heuristic (q_a+kv_a: hipBLASLt MT224x256x64 / MT256x192x64; weights_proj: FlyDSL split-K); at M=8192 tuned vs untuned-in-trace us: o_proj 1,045 vs 968, gate_up 1,587 vs 1,660, q_a+kv_a 228 vs 250, wq_b 112 vs 110, weights_proj 21 vs 20 -> < 1 ms/stage/step (< 0.3 %) -> no e2e | **second-hand** |
| e2e | none | - |

Transferability: [agnostic] for the method (any engine whose GEMM dispatcher is table-driven with a padded-M
fallback; any model whose prefill M varies); [specific] for the shape list and numbers (GLM-5.2-MXFP4, PP4 x TP1,
chunk 8192, aiter as read at 5ce8f6218).

Takeaway for a new model: run the fallback harvest on the prefill leg too (it is free: one grep of the log you
already have). If the prefill GEMMs fall back to `torch` and GEMMs are a large share of the prefill step, collapse the
exact-M list onto the library's padded-M buckets (tens of rows, about the cost of a decode retune), dedupe, and
**first** spot-check 2-3 hot shapes: on GLM-5.2 the tuner did not find a better kernel family than the default at
M=8192, which is why this was never run. Treat the GLM-5.2 "<0.3 %" as a prior for that one operating point, not a
rule.

## Tree position

- Parent: handoff:kernel-profiling-overview (method index of this knowledge base); task package `gemm_retune`.
- Sibling: handoff:gemm-retune-decode (exact-M decode retune, csv #1 +0.9 % n=1, csv #2 -0.2 %; the procedure, merge
  and lookup code read and the traps are written there in full and summarized here).
- Inputs from: handoff:profile-e2e-live-server (where the live prefill/decode logs and traces come from).
- PD-AgentX: pdx:aiter-gemm-retune (decode retune as a lever), pdx:prefill-pp4-tp1 (the prefill layout that produced
  these shapes), pdx:prefill (prefill-side levers), pdx:kernels.
- Children: none. Sub-items inline: shape census, bucket math, dedupe, prefill-leg mount hook, boundary spot-check.

## How to run

`items/command` is the placeholder script (harvest -> census -> bucket plan -> dedupe -> boundary spot-check ->
tune -> dedupe vs image -> mount on the PREFILL container -> verify -> A/B). It was assembled from the decode
procedure that ran plus the bucket/dedupe steps computed for this handoff; the tune/mount/verify part was never
executed for prefill.

### 0. Cheap analysis first (no GPU)

| Question | How | GLM-5.2 answer |
|---|---|---|
| Does the prefill fall back at all, and to what? | `grep -c "not found tuned config" prefill.log`; `untuned_parse.py prefill.log` (per (N,K): M set + fallback lib) | 13,164 lines / 3,523 shapes, all `torch solution:0` |
| How large a share of the prefill step are these GEMMs? | per-kernel trace of one prefill step, grouped by module | linear layers 16.6 % (PP0) / 22.4 % (PP1) of main-stream compute, on an older 10-23 trace (4+8 C88, K5); direction only **[second-hand]** |
| Is the prefill step even the binding resource? | prefill batch rate / queue vs decode (see pdx:prefill) | garble-free stack prefill-bound: PP0 1.5-1.7 batches/s vs 1.93 on the overlap-on stack; but a teammate's later trace of the overlap-on stack found the prefill GPU busy only ~54 % per stage, the gap being scheduler-thread waits (HiCache write-back sync), i.e. kernel time was not the whole prefill step **[second-hand, other stack]** |
| Does tuning change the kernel? | tune 2-3 hottest shapes at the largest bucket (M = chunk) and compare with the in-trace default | no for o_proj / gate_up / wq_b: same hipBLASLt MT256x256x64 family as the default; o_proj slower (1,045 vs 968 us), gate_up 4 % faster (1,587 vs 1,660 us) **[second-hand]** |
| Does an upstream csv already cover some (N,K)? | grep `aiter/configs/model_configs/*bf16_tuned_gemm*.csv` for your (N,K) | `glm5_bf16_tuned_gemm.csv` has gfx950 rows for 2624x6144, 32x6144, 4096x2048 at M {1,2,4,8,16,32,48,64,128,256,16384}; none for 6144x16384, 24576x6144; with gl=1 every M <= 256 of the three covered classes hits a pow2 row, and the harvest's smallest M for them is 281 (M 257-280 would miss too but did not occur) |

If the spot-check shows the tuned kernel equal to the default (as on GLM-5.2), the bucket campaign is not worth a
GPU slot at that operating point; move to the prefill levers that dominate the step (attention, indexer, MoE; see
handoff:workset-glm52-decode and the KF campaigns).

### 1. Lookup rule the buckets rely on (code read, aiter 5ce8f6218; re-read in your image)

`aiter/tuned_gemm.py:221-222` tries, for each GEMM call, `gl in [None, 0, 1]`: exact M, then
`get_padded_m(M,N,K,0)`, then `get_padded_m(M,N,K,1)`; a miss on all three uses the default (`asm` if bpreshuffle,
`skinny` for tiny M, else `torch` solution 0, tuned_gemm.py:263-292). `getPaddedM`
(`csrc/py_itfs_cu/gemm_common.cu:13-41`):

| gl | rule | effect |
|---|---|---|
| 0 | round M up to 16 (M <= 256), 32 (<= 1024), 64 (<= 4096), 128 (above) | fine buckets; GLM-5.2: 522 rows |
| 1 | next power of 2; if M > 8192 and N > 4096 -> 8192 | coarse buckets; a row at M = 2^k serves every M in (2^(k-1), 2^k] with no exact or gl=0 row; GLM-5.2: 38 rows |

### 2. Size and build the bucket input

```
python3 -I items/code/untuned_parse.py prefill.log            # census
python3 -I items/code/mk_untuned.py prefill.log <dir>          # -> <dir>/decode_bf16_untuned_gemm.csv (name is historical; it is the prefill list here)
python3 -I items/code/bucket_plan.py <dir>/decode_bf16_untuned_gemm.csv --gl 1 --out bucket_gl1.csv
python3 -I items/code/drop_known_keys.py bucket_gl1.csv bucket_gl1.new.csv <already tuned csvs ...>
```

GLM-5.2 census (`items/result/shape_census.llr45.csv`; counts are DISTINCT exact M per gl=1 bucket, not call
frequency; layer names from the teammate's trace mapping, 28672x512 is an inference):

| N x K | layer | distinct M | M range | gl=1 buckets (rows) |
|---|---|---|---|---|
| 32 x 6144 | indexer weights_proj | 697 | 281-8192 | 512, 1024, 2048, 4096, 8192 (5) |
| 2624 x 6144 | fused q_a + kv_a | 701 | 281-8192 | 512..8192 (5) |
| 4096 x 2048 | indexer wq_b | 697 | 281-8192 | 512..8192 (5) |
| 6144 x 16384 | o_proj | 713 | 1-8192 | 1, 4, 16, 64, 128, 256, 512..8192 (11) |
| 24576 x 6144 | dense gate_up | 713 | 1-8192 | 1, 4, 16, 64, 128, 256, 512..8192 (11) |
| 28672 x 512 | [inference: kv_b-type up-projection, K = 512] | 2 | 664-666 | 1024 (1) |
| total | | 3,523 | | **38** (gl=0: 522) |

Distinct-M distribution per gl=1 bucket for the five big classes: (256,512] 45-47, (512,1024] 53-55,
(1024,2048] 106, (2048,4096] 131, (4096,8192] 362 — most distinct M sit in the top bucket (chunk 8192; a teammate's
log analysis of the overlap-on stack, not llr45, counted 5,693 back-to-back full chunks of >= 8000 new tokens on PP0 in one scoring window
[second-hand]), so the M=8192 rows are the ones to check first.

Dedupe on GLM-5.2 (`drop_known_keys.py`, computed 11-02):

| tuned csv | overlap with the 38 rows | consequence |
|---|---|---|
| teammate prefill csv (10 rows: 5 classes x M 4096/8192) | 10 | already tuned; reuse or drop |
| decode csv #1 (75 rows; 6144x16384 M 1-384) | 6 (6144x16384 at M 1,4,16,64,128,256) | duplicate key if both are mounted -> start-up raise; drop from the bucket list |
| decode csv #2 (49 FP8-draft rows) | 0 | - |
| all 13 bf16 csvs in aiter 5ce8f6218 (default + 12 model_configs) | 0 | - |
| **left to tune** | **22 rows** (`items/result/bucket_plan_gl1.llr45.after_dedupe.csv`) | ~1/3 of the 65-shape decode job (~1 h 20 min on 4 GPUs) by row count [inference] |

### 3. Boundary spot-check before the full tune (not run)

A gl=1 row tuned at M=2^k is applied down to M = 2^(k-1)+1 (e.g. the M=8192 kernel at M=4100). Before trusting a
bucket: put boundary M values (just above 2^(k-1), mid, 2^k) for the 2-3 hottest classes in an untuned csv and run
the tuner in benchmark-only mode (`-i <csv> --run_config`, aiter README "Run production-operator benchmark only")
once with the bucket csv merged into `model_configs/` and once without. The production operator goes through the
same padded lookup, so the difference is the bucket effect at those M [inference from README + lookup code; not run].
Use the `-i <boundary csv> --run_config` form (no file argument): `--run_config <tuned csv>` loads its shapes FROM that
csv, i.e. only the bucket M themselves, and points `AITER_CONFIG_GEMM_BF16` at it (aiter/utility/base_tuner.py:1351-1390,
581-600). `--compare --update_improved --min_improvement_pct 3` keeps only rows that beat the pre-tune benchmark, but
also only at the bucket M, not at the boundaries [code read + README].

### 4. Tune, mount, verify, A/B

| Step | Command / knob | Note |
|---|---|---|
| Tune | `gemm_a16w16_tune.py --input_file bucket_gl1.new.csv --tuned_file <name>_prefill_bf16_tuned_gemm.csv -o2 prof.csv --mp 4 --libtype all --with-hipblaslt` (or wrapper `gemm_tuner.py`) | same image, free GPUs of the same model; always pass `--tuned_file` (default is the image's own csv) |
| Dedupe vs image | `drop_known_keys.py` against every `*bf16_tuned_gemm*.csv` under the image's `aiter/configs/` and `model_configs/` and any other csv you mount on the same leg -> overlap 0 | duplicate = rewrite + RuntimeError at start-up |
| Mount | `-v <csv>:<aiter>/aiter/configs/model_configs/<name>_prefill_bf16_tuned_gemm.csv:ro` on the **prefill** container; `AITER_CONFIG_GEMM_BF16` unset | our harness only had a decode-only hook (`DECODE_MOUNT_EXTRA`, worker.sh `[[ role != decode ]] || ...`); a prefill hook is a kit change |
| Verify | prefill log: `merge tuned file under model_configs/` names the file; `grep -c "not found tuned config"` drops (target: only shapes outside the buckets, e.g. M > chunk); optional `AITER_LOG_TUNED_CONFIG=1` prints `found padded_M: <bucket>` per hit | |
| A/B | one variable vs the parent run: score, qps, TTFT p50/p90, prefill batch rate per PP stage, per-stage step time; replicate | the garble-free llr45 stack drifted 37,919-42,186 between replicates -> use the prefill step / batch-rate histograms, not the score alone |

Decision rule (guidance): keep if engaged and the prefill per-stage step p50 is not worse; claim a score gain only
beyond the replicate spread of the reference.

## Result

Nothing was tuned for buckets and nothing ran end to end. What exists:

| Label | What | Value | Reference | Date | Status | Evidence |
|---|---|---|---|---|---|---|
| llr45 harvest | prefill `not found tuned config` lines / distinct shapes / (N,K) classes | 13,164 / 3,523 / 6; 3,499 shapes with M > 256; fallback `torch solution:0` on all 13,164 lines | - | 2026-10-28 | info | experiment (log) |
| bucket plan gl=1 | tuner rows covering all 3,523 shapes | 38 | 3,523 exact | 2026-11-02 | open | computation |
| bucket plan gl=0 | same, fine buckets | 522 | 3,523 exact | 2026-11-02 | info | computation |
| dedupe | rows left after removing teammate prefill csv (10) + decode csv #1 (6) | 22 | 38 | 2026-11-02 | open | computation |
| teammate exact tune | 5 shapes x M 4096/8192 (10 rows): kernels (M=8192) o_proj, gate_up, wq_b hipBLASLt MT256x256x64; q_a+kv_a MT224x256x64 (MT256x192x64 at 4096); weights_proj FlyDSL split-K | tuned us at M=8192: 1,045 / 1,587 / 228 / 112 / 21 | untuned in trace: 968 / 1,660 / 250 / 110 / 20 | 2026-10-27 | rejected (< 1 ms/stage/step, < 0.3 %, inside C104 replicate spread ~+-0.6 %) | **second-hand** (tuned = microbench, untuned = trace: mixed sources) |
| teammate estimate (TP4 aggregated, 10-19) | 5,542 untuned shapes, 4 (N,K), gl=1 -> 5 buckets each = 20 rows; ceiling 1-3 % if tuning were 10-30 % faster | estimate | - | 2026-10-19 | not run | **second-hand** |
| teammate estimate (PD prefill, 10-27) | GEMM-tuning ceiling ~1-2 % of prefill compute | estimate | - | 2026-10-27 | not run | **second-hand** |

Decode counterpart for scale (handoff:gemm-retune-decode): csv #1 75 shapes +0.9 % n=1 (47,014 -> 47,447 tok/s/chip,
per-rank decode step p50 43.2-43.4 -> 41.9-42.1 ms); csv #2 49 shapes -0.2 %.

Noise: on the stack these shapes come from, llr45 and its replicate llr45r scored 42,186 and 37,919 (-10 %); a
sub-percent GEMM effect is not measurable from one score.

## Environment

See `items/env/environment.md`. Short form: 8 x MI355X (gfx950, cu_num 256) per node; `${IMAGE}` = SGLang
v0.5.22-based ROCm image + local patches, image aiter commit not recorded (e7d2453 is the v0.5.21 image's; NOT diffed against the 5ce8f6218
checkout the code read used); GLM-5.2-MXFP4; prefill PP4 x TP1, chunk 8192 (one prefill worker on 4 GPUs), decode
TP4/DP4 DP-attention with EAGLE 3/1/4, simulated acceptance 2.99, C104, AgentX 3600 s.

## Watch out

1. **Gain is unproven and the evidence points small.** The only measured prefill tune is second-hand and found the
   default kernel family already; o_proj at M=8192 measured slower tuned (1,045 us) than the in-trace default (968 us),
   mixing a microbench with a trace. Do the spot-check before spending GPU hours.
2. **Bucket rows apply below their M.** A row at 2^k serves (2^(k-1), 2^k]; a split-K or tile choice best at 8192 may be
   worse at 4100. hipBLASLt `solidx` is passed through unchecked (tuned_gemm.py:454-473).
3. **Duplicate keys raise at start-up** after aiter rewrites the source csvs (core.py:285-321; with a `:ro` mount the
   write-back of that file would fail first [inference, not run]). 6 of the 38 rows equal
   decode csv #1 keys: if one merged csv is mounted on both legs, drop them first. Check against every
   `*bf16_tuned_gemm*` in the image (all models' files are merged).
4. **Mounting the decode csv on the prefill leg also changes prefill kernels**: decode csv #1 has 32x6144, 2624x6144,
   4096x2048 rows at M 264-384 and 6144x16384 at M 1-384, which exact / gl=0 lookups would hit for prefill M in that
   range before any gl=1 bucket [inference from the lookup order; not run].
5. **`AITER_CONFIG_GEMM_BF16` set** -> model_configs scan off -> the mounted csv is silently unused (core.py:351-372).
   File name must match `*bf16_tuned_gemm*.csv` without `untuned`.
6. **The fallback log is one line per (process, shape)** (`lru_cache(maxsize=4096)`, tuned_gemm.py:205; a process with
   more than 4096 distinct keys would re-log evicted ones): line counts are distinct shapes x ranks (13,164 /
   3,523 ~ 3.7 for 4 PP ranks), not call frequency. Hotness needs a trace.
7. **Shape set moves with layout**: PP4 x TP1 put the full 24576x6144 gate_up on one GPU; another TP/PP, chunk size or
   MTP setting gives other (N,K) and M ranges. A chunk size above 8192 brings the `M > 8192 and N > 4096 -> 8192` rule
   into play. Re-harvest after each change; tune in the serving image (gfx + cu_num in the key; FlyDSL rows dropped if
   the serving image's FlyDSL catalog lacks the kernel name, tuned_gemm.py:238-249).
8. **Stack confounds**: the harvest is from the garble-free settings, which drifted -10 % between replicates and logged
   1800-s KV transfer timeouts; an A/B on that stack needs replicates and stage histograms.
9. **Correctness** was not checked for any tuned csv on GLM-5.2 (simulated acceptance is not correctness); the
   tuner's `--errRatio` (default 0.05) is the only numeric gate per kernel.

## Open directions

- Not tried: the bucket tune itself (22 rows), the boundary spot-check, any prefill-leg mount, any e2e A/B; gl=0
  (522 rows) vs gl=1 granularity; `gemm_tuner.py` wrapper; `--compare --update_improved`.
- Not isolated: whether the 1.2 ms decode-step drop of csv #1 came from the hot shapes or graph-capture shapes
  (decode side, see handoff:gemm-retune-decode); the in-trace vs microbench gap (968 vs 1,045 us for o_proj).
- Conditions under which the GLM-5.2 "not worth it" could flip on a new model: dense (non-MoE) or large-hidden models
  where plain linear layers dominate the prefill step; shapes whose default lands on a weak path (skinny N, odd K, a
  `torch` default that hipBLASLt's heuristic handles badly); a smaller chunk (more weight on the 512-2048 buckets the
  teammate did not tune); other GPUs where the heuristic is less tuned.
- Structural alternatives if tuning stalls: change the GEMM backend per M range (a teammate noted an sglang patch that
  picks the GEMM implementation by M), fuse the small GEMMs (32x6144 weights_proj, 4096x2048 wq_b) into neighbours,
  quantize the BF16 linears to FP8 (removes them from the a16w16 table altogether), or spend the effort on the prefill
  step's dominant kernels (sparse MLA, indexer top-k, MXFP4 MoE; handoff:kf-campaign-sparse-mla).
- Cheap analysis before a GPU run: (1) read `get_GEMM_A16W16_config` and `getPaddedM` in YOUR image (LSP/serena on
  `aiter/tuned_gemm.py`, `csrc/py_itfs_cu/gemm_common.cu`, `aiter/jit/core.py:get_config_file`); (2) search aiter
  issues/PRs for your model's `model_configs/*bf16_tuned_gemm*.csv` (e.g. `gh search prs --repo ROCm/aiter
  "tuned_gemm" <model>`), a sibling model may already cover your (N,K); (3) one prefill-step trace to get the GEMM
  share and the in-trace default time per (N,K) at M = chunk; if (share x achievable speed-up) is under the replicate
  spread, skip the campaign.
- Upstream: no aiter PR for GLM-5.2 csvs was filed (pending correctness and a re-tune on aiter main).

## Related

- handoff:gemm-retune-decode — exact-M decode retune that ran (+0.9 % / -0.2 %), full lookup/merge code read.
- handoff:profile-e2e-live-server — how the live logs/traces used for the harvest are produced.
- handoff:kernel-profiling-overview — method index.
- handoff:workset-glm52-decode, handoff:kf-campaign-sparse-mla — where the bigger prefill/decode kernel costs are.
- pdx:aiter-gemm-retune — the decode retune as a PD lever.
- pdx:prefill-pp4-tp1 — the prefill layout that produced these shapes.
- pdx:prefill — prefill-side levers and the prefill-bound diagnosis.
- pdx:kernels — kernel-level levers overview.

## Sources

- Pack-up llrepro-garblefree-sweep (2026-10-28): README Part 2 (llr45 settings, prefill-bound note),
  `analysis/prefill_untuned_gemm.llr45.csv` (3,523 rows), OPT_LEDGER rows 45/45r and the "Prefill BF16 GEMM retune"
  open row, `scripts/worker.sh` (decode-only mount hook), site file llr45.
- Tuning-node work dir (aiter_retune/prefill, 10-27): llr45 prefill notfound log (13,164 lines, all `torch solution:0`).
- Pack-up llrepro-k3-fp8-gemm-mem (2026-10-27): decode csv #1 / csv #2 (overlap computation), REPRODUCE "Re-tuning the
  GEMMs", results/llr summary.
- A teammate's prefill-opt notes (2026-10-27): prefill GEMM tune result, gemm-tune/ (10-row tuned csv, tuner script),
  trace module breakdown, full-chunk beat counts [second-hand]; a teammate's TP4 aggregated notes (2026-10-15..19):
  bucket estimate [second-hand].
- aiter source at 5ce8f6218: `aiter/tuned_gemm.py`, `csrc/py_itfs_cu/gemm_common.cu`, `aiter/jit/core.py`,
  `csrc/gemm_a16w16/README.md`, `aiter/configs/model_configs/glm5_bf16_tuned_gemm.csv`.
- Research notes T9 (gemm retune), atoms T9-prefill-bucket-plan, T9-prefill-exact-tune-none, T9-lookup-padded-m,
  T9-duplicate-key-raise, T9-upstream-sibling-csv, T9-aiter-config-merge, T9-flydsl-catalog-skip, T9-tuner-defaults.
