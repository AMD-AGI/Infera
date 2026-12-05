# Q (user, 12-05): what is still needed for OUR Forge GEMM to be SERVED by AKLR on the 0.5.23 image?

Written 2026-12-05 by a research subagent. Read-only investigation (code reads, git fetch into clone refs, NFS reads).
No GPU measurement was run for this note.

## Answer (first)

1. **The single blocker today is the weight layout, not the kernel.** AKLR main #515 (b2bea5af2) makes AKLR set
   `SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE=1` (setdefault) whenever it builds DeepSeek-V4.1-Flash. SGLang 0.5.23 then
   rewrites every aiter-route dense fp8 weight with `n%16==0, k%32==0` into aiter's (16,16) shuffle at load time, and
   calls `aiter_mxfp8_blockscaled_linear(..., weight_preshuffled=True)`. Our PR #511 route (600448ee5) returns
   `OUT_OF_CONTRACT` on `weight_preshuffled` before dispatch, so AKLR serves **0** GEMM calls (r6 head 648f7597, which
   contains #515: `mxfp8_linear@1.0 (PR) | 0 | 0`), against **272** served at r5 head c5d8d2ae, which does not contain
   #515. The overlay arms (alk11/alk12) serve our GEMM only because AKLR is not loaded there, so the knob stays at its
   SGLang default `False`.
2. **The replacement baseline changed.** With preshuffle on, the path our kernel must beat is aiter's preshuffled
   MXFP8 GEMM (FlyDSL `bmm`/`mxfp8` kernels, with dsv41-specific tuned rows for all 5 of our (N,K) in the image's aiter
   285579b6), **not** the plain `gemm_a8w8_blockscale` our contract's baseline and all our measurements use
   (112/118 workloads passed, geomeans 1.13-1.34x, AKLR bench on v3-158). **We have no measurement of ours vs aiter
   preshuffled.** An indicative cross-file comparison (different benches, different conditions; not evidence) has ours
   ahead at most listed rows and behind at least at down m=240.
3. **Cheapest path to "served" = (b): leave our (N,K) unshuffled.** Either set `AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0`
   (zero code; global; whole model loses preshuffle) or add a per-(N,K) opt-out route in our PR on SGLang's
   `aiter_preshuffle_supported(n, k)`. Both only pay off if our kernel at the served rows beats aiter-preshuffled AND
   the rows we do not serve (plain aiter fallback) do not lose more than we gain. Unknown until measured.
4. **Most robust path = (a): read the shuffled weight directly.** Code read suggests a small kernel change (B-load
   address remap; LDS layout and MFMA path unchanged), plus a `b_shuffled` layout variant in the contract (AKLR core
   already has `Preshuffle(tile=(16,16))` and precedent #492). Then the comparison is apples-to-apples against
   aiter-preshuffled and no server knob is needed. Compile and perf unverified.
5. Independent of the layout, serving coverage is a second gate: 6 of D's 11 (N,K) have no schema (incl. the draft
   wkv stack n1280_k5120, the only shape aiter logs as untuned), and many served rows are `no_workload`.
   Round-3 split-K configs were not ported (split 1 only).

## Options table

| option | what changes | files | validators | GPU measurements needed | main risks |
|---|---|---|---|---|---|
| (a) kernel reads preshuffled W | B-load offsets for (16,16) shuffle; new layout variant | PR #511: `impls/triton/mxfp8_linear_*/*.json` (kernel.py inside, lines ~193/211 ring and ~361/364 ragged `b_off`), `contract.py` (add `b_shuffled` variant, `Preshuffle(tile=(16,16))`, detect fact on the `weight_preshuffled` arg), `api.py` (stop declining on `weight_preshuffled`; pass variant), `baseline.py` (`isBpreshuffled=True` on shuffled W for that variant), `tests/plugins/sglang/cases.py` (a shuffled PointSpec) | `aklr validate audit,bench` (both variants), inaccuracy/SNR check vs reference on shuffled inputs, contract layout detect test | per-(N,K,M) bench: ours-on-shuffled vs ours-on-plain (layout cost) vs aiter preshuffled; then e2e c320 aklr_on A/B | access pattern changes per 16-row x 16-byte granule -> perf may drop (unknown); reference must unshuffle; all 118 rows re-validated |
| (b1) global opt-out knob | launcher sets `AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0` (or `SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE=0`) | e2e kit env only (`pd/chain_env.sh` / `run_ab.sh`) | none beyond existing | e2e: aklr_on preshuffle on vs off at c320 (>=2 runs each) | uncovered (N,K)/rows lose aiter preshuffle; AKLR KPI recipe may use defaults (unknown) |
| (b2) per-(N,K) opt-out route | AKLR route on `sglang.kernels.ops.gemm.mxfp8_aiter_gfx95.aiter_preshuffle_supported` returning False for (N,K) with a schema | PR #511 `api.py` (+ test with SGLang stand-ins, like #515's `test_deepseek_v4_wo_a_routes.py`); `aklr/plugins/README.md` | audit; route unit test (knob on, covered vs uncovered (N,K)); bench | per (N,K): weighted served-row mix: ours (covered rows) + plain aiter (uncovered rows) vs aiter preshuffled (all rows) | rows < schema coverage regress to plain aiter; reviewer pushback vs #515 author's intent; draft stacked-wkv path reads the same per-layer attr (must stay consistent) |
| (c) beat aiter preshuffled | prove/tune ours vs the new baseline; (needs a or b to be servable) | bench script; possibly kernel retune (incl. porting r3 split-K rows) | `aklr validate bench` with a preshuffled baseline | **missing today**: ours vs `gemm_a8w8_blockscale(isBpreshuffled=True)` at all 118 schema rows + served rows, weight out of cache, in the 0.5.23 image | aiter's preshuffled rows are tuned per M for dsv41; our margin may shrink below 1.05x at many rows |
| (d) scope #515 upstream | AKLR main PR: preshuffle only (N,K) without an AKLR GEMM schema, or make the knob defer to the GEMM route | `aklr/plugins/sglang/speculative/dsv41_glue.py` (lines 41-65), README; possibly SGLang `fp8_hip.py` if a per-shape hook is wanted upstream | glue knob test (`test(plugins/sglang): dsv41_glue's SGLang knobs ...` in #515) | same data as (b2) to justify | needs maintainer agreement; couples two PRs |

## Evidence

### E1. #515 turns preshuffle on by default (AKLR main)
- `git -C /var/tmp/yihou/aklr_pr/gemm/AKLR fetch upstream main` -> upstream/main 2fe8d5119; #515 = b2bea5af2
  "perf(sglang): DeepSeek-V4.1-Flash's TP4 wo_a verify rows in one launch, its dense fp8 weights preshuffled (#515)".
- `upstream/main:aklr/plugins/sglang/speculative/dsv41_glue.py` lines 41-42, 64-65:
  `PRESHUFFLE_ENV = "AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE"`, `SGLANG_PRESHUFFLE_KNOB = "SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE"`,
  `if switched_on(PRESHUFFLE_ENV): os.environ.setdefault(SGLANG_PRESHUFFLE_KNOB, "1")` inside the
  `DeepseekV4ForCausalLM.__init__` route, only when `is_dsv41_flash(config)`. setdefault: a server value (0) is kept.

### E2. SGLang 0.5.23 (297e54f) behaviour with the knob
Source: `/var/tmp/yihou/aklr_pr/gemm/sglang0523` (HEAD 297e54f, matches the image's sglang 297e54fd).
- `python/sglang/srt/environ.py:1855` `SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE = EnvBool(False)`.
- `python/sglang/kernels/ops/gemm/mxfp8_aiter_gfx95.py`: `aiter_preshuffle_supported(n,k)` = knob and `n%16==0` and
  `k%32==0` and `aiter.ops.flydsl.batched_gemm_a8w8` importable; `aiter_mxfp8_blockscaled_linear` calls
  `gemm_a8w8_blockscale(..., isBpreshuffled=weight_preshuffled)`.
- `python/sglang/srt/layers/quantization/fp8_hip.py` `process_dense_weights` (aiter branch): sets
  `layer.mxfp8_aiter_preshuffled = aiter_preshuffle_supported(n, k)`; if True replaces `layer.weight` with
  `shuffle_weight(layer.weight.data, (16, 16))` (the plain copy is gone; scales stay compact row-major) and sets
  `layer.weight_scale_mx_flydsl = None`. `apply_dense` passes `weight_preshuffled=getattr(layer, "mxfp8_aiter_preshuffled", False)`.
- `python/sglang/kernels/ops/speculative/dspark/dspark_draft_model.py:257`: the DSpark draft's stacked wkv GEMM passes
  `weight_preshuffled=wkv_linears[0].mxfp8_aiter_preshuffled` (stacked 16-row tiles stay preshuffled).
- All five of our (N,K) satisfy n%16==0, k%32==0, so all are shuffled when the knob is on.

### E3. Our route declines preshuffled weights (PR #511 head 600448ee5)
- `aklr/plugins/sglang/layers/mxfp8_linear/api.py:21,33,38` (600448ee5): `if weight_preshuffled or bias is not None or rows == 0 or deterministic: return FallbackReason.OUT_OF_CONTRACT`
  — returned inside the sglang_route before `mxfp8_linear(...)` dispatch, consistent with dispatch counts 0/0 (E5).
- `contract.py`: `w` described "[n, k] row-major (not preshuffled)", only `row_major` layout variant.
- `baseline.py`: `gemm_a8w8_blockscale(..., isBpreshuffled=False)` -> the AKLR bench measures us against plain aiter.
- PR diff vs upstream/main: 11 files, 5 schemas (n1792_k5120, n32768_k1280, n4608_k5120, n5120_k2304, n5120_k8192),
  118 workloads (commit message of 600448ee5).

### E4. aiter (image 285579b6) preshuffled MXFP8 path and its tuning
Source: `/home/yihou/dev/git.16-19/aiter` (git objects 285579b6 and 581579ab present).
- `aiter/ops/gemm_op_a8w8.py` (285579b6) `gemm_a8w8_blockscale`: group32 + isBpreshuffled ->
  `gemm_a8w8_blockscale_bpreshuffle` -> on gfx950 e8m0 scales `_gemm_mxscale_bpreshuffle`: tuned row kernelId `mxfp8`
  (`run_gemm_a8w8_mxfp8_gfx950`) or `bmm` (`flydsl.batched_gemm_a8w8.run_bmm_a8w8_mxfp8`, B=1); untuned -> bmm heuristic
  with the log line "mxscale bpreshuffle M:.. is untuned on gfx950; the flydsl batched GEMM heuristic picks its kernel".
- Table lookup (`aiter/jit/core.py:318`, `get_config_file`, lines 666-696) merges
  `aiter/configs/model_configs/*a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm*.csv`;
  `model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv` (added by 2bfc305e60, 1224 rows, 32x32)
  has 68 M rows (1..32768) for each of our 5 (N,K) (bmm/mxfp8 mix), so at decode our shapes run **tuned** preshuffled
  kernels. The canonical `a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv` is header-only.
- `aiter/ops/shuffle.py:149` `shuffle_weight(x, (16,16))` for fp8: view `(N/16, 16, K/32, 2, 16)` -> permute
  `(0,2,3,1,4)`: each 16 rows x 32 K is one 512-byte block, ordered [k-half(2)][row(16)][16 bytes]. A row's 16
  consecutive K bytes stay contiguous. Byte offset of (n,k):
  `(n//16)*16*K + (k//32)*512 + ((k%32)//16)*256 + (n%16)*16 + (k%16)`.

### E5. Serving evidence (D engine, c320 2P1D on v3-158, 0.5.23 image)
- `/shared_nfs/yihou/aklr_node_20261204/results/crsuse2-m2m-v3-158/all.r5.on.md` line 42 (head c5d8d2ae, which does NOT
  contain b2bea5af2 — checked with `git merge-base --is-ancestor` in `/var/tmp/yihou/aklr_node/merge_wt_20261205-045150`):
  `mxfp8_linear@1.0 (PR) | 272 | 2630 | no_workload 2610, not_qualified 20 | mxfp8_linear_n1792_k5120 272`.
- `.../crsuse2-m2m-v3-158/pd/all.r6.*.md` (head 648f7597, contains b2bea5af2): `mxfp8_linear@1.0 (PR) | 0 | 0 | - | -`
  and "PR contracts with NO served point: mxfp8_linear@1.0".
- `/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-{alf6,aln6,alm6}-2p1d4-stickyp2-mr1024-m085d084/d0/server.log`:
  204 "mxscale bpreshuffle" lines each; alm6: all 204 are `N:1280, K:5120, w_scale 32x32` (51 distinct M, 5..1280, all
  multiples of 5 = DSpark draft rows; 4 ranks x 51). nax10/alk11/alk12 logs: 0 such lines. (The task brief's "154 lines"
  was not reproduced; 204 is what grep returned.) Our 5 (N,K) do not appear because they hit tuned rows (E4).
- Overlay serving: sum of `gemm` counters over `d0/kfov/kfov_state_*.json`: alk11 484,202, alk12 486,850 (Python-level
  calls at warmup/graph capture, not replays; `forge/ab_overlay6/_ov_gemm.py` docstring). The shim routes
  `not weight_preshuffled and bias is None and 1 <= M <= 256` (`_ov_gemm.py:51-52`); without AKLR the knob stays False.
- c320 5-way (`.../crsuse2-m2m-v3-158/pd/all.5way.md`): TPOT p50 native 9.94, aklr_off 9.00, aklr_on 8.71,
  aklr_main 9.10 ms; overlay alk12 8.05 (`all.r12.overlay.md`). The AKLR arms differ from native in more than
  preshuffle (glue, DSpark folds, wo_a route), so preshuffle's own e2e effect is **unknown**.

### E6. Our kernel vs plain aiter (the contract's baseline), AKLR bench
`/shared_nfs/yihou/aklr_node_20261204/results/crsuse2-m2m-v3-158/validate/all.pr.20261205-045223/validation-report/report.md`
(head 648f7597, MI355X x8, protocol 79641a0229d579ec, 3 trials, 20 ms graph):

| schema | rows | passed | geomean | min | max |
|---|---|---|---|---|---|
| n1792_k5120 (wqkv_a) | 16 | 12 | 1.130 | 0.905 (m240) | 1.332 |
| n32768_k1280 (wq_b) | 32 | 31 | 1.193 | 1.028 (m40) | 1.327 |
| n4608_k5120 (gate_up) | 26 | 25 | 1.134 | 1.008 (m15) | 1.254 |
| n5120_k2304 (down) | 38 | 38 | 1.340 | 1.185 | 1.752 |
| n5120_k8192 (wo_b) | 6 | 6 | 1.161 | 1.133 | 1.195 |

All against `isBpreshuffled=False`. Nothing here says anything about aiter preshuffled.

### E7. Indicative only: our times vs aiter's own tuned-table times (NOT a measurement of the comparison)
Ours from `/var/tmp/yihou/aklr_pr/gemm/forge_table.md` (dated 12-04 10:16, r2-era Forge bench, conditions per that
file); aiter from the `us` column of the dsv41 preshuffled table (E4) at the next tuned M >= m (aiter tuner conditions
unknown, likely different cache state). Different benches -> do not draw a conclusion.

| (N,K) | m | ours us | aiter preshuffled table us (M) |
|---|---|---|---|
| 1792,5120 | 6 / 48 / 144 / 240 | 4.43 / 5.48 / 8.31 / 10.02 | 5.07 (8) / 7.06 (48) / 10.42 (144) / 10.89 (240) |
| 32768,1280 | 6 / 48 / 144 / 240 | 7.97 / 9.58 / 13.37 / 17.08 | 8.50 (8) / 9.67 (48) / 14.66 (144) / 18.80 (240) |
| 4608,5120 | 6 / 48 / 144 | 6.55 / 9.05 / 12.79 | 6.75 (8) / 9.78 (48) / 14.06 (144) |
| 5120,2304 | 6 / 48 / 144 / 240 | 3.98 / 5.45 / 6.89 / 10.10 | 5.25 (8) / 6.34 (48) / 8.21 (144) / 9.87 (240) |
| 5120,8192 | 144 | 18.40 | 21.64 (144) |

### E8. Kernel code read relevant to option (a)
Schema kernel (`impls/triton/mxfp8_linear_n1792_k5120/8356fa1a82d26774.json`, `kernel.sources[0]` kernel.py, 646 lines):
weight tiles go through `gl.amd.cdna4.async_copy.buffer_load_to_shared(b_bufs[..][BN,BK], b_ptr, b_off + s*BK)` with
copy layout `BlockedLayout([1, 16], ...)` (16 contiguous fp8 of one row per thread) and `b_off = nrow[:, None] * K + b_col`
(lines ~153/193/211 ring, ~308/361/364 ragged). Under the (16,16) shuffle each such 16-byte granule is still contiguous
(E4), and a K step of 128 advances the shuffled offset by a constant 2048 bytes, so a per-granule offset remap appears
sufficient with LDS layout and MFMA code untouched. This is an inference from the code; not compiled, not measured; the
global access pattern changes (16 rows x 16 B contiguous instead of 128 B per row), so its performance is unknown.
AKLR core: `aklr/core/contract/semantics/_layouts.py:103` `class Preshuffle(Layout)` (aiter shuffle_weight encoding);
precedent `aklr/plugins/aiter/provider/gemm/contract.py:197-203` (`b_shuffled` variant, detect fact `b.is_shuffled`) and
#492 (9b1e0beab, GLM-5.2 kernels "read the 16 x 16 shuffled weight").

### E9. Coverage beyond the layout
`/var/tmp/yihou/aklr_node/COVERAGE_ANALYSIS.md:42`: 6 of D's 11 (N,K) have no schema (n1280_k5120, n512_k5120 draft-like;
n1536_k5120, n5120_k15360, n25600_k6144, n4096_k1280); rows missing in covered shapes, draft rows, rows > 240.
Real D (N,K) exports: `.../crsuse2-m2m-v3-158/export/s16-aln5-.../schemas/mxfp8_linear/impls/triton/` (11 schema files).
Round-3 split-K not ported: `/var/tmp/yihou/aklr_pr/REVIEW_r3.md:69-76` (port is split-1 only; rows with only a K-split
config stay out: wo_b 6-120/240, gate_up 72-120).

## Work items per option (concrete)

(a) Preshuffled-weight support
1. Kernel: add constexpr `B_SHUF`; compute `b_off` with the E4 formula; per-step advance `16*BK` instead of `BK`;
   same for ragged ring. Keep the weight-scale path (scales stay compact row-major per fp8_hip.py).
2. Contract: `layout_variants` += `b_shuffled: LayoutVariant(layouts={"w": Preshuffle(tile=(16,16))}, detect_facts=(arg weight_preshuffled == True,))`;
   reference unchanged if AKLR's harness decodes the layout before reference (check how `gemm_a8w8_blockwise_scaled@1.0` does it).
3. Baseline: variant-aware, `isBpreshuffled=True` on the shuffled tensor.
4. Route: pass the variant instead of declining; keep bias/rows==0/deterministic declines.
5. Schemas: duplicate the 5 schemas for `b_shuffled` (or one schema with both variants if allowed), same 118 workloads.
6. Tests: a shuffled PointSpec in `tests/plugins/sglang/cases.py`; `aklr validate audit,bench` on MI355X.
7. GPU: per-row ours-shuffled vs ours-plain vs aiter-preshuffled; then c320 aklr_on with #515 default.

(b2) Per-(N,K) opt-out
1. Route on `aiter_preshuffle_supported` (versions 0.5.23) -> False for the 5 schema (N,K) when mxfp8_linear is enabled
   (and not disabled by AKLR_DISABLE), else orig. 2. Unit test with SGLang stand-ins. 3. GPU: per (N,K), served-row
   histogram (AKLR_TRACE / export) x (ours where served, plain aiter where not) vs aiter preshuffled everywhere.

(c) Measurement that is missing (run first; it decides between a, b, and "drop GEMM from AKLR")
- In the 0.5.23 image on one MI355X: for each schema (N,K) and each of the 118 M + the served M from export: time
  (1) our kernel on plain W (AKLR bench path), (2) aiter `gemm_a8w8_blockscale(xq, shuffle_weight(w,(16,16)), xs, ws, isBpreshuffled=True)`,
  (3) plain aiter; same protocol as AKLR bench (graph, weight out of cache). Simplest route: a temporary local copy of
  `baseline.py` with `isBpreshuffled=True` + shuffled `w`, run `aklr validate bench` (not committed).

(d) Upstream scoping of #515
- Proposal text for AKLR main: preshuffle only (N,K) without an enabled AKLR GEMM schema; or let the mxfp8_linear route
  own the decision. Needs the (c) data as justification.

## Unknowns (and the measurement that answers each)
- Ours vs aiter preshuffled at the served rows: unknown -> bench (c).
- Perf cost of reading the shuffled layout in our kernel: unknown -> implement B_SHUF and run bench on both layouts.
- E2E effect of #515 preshuffle alone: unknown -> c320 aklr_off with `AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE=0` vs default, >=2 runs.
- Whether the AKLR KPI/e2e recipe runs with AKLR defaults (preshuffle on): unknown -> ask AKLR maintainers / read their e2e config.
- Whether `is_shuffled` survives `copy_or_rebind_param` (relevant only if a tensor-attr detect fact is used): unknown -> code read of `sglang/srt/layers/utils.py` or a CPU test; using the `weight_preshuffled` arg avoids it.
- Per-rank layer count, hence memory for keeping both layouts (128.45 MB per layer for the 5 (N,K) at fp8): not read here.

## Next experiments (ordered)
1. Bench (c) on one GPU (~1 h incl. image pull): decides whether any GEMM work for AKLR is worth it.
2. If ours wins at most served rows: implement (a) B_SHUF (code ~small, per E8) and validate; fallback (b2) if (a) loses perf.
3. c320 A/B aklr_on (#515 default) vs aklr_on + GEMM served, 2 runs each.

## Verifier corrections (2026-12-05)
- The 204 'mxscale bpreshuffle untuned' lines per AKLR arm are all N1280 K5120 (confirmed); the "51 M x 4 ranks" split and "draft rows" are
  inferences (no rank tag in the lines; multiple-of-5 M pattern), not first-hand.
- "No measurement of ours vs aiter-preshuffled" is supported by search, not proven.
