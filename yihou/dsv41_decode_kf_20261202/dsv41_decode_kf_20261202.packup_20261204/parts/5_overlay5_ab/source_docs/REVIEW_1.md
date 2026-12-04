# REVIEW_1: adversarial review of ab_overlay5 (call-site correctness vs image sglang 5d521f0d2a)

Date 2026-12-04. Static review only (no GPU). Sources read: every `_ov_*.py`, `sitecustomize.py`, `check_hits.py`,
`smoke_kfov5.py`, `RUNPLAN.md`, the five `root_r2/src/<run>/<entry>.py` + the touched checkout modules, the image sglang
copy `research/sgl5d5/python/sglang`, the image aiter clone `ab_overlay5/ref/aiter_img_581579ab`, `kit/build/ops/op_*.py`,
`kit/round2/ab_seq_v2.sh`, `research/decode_op_shapes.md`.
Verified OK (no finding): signatures and keyword binding of all six patched functions against the image definitions;
mhc K2 constexprs vs `mhc_decode.py:442-460` (incl. ROW_XCD); smla kwargs vs `sparse_mla_decode.py` entry; indexer
production-body helpers (`_indexer_inputs`, `rowgroup_table_columns`, `with_candidate_page8_table`, ...) and the radix
call `low_ratio_index_topk_hip_decode(self, layer, x, q_lora, pos, forward_batch=...)` (radix:3508); moe keywords vs
`moe_runner/aiter.py:204-355` and the checkout `fused_moe` signature (has `output=`); topk call vs image
`aiter/ops/topk.py:165-245` and `jit/core.py:2585-2621` (develop path); production weight-scale layout for gemm is the
compact [N/32, K/32] the entry expects (`fp8_hip.py:47-52`); tool3 captures only the run's bs, so check_hits' ROW_XCD
"iff" is consistent.

## Findings (most important first)

### F1 [MEDIUM-HIGH, UNVERIFIED impact] FlyDSL on-disk cache shared by both arms (moe, indexer)
- Where: RUNPLAN.md:69-76 (one `CACHE_DIR` -> `/cache` for the container), RUNPLAN.md:159-160 (A and X interleaved in
  that container); `_ov_moe.py` docstring (two copies of `mixed_moe_gemm_2stage` in one process); indexer checkout
  `aiter/ops/flydsl/kernels/mqa_logits/*`.
- Why: the commit's FlyDSL kernels (moe stage 1, indexer logits) and the image's have the same Python function names.
  Triton keys its cache on source hash; whether FlyDSL's disk cache keys on IR/source is not known (the integrator
  lists it as unknown). If it keys on name/params, an A run after an X run can load commit binaries (or the X
  fallback image binaries), contaminating both arms silently.
- Fix: give each arm its own FlyDSL cache dir (env var name UNVERIFIED: find it in the image `flydsl` package before
  the run), or prove the key from the flydsl source in the container, and record it in the report.

### F2 [MEDIUM] gemm: commit path taken for (N, K, M) never in the workset; hit key cannot show it
- Where: `_ov_gemm.py:328-329` (`routed`: any weight with M <= 256), `_ov_gemm.py:341-348`; `check_hits.py:50-51`
  (only `gemm > 0`).
- Evidence: workset = 5 (N, K) x M = 6B (`kit/build/ops/op_gemm.py`, `_ov_gemm.SHAPES/MEASURED_B`). The DSpark draft
  runs the same projections at M = 5B (`decode_op_shapes.md` section 3): at the A/B points M = 40 / 160 / 200, none
  in `_ROWS/_RING_ROWS/_RAGGED_ROWS` -> `gemm_decode._cfg` "json" path (checkout plain kernel +
  `_get_config(..., "GEMM-AFP8WFP8_A32_W32X32")`). Any other dense MXFP8 linear on the aiter route (DSpark KV-inject
  projections, Engram wkv: whether they use this route is UNVERIFIED) also lands there.
  The image path for those calls is `gemm_a8w8_blockscale` -> group32 tuned table (`gemm_op_a8w8.py:1346-1358`); that
  the json config equals the image's table row is UNVERIFIED.
- Note: overlay4 had the same gate, so abr2's -4.6..-4.9 % already includes this; it is not new risk, but it is an
  unmeasured part of the gemm delta.
- Fix: restrict `routed()` to `(N, K) in SHAPES` (+ optionally M in 6*MEASURED_B), or make the per-path keys default
  (they fire only at warmup/capture) and have check_hits WARN on `gemm_json_*` and on (N, K, M) outside the workset.

### F3 [MEDIUM] smoke_kfov5.py gemm reference is not the image kernel
- Where: `smoke_kfov5.py:62, 70-71`.
- Evidence: image `gemm_a8w8_blockscale` (group32 operands) -> `_blockscale_triton(group32=True)` lazily imports
  `aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale_group32` (`gemm_op_a8w8.py:1092-1099`), whose module level does
  `from aiter.ops.triton.gemm.basic.gemm_afp8wfp8 import gemm_afp8wfp8` (group32 file line 7). After the gemm entry
  loaded, that name is the checkout module, so `ref` runs the commit's plain kernel. For the json path the smoke
  compares a kernel with itself; for ring/ragged it compares commit vs commit-module code. The docstring and RUNPLAN
  4.1 ("gemm entry vs the image's aiter gemm_a8w8_blockscale", SNR >= 40) overstate what is checked.
- Fix: use a torch dequant reference (op_gemm.py `_deq` style: fp8 x 2^(e-127) per 1x32 / 32x32 block, fp32 matmul), or
  compute refs in a separate process with KFOV_OPS unset. Same caveat (by design, but say it) for mhc:
  `hb._kfov_orig` (smoke:38) are the checkout's own functions, not the image's.

### F4 [MEDIUM] moe: modules first imported while the checkout was in sys.modules are recorded, not checked
- Where: `_ov_moe.py:139-149, 164` (`INFO["new_shared_modules"]` only recorded); `sitecustomize.py:168-183` checks only
  the four editable names.
- Why: during the entry exec, `sys.modules["aiter.fused_moe"]` and the three kernel modules are the checkout copies. Any
  image module first imported in that window that does a module-level `from aiter.fused_moe import X` (or from one of
  the kernel modules) keeps the checkout object for the whole process, so the "true image fallback" of moe would
  silently run commit code. Whether such a module exists in the image is UNVERIFIED (mhc/smla/indexer load first and
  already import `aiter.fused_moe`, which narrows the set).
- Fix: in `_verify_isolation`, for each module in `new_shared_modules`, fail if any global is (or is a function whose
  `__globals__` is) one of `_STATE["ck"]` modules' dicts; at minimum surface `new_shared_modules` in check_hits as WARN.

### F5 [MEDIUM] smla: separate inverse-RoPE launch on the commit's "aiter"-combine rows (not in the measurement)
- Where: `_ov_smla.py:266-272`.
- Evidence: `_SPLIT_PLAN` rows 6..120 use combine "aiter" -> `skip_reduce=False` -> non-tuple output -> the shim runs
  `m._apply_inverse_rope` as an extra launch when `inv_rope` is passed. Production passes it unless the fp8 wo_a
  front end applies it (`deepseek_v4.py:2946-2956`, `deepseek_v4_hip.py:147-167`; which branch the image takes is ND
  per decode_op_shapes.md section 5). The Forge workset measured `inv_rope None` (`op_smla.py:7`). At B8 (T = 48, in
  the A/B) the per-op gain may therefore be partly eaten by up to one extra RoPE kernel per sparse layer.
  Semantics are correct; this is a measured-vs-integrated gap.
- Fix (measurement): add a hit key `smla_invrope_sep_n<n>` so the report can say whether it happened. (The checkout's
  `pa_decode_sparse` has `inv_rope_positions/inv_rope_cos_sin_cache` params, signature lines 113-114; using them is a
  new kernel path, out of scope for this A/B.)

### F6 [MEDIUM] mhc: commit path for every M in 1..256; only M = 6B measured; hit keys carry no M
- Where: `_ov_mhc.py:67-68` (gate), hit keys `mhc_boundary` / `mhc_norm`; `check_hits.py:55-57`.
- Evidence: workset M = 6B only (`op_mhc.py:33-39`). Draft rows M = 5B (40 / 160 / 200 at the A/B points) and any
  prefill chunk <= 256 rows reach the commit's per-M routing (`_gl_route`, `_gl_ksplit_nw`, `_hc_pm_line`,
  `_k2_xcd_affine`, `_k2_out_cache`, `_k2_flags`) at unmeasured M. Whether the DSpark draft layers call
  `hc_boundary_fused_deferred` is UNVERIFIED (decode_op_shapes says "as rows 1-5"). overlay4 had the same gate and abr2
  completed (indirect evidence for the earlier kernels only; 9c51a1a's RA/ROW_XCD K2 has not been compiled).
- Fix: key the hits by M (`mhc_boundary_M<m>`, `mhc_norm_M<m>`), add M = 40/160/200 to the smoke loop
  (`smoke_kfov5.py:40`), and decide explicitly whether draft M stays on the commit path.

### F7 [LOW-MEDIUM] check_hits does not emit warnings RUNPLAN tells the operator to read
- Where: `RUNPLAN.md:137-140` lists `moe_orig_rows`; `check_hits.py:62-70` warns only `idx_orig_rows*`,
  `topk_orig_*` (except e128), `moe_check_lt*`, `topk_check_mismatch`. `moe_orig_rows` cannot be judged anyway: the
  tool3 context-build prefill (R > 960) always produces it and the key carries no R.
- Also not warned: `smla_w<a>x<b>_n<n>` (table/generic route taken with unmeasured widths, `_ov_smla.py:255-256`, default
  `KFOV_SMLA_STRICT_WIDTH=0`), `smla_orig_untuned_n<6B>`, `moe_orig_*` other than rows / w_shape.
- Fix: put R in the key (`moe_orig_rows_R<R>`) and WARN when R <= 960; WARN on `smla_w*` and on
  `smla_orig_untuned_n{T}`.

### F8 [LOW] mhc fail-loud raises on consumer paths the shim does not host
- Where: `_ov_mhc.py:58-61, 97-98`.
- Evidence: image consumers can pass `emit_fp8=False` (`deepseek_v4_gfx95_dense.py:133-143`, `_wqkv_a_native_consumer`),
  `fake_quant=False` (`:175-177`), or call `materialize()` (`:155-156`; `deepseek_v4_fused_mhc._make_mhc_fusion`, only
  when attn_dp_size == 1). With a pm_line boundary these raise. Under the D config (DPA4, MXFP8 consumers) abr2 ran
  with the same logic, so not expected; noted because a config change (e.g. a different shared-expert route) turns it
  into a run failure, not a fallback.
- Fix: none needed for this A/B; keep it fail-loud.

### F9 [LOW] moe `_Swap` scope
- Where: `_ov_moe.py:172-191, 296-297`. Not thread-safe (integrator noted). Also: any lazy import of a NEW module
  during a covered call (first eager call compiles FlyDSL) runs with the checkout in sys.modules; same class as F4.
- Fix: run the first covered call (warmup) and then assert `set(sys.modules)` did not grow with modules binding
  checkout objects (extend the F4 check to after warmup, e.g. at first `_report` after READY).

## Not defects (checked, for the record)
- indexer guard (`_ov_indexer.py:95-107`) is read at call time: `_ROWS_PER_REQUEST` is a module global read inside
  the functions (`fp4_indexer_hip.py:761-782`, `candidate_blocks_hip.py:752, 806`), not baked into a cache key.
- topk wrapper reproduces the image develop path (`_set_current_hip_stream(raw_stream(dev))` + converted tensors).
- `_aiter_fused_moe_supports_output()` (`moe_runner/aiter.py:164-167`) follows `__wrapped__` of the moe wrapper ->
  the image signature (has `output`), and the checkout `fused_moe` accepts `output=` (checkout fused_moe.py:1185).
- Loader wrapper on the `aiter` package: image aiter has no `importlib.resources` / `pkgutil.get_data` /
  `__loader__` use (grep), so the wrapper's missing resource-reader methods do not matter there.
