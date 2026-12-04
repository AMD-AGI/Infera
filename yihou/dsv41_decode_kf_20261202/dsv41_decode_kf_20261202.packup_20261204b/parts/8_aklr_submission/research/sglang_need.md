# Are SGLang PRs needed beyond AKLR for the overlay5 ops? (2026-12-04, read-only research)

Scope: the six call sites ab_overlay5 / ab_overlay5q patch on the D engine (SGLang 1.0 nightly 5d521f0d2a, aiter 581579ab).
Question per site: hooked by AKLR on 1.0 today / hookable by a new AKLR route / needs an sglang change.
Paths below: `K` = yihou/dsv41_decode_kf_20261202, `S` = `K/aklr_e2e/src_5d5/python/sglang` (sglang 5d521f0d2a export),
`A` = `K/aklr_e2e/aklr_src` (AKLR 7ce3f94 + admit patch), `O` = `K/forge/ab_overlay5`. All code reads first-hand unless marked.

## Answer (short)
- For HOOKING, no sglang change is required for any of the six sites: each is a module-level function (or package attribute)
  that sglang's own HookRegistry can wrap and propagate (evidence per row below). Every one needs a NEW or EXTENDED AKLR route;
  none is served by AKLR on 1.0 today.
- What does need work outside sglang: (1) AKLR route version policy must admit 1.0 (today all DSv4 routes are `0.5.23`;
  the e2e used the local `AKLR_SGLANG_ADMIT_TARGETS` patch, `K/aklr_e2e/aklr_admit_targets.patch`); (2) the Forge commits
  edit kernel modules that live in sglang and aiter (`K/forge/ab_overlay5q/sitecustomize.py:67-78` EDITABLE), so an AKLR
  route must carry those kernels as AKLR ops. Upstreaming those kernel edits as sglang PRs is an option, not a requirement
  for the hook.
- Namespace trap: CONFIRMED as an overlay deployment issue (it depends on the top-level `sglang/__init__.py` executing);
  AKLR is loaded through sglang's plugin entry point, which does not depend on it. Caveat in section 3.

## 1. How AKLR reaches sglang (mechanism)
- Entry point `[project.entry-points."sglang.srt.plugins"] aklr = "aklr.plugins.sglang:register"` (`A/pyproject.toml:26-27`).
  `register()` imports every route module then `hook.install()` (`A/aklr/plugins/sglang/__init__.py:21-45`).
- `install()` registers each declared route as `HookRegistry.register(target, step, HookType.AROUND)` when the installed
  sglang matches the route's `versions` or (overlay patch) the target is in `AKLR_SGLANG_ADMIT_TARGETS`
  (`A/aklr/plugins/sglang/hook.py:85-121`, admit at :91-98). A route returning `FallbackReason` runs sglang's original
  (`hook.py:139-144`); under Dynamo compilation the original runs unless the route is `eager` (`hook.py:148-154`).
- sglang side: `load_plugins()` runs plugins then `HookRegistry.apply_hooks()` (`S/srt/plugins/__init__.py:103-141`); it is
  called at scheduler process start (`S/srt/managers/scheduler.py:7526-7527`), i.e. before model construction.
  `_apply_target` resolves `module.attr` with `pkgutil.resolve_name`, `setattr`s the wrapper (`S/srt/plugins/hook_registry.py:181-290`)
  and `_propagate_patch` rebinds every module global that `is` the original (`hook_registry.py:292-347`). It does NOT rebind
  references held in instances, closures, dicts or defaults (code read of :320-347).
- Targets outside the `sglang.` namespace are already used by AKLR: `sgl_kernel.top_k.fast_topk_transform_fused`
  (`A/aklr/plugins/sglang/layers/dsa_backend/api.py:55`). `install()` treats a missing non-sglang package as absent, not fatal
  (`hook.py:104-111`).
- On 1.0 nightly AKLR hooked 5 functions: 3 admitted (`init_compression_metadata`, `_hc_boundary_partials`,
  `wo_a_fp8_grid_matmul`) + 2 range-admitted (`DeepseekV2MoE.forward_normal`, `dsa_backend._forward_tilelang`)
  (`K/aklr_e2e/RESULT.md:39-49`, launcher list `K/aklr_e2e/scripts/launch_oai_aklr_yihou.sh:9-10`). None of the six overlay
  sites below is among them.

## 2. Per call site

| op | site the overlay patches | how sglang reaches it (1.0) | AKLR on 1.0 today | new AKLR route possible without sglang change? | sglang change required? |
|---|---|---|---|---|---|
| gemm | `sglang.kernels.ops.gemm.mxfp8_aiter_gfx95.aiter_mxfp8_blockscaled_linear` (`O/_ov_gemm.py:55-75`) | lazy `from ... import` inside `dispatch_block_fp8_mxfp8_linear` (`S/srt/layers/quantization/fp8_utils.py:1054,1081-1086`), result stored in `Fp8LinearMethod.w8a8_mxfp8_linear` at `__init__` (`S/srt/layers/quantization/fp8.py:578-580`) | not hooked (no route on this target; `wo_a_fp8_grid_matmul` route is a different function and fell back every call, `RESULT.md:46-47`) | yes: the stored reference is taken after `load_plugins()` (scheduler.py:7527 precedes model build), so it is the wrapped attribute. Route must carry the 950c607 GEMM (it edits `aiter.ops.triton.gemm.basic.gemm_afp8wfp8`, `sitecustomize.py:75`) | no |
| smla | `sglang.srt.layers.attention.hip_flash_mla.aiter_sparse_decode_fwd` (`O/_ov_smla.py:299-352`) | module-global call from `flash_mla_with_kvcache_entrypoint` (`S/srt/layers/attention/hip_flash_mla.py:216-217`), which radix calls (`deepseek_v4_backend_hip_radix.py:3479`) | target already has AKLR route `dsv4_decode_route` (`A/aklr/plugins/sglang/layers/sparse_mla/dsv4_decode_route.py:61`), pinned 0.5.23, not admitted in the e2e; its contract serves 64 heads only with no extra cache and 17<=n<=64 (`:80-102`), which the overlay's measured calls (extra cache present, `_ov_smla.py:219-220`) do not meet | yes: extend/replace that route (same target; a second AROUND route would stack, `hook_registry.py:247-257`). Route must carry 7c59eef kernels (edits aiter `pa_decode_sparse`, gluon `sparse_mla`, sglang `sparse_decode_reduce_hip`, `sitecustomize.py:73-74`) | no |
| mhc | `mhc_boundary_hip.hc_boundary_fused_deferred` + `.rmsnorm_with_sinkhorn` (`O/_ov_mhc.py:120-207`), plus rebinding module globals in 2 binders (`sitecustomize.py:79-82`) | module-level `from ... import` in `deepseek_v4_fused_mhc.py:34-36` (call :492) and `deepseek_v4_gfx95_dense.py:13` (calls :138,:169,:175) | not hooked; AKLR hooks the inner `_hc_boundary_partials` (served on D for some rows, `RESULT.md:43-45`), a different split of the same work | yes: two AROUND routes on the two functions; `_propagate_patch` does the binder rebinding the overlay does by hand. The pair shares state (`_Coef` with pm_line/ysq consumed by the fused K2, `_ov_mhc.py:128-137,168-174`) - whether AKLR's one-op-per-route contract accommodates a cross-route coefficient object is UNVERIFIED. Kernels: 9c51a1a edits sglang's `mhc_boundary_hip` and `rmsnorm_fake_quant_amd_gfx95` (`sitecustomize.py:68`); AKLR must carry them | no (for hooking); the kernel edits are in sglang source, so an sglang PR is one optional way to ship them |
| moe | `aiter.fused_moe.fused_moe` (`O/_ov_moe.py:12-23`) | `from aiter.fused_moe import fused_moe` at every `AiterRunnerCore.run` call (`S/srt/layers/moe/moe_runner/aiter.py:204`); sglang's `apply_aiter_small_moe_sort_patch` (called from AiterRunnerCore init, `aiter.py:174-177`) captures `fm.fused_moe` and installs a wrapper that only sets ContextVars and calls it (`S/kernels/ops/moe/moe_sorting_small.py:808,862-921,1101`) | not hooked: `dsv4_moe_experts_route` on `AiterRunnerCore.run` declines every EP call (`K/aklr_e2e/PLAN.md` section 2; route `A/.../dsv4_moe_experts_route.py:139`); aiter-provider fused_moe needs `aiter.plugin`, absent (`RESULT.md:63-64`) | yes, two options: target `aiter.fused_moe.fused_moe` (applied at load_plugins, so sglang's later wrapper captures the AKLR wrapper and stays on the chain, code read above), or extend the `AiterRunnerCore.run` route to EP. Route must carry 97b6aa9's edits to `aiter.fused_moe` + 3 FlyDSL modules (`sitecustomize.py:76-77`); the overlay needed a two-copy loader because aiter's `torch_compile_guard` op name collides (`_ov_moe.py:25-36`) - an AKLR copy may hit the same collision, UNVERIFIED | no |
| indexer | `low_ratio_backend_hip.low_ratio_index_topk_hip_decode` / `_extend` + radix rebind (`O/_ov_indexer.py:119-219`) | module-level `from ... import` in `deepseek_v4_backend_hip_radix.py:80-88`, calls :3508,:3518 | not hooked (AKLR's DSA indexer routes target `dsa_indexer.Indexer`, not used by DSv4, `RESULT.md:49`; aiter-provider `fp8_paged_mqa_logits` needs `aiter.plugin`, `RESULT.md:63`) | yes for hooking (`_propagate_patch` covers radix's from-import). But the overlay route reads sglang private internals (`m._indexer_inputs`, pool buffers, publishes `backend.candidate_masks`, `_ov_indexer.py:164-196`; `_indexer_inputs` at `S/srt/layers/attention/dsv4/low_ratio_backend_hip.py:150`), so an AKLR route on this target is coupled to private sglang API (fragile across nightlies, not a blocker). Kernels: 607d64c edits sglang `fp4_indexer_hip`, `candidate_blocks_hip` and 2 aiter FlyDSL modules (`sitecustomize.py:69-72`); AKLR must carry them | no (for hooking); kernel edits are in sglang source - sglang PR optional |
| topk | package attribute `aiter.topk_gating` (`O/_ov_topk.py:14-23,45`) | `from aiter import topk_gating` at every call (`S/srt/layers/moe/topk.py:1670`) | not hooked; `deepseek_v4_router` on `select_experts` judged not portable on 1.0 (`RESULT.md:56-57`) | yes: target `aiter.topk_gating`. Note `_propagate_patch` also rebinds `aiter.ops.topk.topk_gating` and any other module global holding the original (`hook_registry.py:331-346`), broader than the overlay (package attr only); the route must fall back outside its contract. Kernel = aiter main 826369e9a `topk_gating_kernel_opt_vwave` (`_ov_topk.py:1-3`): an AKLR op or an aiter bump | no |

## 3. Namespace-package activation trap
- Observation (second-hand, forge2 debug, `K/forge/RESULT.md:195-198`, `K/mission.md:174-177`): in the D container,
  cwd `/sgl-workspace` + `python3 -m sglang.launch_server` (`K/aklr_e2e/scripts/s3_pd_lib8a.sh:196`) makes `sglang`
  resolve to the repo root `/sgl-workspace/sglang` as a namespace package (loader None); submodules still resolve through
  the editable finder; `sglang/__init__.py` does not run, in either arm.
- The overlay activated on execution of the top-level `sglang` package (`K/forge/ab_overlay5/sitecustomize.py` Finder,
  pre-fix; fix in `K/forge/ab_overlay5q/sitecustomize.py:1-3,326-350`). That assumption is the overlay's, so the trap is
  a deployment issue of the overlay: CONFIRMED by code read.
- AKLR is not exposed to it: it loads via `load_plugins()` from the scheduler process (`scheduler.py:7527`), and the e2e
  log shows the plugin loaded in every engine process (`RESULT.md:39`).
- Caveat, not a conclusion: the same mechanism means the native image skips `sglang/__init__.py` (`S/__init__.py:1-25`:
  `_redirect_third_party_caches()`, `install_logging_once()`, rocprofiler cleanup) on D. Whether that matters, and whether
  it is an image/launch packaging defect, is not measured. The exact finder order (PathFinder namespace before the
  setuptools editable finder) is UNVERIFIED by me (not reproduced in the image).

## 4. Open items found while reading (not acted on)
- `K/aklr_e2e/PLAN.md` section 2 says 1.0 on gfx950 selects `KVLayout.V41` (-> `compact_attention_hip`). The default
  `SGLANG_DSV4_KV_LAYOUT` is `"v4"` (`S/srt/environ.py:2204`), which returns `KVLayout.V4` (`S/srt/mem_cache/deepseek_v4_memory_pool.py:227-228`),
  and the overlay's smla table route (non-compact only, `_ov_smla.py:262-263`) hit in serving (`mission.md` 06:10:59Z dbg4:
  smla_n6..n48). No `SGLANG_DSV4_KV_LAYOUT` is set in the e2e scripts/cmds (grep). So the V41 claim looks inconsistent
  with these reads; which layout D actually ran is UNVERIFIED (a pool log line or one probe would settle it).
- Torch compile: the D cmd has no torch-compile flag (`K/aklr_e2e/results/n633ak/engines/cmd_d0.txt`, grep); AKLR routes
  are inert under Dynamo unless `eager` (`hook.py:148-154`). Whether any of the six sites is traced by Dynamo on D is
  UNVERIFIED.
- Upstream note: forge reports MegaMoEV2 in aiter main is "not reached without sglang changes" (`K/forge/RESULT.md:188-189`);
  that path is outside the six overlay ops.
