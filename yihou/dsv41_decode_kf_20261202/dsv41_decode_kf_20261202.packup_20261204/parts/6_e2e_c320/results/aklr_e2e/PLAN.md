# AKLR e2e on the SGLang 1.0 nightly 2P1D c320 baseline: PLAN (2026-12-02)

Goal: measure end to end how much the existing AKLR (AMD-AGI/AKLR main 7ce3f94) routes speed up the native nightly
2P1D p2d4 DSv4.1-Flash AgentX c320 control (REPRODUCE.md Part C3; v226nq crusoe 187,918 tok/s/GPU), and which routes fire.

## 1. Stack facts (first-hand)
- Image lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201: `importlib.metadata.version("sglang")` =
  `1.0.0.dev20261201+g5d521f0d2a` (public `1.0.0.dev20261201`); aiter 581579ab has no `aiter.plugin`
  (probe: ModuleNotFoundError); flydsl 0.4.2; Triton 3.8; image ships a second sglang plugin `sgl_amd_mono`
  (inert without --enable-amd-monokernel; left loaded in both arms, SGLANG_PLUGINS not set).
- Source read: sglang 5d521f0d2a exported to `src_5d5/` (from research/nightly_why/sglang_git).
- Model: o_groups 8, 64 heads, hidden 5120, 384 experts top 6 + 1 fused shared, model_type deepseek_v41.
- D = TP4 DPA4 EP4 (attention TP 1 per rank: 64 heads, 8 wo_a groups); P = TP2 DPA2 EP2.

## 2. Route-by-route portability (AKLR route vs the 1.0 call site)

| AKLR route (target) | Version policy | 1.0 call site | Verdict |
|---|---|---|---|
| `dsv4_compression_metadata` (`kernels.ops.attention.dsv4.metadata_kernel.init_compression_metadata`) | 0.5.23 | same signature, same 9 outputs (metadata_kernel.py:252, :150-215); callers alias it, HookRegistry `_propagate_patch` rewrites aliases | **portable** -> admitted |
| `deepseek_v4_hc_boundary` / `_post` (`kernels.ops.layernorm.mhc_boundary_hip._hc_boundary_partials`) | 0.5.23 | same signature (mhc_boundary_hip.py:622), `_hc_boundary_use_prefill(m, has_post, has_combine, x)` same, called from `hc_boundary_fused_deferred`; whether the 1.0 decode path reaches it (vs the new `mhc_post_combine_norm_decode`) is decided at runtime (trace) | **portable** -> admitted |
| `deepseek_v4_wo_a_mxfp8` (`models.deepseek_common.amd.deepseek_v4_hip.wo_a_fp8_grid_matmul`) | 0.5.23 | still a module attribute of deepseek_v4_hip (alias of gfx95_dense.wo_a_fp8_grid_matmul, deepseek_v4_hip.py:33); deepseek_v4.py:597 calls `_hip.wo_a_fp8_grid_matmul(o, wo_a, fp8_grid, emit_fp8=)`; `Mxfp8Activation(q, scale)` unchanged | **portable** -> admitted; but the only schema is `n_groups4` (attention TP2); DPA (8 groups) expected `no_schema` |
| `deepseek_v4_router` (`layers.moe.topk.select_experts`) | 0.5.23 | signature same, but 1.0 V4.1 routing sets `sqrtsoftplus_log1p=True` and `fused_gate_packed_ids` (deepseek_v2.py:826-836, topk.py:3044) which the route does not check; decode uses the split-K router (`router_logits_partials`, deepseek_v2_hip_moe.py:45-54) on which the route falls back anyway | **not portable** (semantics changed) |
| `dsv4_sort_quant` (around `apply_aiter_small_moe_sort_patch`) | 0.5.23 | declines `expert_mask`; EP>1 + aiter runner always sets expert_mask (token_dispatcher/standard.py:242-258); 1.0's own patch now fuses the mxfp8 quant for hidden % 512 (5120) itself | **not applicable** (EP4/EP2) |
| `dsv4_moe_experts_route` (`AiterRunnerCore.run`) | 0.5.23 | declines `quant_info.expert_mask is not None` = every EP call | **not applicable** (EP) |
| `dsv4_decode_route` (`attention.hip_flash_mla.aiter_sparse_decode_fwd`) | 0.5.23 | route requires the 584-byte V4 fp8 pool; 1.0 on gfx950 + aiter_sparse selects KVLayout.V41 (deepseek_v4_memory_pool.py:213-246) and sends it to the new `compact_attention_hip` (hip_flash_mla.py:66-96); split tables tuned for 16/32 heads (we run 64) | **not portable** (KV layout changed) |
| DSpark step / verify logits routes | 0.5.23 | `DsparkDraftSampler._build_megakernel_steps` no longer exists; admitting would end the start (resolve_name) | **not portable** |
| aiter-provider ops (fused_moe, fp8_paged_mqa_logits indexer, mla, mhc_*) | n/a | need `aiter.plugin`; absent in 581579ab | **unreachable** |
| DSv4.1 monokernel | 0.5.23 spec | needs --enable-amd-monokernel, TP-only, <=48 rows, MoRI PD | **not applicable** |
| `deepseek_v2` MoE forward_normal, `dsa_backend._forward_tilelang` | `>=0.5.23.dev20261120` (admits 1.0 as is) | hooked in both AKLR arms without the overlay; V4.1's fp4 experts / EP / hash layers fall back (`experts_fall_back`), DSA backend not used by DSv4 | hooked, expected always fallback |

## 3. Install / enable (minimal overlay)
- `aklr_src/` = clone 7ce3f94 (no .git) + one patch `aklr_admit_targets.patch` (hook.py): env
  `AKLR_SGLANG_ADMIT_TARGETS=<comma targets>` admits those routes on any sglang release; nothing else changed.
- Wheel `wheel/aklr-0.1.dev0+g7ce3f94.yihou-py3-none-any.whl` (uv build, SETUPTOOLS_SCM_PRETEND_VERSION). In every engine
  container (P0, P1, D0): `pip install --no-deps --no-index /aklr_whl/aklr-*.whl` before launch_server (lib8a `PD_PRE`).
- Env (AKLR arm only): `AKLR_SGLANG_PLUGIN=1 AKLR_TRACE=all AKLR_KERNEL_CACHE_DIR=/cache/aklr
  AKLR_SGLANG_ADMIT_TARGETS=<the 3 portable targets>`; default `AKLR_MIN_SPEEDUP` 1.05. Evidence of firing: `[aklr ...]`
  trace lines (one per distinct Point, served|fallback + reason) in each server.log.
- Probe in the image (n06-33): plugin registers, "aklr hooks 5 sglang functions" (3 admitted + 2 range-admitted).

## 4. Runs (openai n06-33, job 37266, pool r-1202162014-09f4)
- Kit on NFS `/perf_apps/yihou/dsv41_aklr_e2e_20261202/` (scripts/, wheel/, logs/). Launcher
  `launch_oai_aklr_yihou.sh <tag> <aklr 0|1> 320` = launch_nt1s config on openai (go_oai_aklr = go_oai_nightly + AKLR hooks;
  s3_pd_2p1d4_8a/lib8a = +PD_PRE/PD_CHECK). Client = run_point.sh FAST c320 1200 s, semianalysis_cc_traces_weka_062126.
- A: `n633ak` AKLR on (+ aklr_check.sh: 3 chats + trace grep after the smoke). B: `n633ab` AKLR off, same node.
