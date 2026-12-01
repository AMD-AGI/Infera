# Independent check of P6 (vLLM fp8_e4m3 KV format in SGLang DSv4.1) - 2026-11-30

Checker: separate verifier agent. Node smci355-ccs-aus-n04-29, container yihou-inproc-kvfmt-a (ROCR 2,3), all GPUs idle
(0% use, 0% VRAM) before the runs. [FH] = I re-ran it or read it myself; [2H] = taken from README without re-running.
Nothing was deleted. New files exist only on the node under `/data/yihou/moefix_20261130/kvfmt/verify/` (+ `verify_op_test.{json,log}`).

## Verdict
| claim (README.md) | verdict | evidence |
|---|---|---|
| Overlay files the container runs = local overlay | CONFIRMED [FH] | md5 local == node `p6_vllm_kvfmt/` == in-container mounts (backend b7419010, pool 91948ee9, model 259bb07e, driver 2adcafd4, configurator 8e5f5308, store 34c29082) |
| Op test numbers | CONFIRMED, reproduced [FH] | re-run `op_test_p6.py` (T 16384, H 64, default kinds): every error metric equal to `op_test_p6_t16k_final.json` to all printed digits; only timings move (r2 P5/P6 1,198/1,150 us vs 1,205/1,146; r0 660/612 vs 658/613; r2big 1,196/1,115 vs 1,196/1,147; JIT store 526/526 us) |
| Attention error P6 = P5 vs fp32 (0.0767 / 0.0763 / 0.0767), P6 vs P5 rel_fro 0.0017-0.0018, no NaN | CONFIRMED [FH] | same json. Both arms have max_abs 44.7 / max_rel 274 vs fp32 on sampled rows (same in P5; not introduced by P6) |
| Store: q identical, K vs fp32 rel_fro 0.0266 both arms | CONFIRMED [FH], one omission | The model's path (JIT K-norm-RoPE, `store_jit_q`): uniform max_rel vs fp32 is **0.865** (V4 0.059), uniform vs V4 rel_fro 0.016, max_abs 16. README quotes max_rel 0.098, which is the Triton store's figure, not the JIT path's. Saturation not exercised (`frac_abs_gt_448` 0.0) |
| In-process TTFT: no measurable change | CONFIRMED [FH] | my A/B, same preset (TP2 DPA2 EP1 nofuse, ISL 16384, reps 10): P6 `v_p6_p16k` 346.4 ms, P5 `v_p5_p16k` 347.1 ms, P6 trace `v_p6_trace_p16k` (reps 3) 346.8 ms. README: P6 346.5-346.8, P5 347.0-347.3. Delta -0.7 ms, inside the spread of the 5 P5/P6 points |
| P6 env really active in P6 runs only | CONFIRMED [FH] | `[P6 vllm kv layout] uniform_fp8=True` 2x in r_v_p6_p16k.log, 0x in r_v_p5_p16k.log |
| Dequant / re-cast kernels gone | CONFIRMED [FH] | my P6 trace kernels_chunk0.tsv: no `_dequantize_k_cache_paged_kernel` (P5: 23 calls 0.184 ms), no `float8_copy_kernel_cuda` (P5: 38 calls 0.251 ms), clamp_scalar 38 calls (P5) -> 4+1 calls 0.049 ms (origin of the 4 remaining 11-us clamps not identified) |
| Cache read in place | CONFIRMED [FH] | kernel table: r2 layers `_sparse_mla_fp8 ... ADDR64_1` 18 calls 1,298.6 us/call (README 1,304), r0 `ADDR64_0` 2 calls 767 us, tail `BLOCK_H_32 ... ADDR64_1` 20 calls 23.4 us; generic `_sparse_mla ... MAIN_FMT_FP8_DSV4_MLA` gone. Code: `_p6_rows` = `buf.view(-1, 1, 512)` with is_contiguous assert (backend :224-231); no copy before `drv.sparse_mla_fp8_fwd` |
| Store / compressor kernels switch to KVLayout 3 | CONFIRMED [FH] | `fused_k_norm_rope_flashmla<..., KVLayout 3>` 40 calls 2.007 ms; `flash_c2_decode_kernel<..., KVLayout 3>` 3; `flash_c1_decode_kernel<..., KVLayout 3>` 1 |
| Sum of device kernels 439.56 -> 438.66 ms | CONSISTENT [FH] | my P6 trace: 438.40 ms (same awk rule: rows not starting `hip` / `aten::`) |
| Generate sanity: same answers P5 vs P6 | CONFIRMED [FH] (read, not re-run) | s_p5 / s_p6 / s_p6b result.json: 391; primes 2,3,5,7,11,13...; "Il fait beau aujourd'hui et nous irons au parc."; needle 48213, all 3 runs. Reasoning text diverges; s_p6 vs s_p6b also differ (same overlay md5s, both runs after the last overlay edit 09:22). P5 run-to-run not measured |
| Capacity: "token-capacity change not measured" | MEASURED in existing logs [FH] | sanity logs, same mem-fraction 0.80: `max_total_num_tokens` P5 32,486,144 -> P6 38,423,296 (+18.3%) |

## D / transfer requirement list vs code
| requirement (README "Still needed") | verdict | code read [FH] |
|---|---|---|
| D reads go through `_p6_forward_generic`, eager only | CONFIRMED | backend :3645 `if _p6_enabled(pool): return self._p6_forward_generic(...)`; its docstring (:3470-3473) states "Not graph-capturable". With the env there is no V4 fallback (:3509 raises). So D with CUDA graphs is a real blocker, not only "not tried" |
| DSpark files have own `uniform_fp8` branches | CONFIRMED | image `models/deepseek_v4_dspark.py:273` and `:862` reference `pool.uniform_fp8`; not exercised |
| PD handshake compares `pd_kv_layout()` = "uniform_fp8" | CONFIRMED | pool overlay :1892-1895 returns `KVLayout.UNIFORM_FP8.value`; `disaggregation_utils.get_pd_kv_layout` :1937-1942; mismatch raises in `disaggregation_common_conn.py:1476-1482`; also part of `kv_layout_signature` (utils :356-371) |
| Mooncake page copies layout-agnostic | PLAUSIBLE | regions are built from the pool's buffer info (`storage.regions(...)` ptrs/lens/item_lens, utils :1846-1861), i.e. byte ranges; I did not trace item_lens down to the 512-B row. Not run |
| HiCache: non-page-aligned backup/load raises | CONFIRMED | image `hybrid_pool_assembler.py:579-582` `_dsv4_region_page_aligned_only` = layout not in ("v4","index_fused","pa_nd") -> True for "uniform_fp8" (pool overlay :419); `memory_pool_host.py:516` (backup) and `:635` (load) raise when `page_aligned_only`. With mandatory P HiCache this must be checked before e2e |

## Commands (node)
```
docker exec -e SGLANG_DSV4_VLLM_KV_LAYOUT=1 -e SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1 -e SGLANG_DSV4_P4_VLLM_SPARSE_PREFILL=1 \
  -e SGLANG_DSV4_P5_FUSED=1 yihou-inproc-kvfmt-a python3 /kvfmt/op_test_p6.py --out /kvfmt/verify_op_test.json
/data/yihou/moefix_20261130/kvfmt/verify/verify_ab.sh v_p6_p16k p6 --reps 10
/data/yihou/moefix_20261130/kvfmt/verify/verify_ab.sh v_p5_p16k p5 --reps 10
/data/yihou/moefix_20261130/kvfmt/verify/verify_ab.sh v_p6_trace_p16k p6 --reps 3 --trace
```
`verify_ab.sh` = round_p6.sh's env set (GU_ITLV=0, P3, P4, P5_FUSED, + VLLM_KV_LAYOUT for p6), same preset args, direct
`profile_prefill.py` with `--result-dir /kvfmt/verify/NAME` (so nothing is written under `work/`). Results:
`/data/yihou/moefix_20261130/kvfmt/verify/{v_*/,r_v_*.log,status}`.

## Open
- Origin of the 4 remaining `launch_clamp_scalar` calls (11 us each) in P6.
- JIT-path uniform K max_rel 0.865 vs fp32: which elements (likely near-zero values) - not examined.
- Decode graph capture, HiCache unaligned copy, Mooncake e2e transfer: none run.
