# Independent check of attn/README.md (P4: vLLM gfx950 fp8 sparse-MLA prefill in SGLang) - 2026-11-30

Checker: separate agent, same node (smci355-ccs-aus-n04-29), container yihou-inproc-attn-sgl (ROCR 0,1; idle before use;
yihou-inproc-sgl-p3 idle = `sleep infinity` only). vLLM container yihou-inproc-v2-moe used for file reads only (no GPU work).
New node files only under `/data/yihou/moefix_20261130/attn/verify/` (op_t16k*.json/log, fallback_test.py/.log,
run_verify.sh/.status, work/v_*). Nothing deleted.

## Verdict
| # | README claim | check | verdict |
|---|---|---|---|
| 1 | Overlay diff vs P3 is only the new path | local `diff overlays/p3_fp8/... overlays/p4_vllm_smla/...` (P3 md5 687f8eb5, P4 9d5ba336) == `p4_vs_p3.diff` byte for byte; 3 hunks: module helpers (`_P4_KV_SPLITS`, `_p4_warn_once`, `_p4_vsmla_driver`, `_p4_unit_scale`), new staticmethod `_p4_vllm_sparse_prefill`, and the `_attend` selector in `_forward_prefill_opus` (P4 > P3 > OPUS). No other line changed. Node copies have the same md5s. [FH] | CONFIRMED |
| 2 | Vendored kernels are verbatim from the vLLM image aiter 0.1.29 | `sparse_mla_fp8_gluon.py` vs image file (md5 9224a367): only a header comment + the `_epilogue_store` import re-pointed to `.sparse_mla_gluon`. `sparse_mla_gluon.py` vs image (ded70b32): header comment only. driver.py (AST per function): `_fp8_plan`, `_fp8_paged_map`, `_sparse_mla_fwd_gfx950_fp8`, `_mla_num_splits`, `_check_out` identical to `aiter/ops/triton/attention/sparse_mla.py`; `_launch_splits`, `_check_epilogue` identical to `aiter/ops/triton/attention/pa_decode_sparse.py` (README attributes all to the sparse_mla driver - provenance wording only); `_i32`, `sparse_mla_fp8_fwd` new. [FH] | CONFIRMED (minor provenance note) |
| 3 | Op-level error at parity with P3; no NaN | re-ran `op_test_p4.py` (md5 a8bb9c69) unchanged, GPU 0: all error numbers reproduce exactly (same seeds) - see table A. [FH] | CONFIRMED |
| 4 | Op-level us/call | re-run within ~3% of README (table A). [FH] | CONFIRMED |
| 5 | Overlay path taken in-process | P4 kernel table (`s_p4_trace_p16k/kernels_chunk0.tsv`): `23.4394 20 1171.97 _sparse_mla_fp8_BLOCK_H_64_ROPE_TAIL_0_LAZY_LOG2_8_ADDR64_0_HEAD_BLOCKS_1`; no `MAIN_FMT_FP8_SCALAR` line left (all 20 prefill sparse calls moved); only other `_sparse_mla` line is the unchanged late tail `20 x 38.25 _FP8_DSV4_MLA`. 0 "P4 vllm" warnings in both P4 runtime.logs and in my P4 rerun log. [FH] | CONFIRMED |
| 6 | TTFT 371.5 -> 350.1 ms, attn.<rest> 65.35 -> 41.73 | values present in the .md files (P3 `s_ep1_a4w4_nofuse_p3_p16k`, P4 `s_ep1_a4w4_nofuse_p4_p16k`, P4 trace 350.3). My reruns (table B): P4 351.2 / 41.39; P3 env with P4 overlay 372.2 / 65.56. Delta reproduces: -21.0 ms (-5.6%) vs README -21.4 (-5.8%). Two runs per arm in total now; spread ~1 ms. [FH] | CONFIRMED |
| 7 | Kernel time 46.8 -> 23.4 ms/forward; vLLM 21.1 ms | P3 trace: 45.0208 (18 x 2,501.15) + 1.7973 (2 x 898.65) = 46.82; P4 23.44; vLLM `v_trace_p16k_c/kernels_chunk16384.tsv`: `21.1405 20 1057.02 _sparse_mla_fp8_BLOCK_H_64 ... ADDR64_1_HEAD_BLOCKS_1.kd`. My P3-env trace: 45.36 + 1.76 = 47.12. [FH] | CONFIRMED |
| 8 | Env unset -> overlay behaves as P3 overlay / OPUS | with P4 overlay mounted: (a) P3 env only -> kernel table has `_sparse_mla_..._FP8_SCALAR` (18 x 2,520 + 2 x 878), no `_sparse_mla_fp8`; TTFT 372.2 (P3-overlay run 371.5). (b) no P3/P4 env -> `aiter::pa_sparse_prefill_gfx950_opus_fwd` 20 x 3,442 us, no P3/P4 kernel; TTFT 392.4, attn.<rest> 84.27. [FH] | CONFIRMED |
| 9 | P4 falls back to P3 if vendored import fails or kernel cannot address the call | `fallback_test.py`: (import) `sys.modules[...p4_vsmla]=None` -> driver None, one warning, output `torch.equal` to P3 = True; (none) driver forced to return None -> one warning, `torch.equal` to P3 = True. Code read: driver also returns None for H not in {8..128}, empty cache, or unmappable paged layout. [FH] | CONFIRMED |
| 10 | Correctness on real model inputs | not checked by README nor here: op test uses synthetic N(0,1) q/kv and random top-k; no logits/accuracy comparison of the model with P4. | OPEN |

## A. Op-level (README run -> my rerun), T=16,384, H 64
| kind | p3 us | p4 us | p4k us | rel_fro vs fp32 ref opus / p3 / p4 | max_abs p3 / p4 | p4 vs p3 all rows | NaN |
|---|---|---|---|---|---|---|---|
| r2 | 2,251 -> 2,246 | 1,129 -> 1,158 | 1,075 -> 1,071 | 0.0019 / 0.0413 / 0.0422 (identical) | 0.149 / 0.215 (identical) | 0.0466 | 0 |
| r0 | 789 -> 787 | 616 -> 616 | 599 -> 598 | 0.0020 / 0.0456 / 0.0466 (identical) | 0.152 / 0.158 | 0.0467 | 0 |
| r1 | 2,280 -> 2,273 | 1,164 -> 1,162 | 1,088 -> 1,090 | 0.0019 / 0.0417 / 0.0432 (identical) | 0.160 / 0.158 | 0.0468 | 0 |
| r2 q x4 | 2,249 -> 2,253 | 1,166 -> 1,164 | 1,107 -> 1,110 | 0.0020 / 0.0846 / 0.0862 (identical) | 0.686 / 0.683 | 0.0818 | 0 |
p4k vs p4 max_abs = 0.0 in all kinds (p4 = kernel + cast only). OPUS us: 3,240/1,296/3,285/3,299 -> 3,229/1,312/3,295/3,283.
Files: node `attn/verify/op_t16k.json`, `op_t16k_qmul4.json` (+ .log).

## B. In-process prefill ISL 16,384/rank, TP2 DPA2 EP1 nofuse a4w4 (argv = run_t2.sh dry-run; env SGLANG_USE_AITER_MOE_GU_ITLV=0 + below)
| point (node attn/verify/work/) | overlay | P3 env | P4 env | reps | TTFT ms | attn.<rest> ms | c2+kvsrc layer attn.<rest> |
|---|---|---|---|---|---|---|---|
| README s_ep1_a4w4_nofuse_p3_p16k | P3 | 1 | - | 10 | 371.5 | 65.35 | 3.488 |
| README s_ep1_a4w4_nofuse_p4_p16k | P4 | 1 | 1 | 10 | 350.1 | 41.73 | 2.150 |
| v_p4_reps10 | P4 | 1 | 1 | 10 | 351.2 | 41.39 | 2.180 |
| v_p3env_reps10 | P4 | 1 | - | 10 | 372.2 | 65.56 | 3.477 |
| v_p3env_trace | P4 | 1 | - | 3 (trace) | 372.2 | 63.79 | 3.361 |
| v_noenv_trace | P4 | - | - | 3 (trace) | 392.4 | 84.27 | 4.454 |
All rc=0 (run_verify.status). README P3 point ran in yihou-inproc-sgl-p3 (ROCR 0-3, TP2 -> GPUs 0,1), P4 points in
yihou-inproc-attn-sgl (ROCR 0,1); same image lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111. My reruns all in yihou-inproc-attn-sgl.

## Notes (not changed, for the owner)
- README section 2 says driver.py is a subset of the aiter sparse-MLA driver; two helpers come from `pa_decode_sparse.py` (code identical).
- [FH code read] an empty cache tensor (`cache.numel()==0` or empty extra) makes the driver return None -> P3 fallback with a one-time
  "could not address" warning. Whether serving ever passes an empty workspace (e.g. very short requests) was not checked.
- Model-level numerics (item 10) and PD-serving behaviour remain unmeasured.

Container yihou-inproc-attn-sgl left running (it was running before this check; not started by me).
