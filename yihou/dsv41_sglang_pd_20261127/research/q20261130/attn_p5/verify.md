# P5 independent verification (fused inverse-RoPE + MXFP8 store epilogue) - 2026-11-30, n04-29

Scope: re-run the P5 op test, one in-process A/B point (P5 vs same-container P4 control), check the fused path is taken
(kernel table + trace order), check fallbacks, check the diff vs P4 is limited to the new path. All runs in
yihou-inproc-attn-p5 (ROCR 0,1, P5 overlay mounted ro; started by the P5 work, not by this check, left running).
GPUs 2,3, yihou-inproc-gemm-*, yihou-inproc-attn-sgl and yihou-inproc-v2-moe were not touched. Nothing deleted.

## Verdict
| # | claim (README.md) | check | result | verdict |
|---|---|---|---|---|
| 1 | files on node = local, md5s as listed | md5sum local + node | all 8 files identical, md5s = README table | PASS [FH] |
| 2 | backend diff vs P4 = p5_vs_p4_backend.diff (41 lines) | re-diff P4 overlay (9d5ba336) vs P5 | identical to the shipped diff | PASS [FH] |
| 3 | model diff vs 6be0d75ae = p5_vs_base_model.diff | image file pulled from attn-sgl (md5 4d9c4219), re-diffed | identical to the shipped diff | PASS [FH] |
| 4 | vendored kernels unchanged; driver only forwards out_mxfp8 | diff p4_vsmla/* P4 vs P5 | 3 files byte-identical; driver: `out_mxfp8=None` kwarg + forward (was hard-coded None) + comments | PASS [FH] |
| 5 | diff limited to the new path | code read of all hunks | see section 3; every behavioural hunk is gated on P5 request / tuple output | PASS [FH] |
| 6 | op test numbers | op_test_p5.py re-run, T 16,384, r2 + r0 | reproduced to 4 digits (table below) | PASS [FH] |
| 7 | p5-vs-p4q difference not attributed | new torch emulation of the epilogue | fp32 cos/sin emulation = P5 bytes (codes 99.99999%, E8M0 100%); bf16-table emulation vs P5 rel_fro 0.0030 (= op test p5-vs-p4q 0.0031): difference comes from the bf16 cos/sin tables of the current path | NEW [FH] |
| 8 | fused path taken in-process | kernel table + trace order, vfy_p5_trace_p16k | `inverse_rope_group_quant` 20 calls x 4.8 us (was 40); trace: the 20 `_sparse_mla_fp8` calls have no IRGQ after them; every IRGQ follows a late-tail `..._FP8_DSV4_MLA` call | PASS [FH] |
| 9 | TTFT -5 ms | vfy_p5_p16k vs vfy_p4ctl_p16k (reps 10 each) + trace run | P5 344.9 / 345.0 (trace) vs P4ctl 350.4 ms: -5.5 ms (-1.6%) | PASS [FH] (n=1 run per arm) |
| 10 | fallbacks | verify_fallback.py with p5 given + mock gating | driver None -> bf16 [T,64,512] (P3); driver returns None -> bf16 (P3) + warn; model request None for env off / inv_rope given / decode / seq_lens_cpu None / head padding / wo_a block 128 / max_pos > table | PASS [FH] |
| 11 | no fallback warning in P5 runs | grep runtime.log | 0 "[P4 vllm sparse prefill]" lines in all 3 points | PASS [FH] |

## 1. Op test re-run [FH] (node verify_op_t16k.json; GPU 0)
| kind | rel_fro woa vs ref opusq / p4q / p5 | p5 vs p4q act / woa (woa max_abs) | E8M0 eq / code eq | NaN p5/p4q | us p4q / p5 / p4 only / opusq |
|---|---|---|---|---|---|
| r2 | 0.0268 / 0.0500 / 0.0500 | 0.0031 / 0.0036 (0.0039) | 99.988% / 99.695% | 0 / 0 | 1,433 / 1,126 / 1,092 / 3,545 |
| r0 | 0.0268 / 0.0539 / 0.0539 | 0.0031 / 0.0037 (0.0039) | 99.990% / 99.696% | 0 / 0 | 950 / 655 / 607 / 1,511 |
README values: r2 1,440 / 1,129 / 1,094 / 3,534 us, r0 931 / 659 / 595 / 1,569 us; error columns equal to 4 digits.

## 2. Epilogue emulation + fallbacks [FH] (node verify_fallback.py / verify_fallback.json; T 4,096, r2, positions 777..)
- P5 returns `(float8_e4m3fn [4096, 32768], uint8 [4096, 1024])`.
- Emulation from the P4 bf16 output (fp32 inverse GPT-J RoPE, E8M0 = clamp(ceil(log2(amax/448)) + 127), e4m3 codes):
  fp32 table: codes 0.99999988 equal, E8M0 1.0 equal, deq rel_fro 4.2e-6. bf16 table: codes 0.99709, E8M0 0.99989
  (max 1 step), deq rel_fro 0.0030. So the epilogue is the stated math on the same P4 attention output, and the
  P5-vs-current difference is the cos/sin precision (P5 uses fp32, inverse_rope_group_quant gets bf16).
- Fallback outputs (driver unavailable, driver cannot address) are bf16 [T, 64, 512] from P3, identical to each other;
  vs P4 bf16 rel_fro 0.046 (P3 vs P4 kernels; pre-existing P4 fallback behaviour, unchanged by P5). The model then takes
  the unchanged inverse_rope_group_quant path because the output is not a tuple (code read).
- `_p5_cos_sin(freqs, 4873)` returns the 64k-row fp32 table, torch.equal to the op test's table.

## 3. Diff scope [FH code read]
- Backend: `_p4_vllm_sparse_prefill(p5=None)` - new block only when p5 is given; returns the tuple only when the driver
  succeeded; otherwise the old code path. `_forward_prefill_opus` swaps `_attend` only when P4 env on, P5 env on, request
  given, inv_rope None, positions length == num_tokens. `_forward_attention` only plumbs the kwarg to the opus prefill.
- Model: new helpers; request built only under the conditions listed; `o[:, tp_slice]` skipped only for a tuple (base would
  have raised on a tuple there); new first branch in `_project_wo_a` only for a tuple with wo_a_quant_freqs None.
- Not exercised at runtime here: the backend-side env check alone (model and backend read the same env var, so they
  cannot disagree in one process) and P5 env on with P4 env off (code read: backend never fuses, model gets bf16).
- Minor, not acted on: `_P5_COS_SIN` keys on `id(freqs_cis)`; a freed and re-allocated table could reuse an id. The
  model's freqs_cis live for the process, so this is not reachable in the paths read.

## 4. In-process A/B [FH] (node verify_iter/, preset dsv41_p2_tp2_dpa2_ep1_nofuse, ISL 16,384/rank, same env as round_p5.sh)
| point | P5 env | reps | TTFT ms | attn.<rest> ms |
|---|---|---|---|---|
| vfy_p5_p16k | 1 | 10 | 344.9 | 41.67 |
| vfy_p4ctl_p16k | - | 10 | 350.4 | 41.18 |
| vfy_p5_trace_p16k | 1 | 3 (trace) | 345.0 | 40.63 |
Kernel lines (one forward): `_sparse_mla_fp8_..._ADDR64_0` 20 x 1,247 us (P4 trace 1,172); `inverse_rope_group_quant`
20 x 4.84 us (P4 40 calls, 20 x ~313 us + 20 x 5 us); `batched_gemm_a8w8_mxscale_bpreshuffle` 40 x 290 us (P4 296);
late-tail `_sparse_mla_..._FP8_DSV4_MLA` 20 x 38 us unchanged. The `attn.<rest>` roll-up does not move with the
change (also noted in README); not investigated here.

## Artefacts (node /data/yihou/moefix_20261130/attn_p5/)
verify_all.sh (chain), verify_run.sh (run_t2.sh semantics, result dir under attn_p5), verify_fallback.py, verify_op_t16k.{json,log},
verify_fallback.{json,log}, verify_iter/{vfy_p5_p16k,vfy_p4ctl_p16k,vfy_p5_trace_p16k}/, verify_base_deepseek_v4.py (image
file used for the model re-diff), verify.status.
