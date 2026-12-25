# overlay5 hit counts vs architecture (tool3 absm5_b{8,32,40}, per D rank), 2026-12-04
Read-only derivation. Paths: S = research/sgl5d5/python/sglang/srt, T3 = measure/tool3_nt/bench/profile_decode.py.
[FH] code read / given data; [INF] arithmetic fit, not proven; UNVERIFIED = neither code nor data shows it.
## Counted forward invocations (Python-side counters: eager + capture warmup + capture, never replays)
- capture_one = 2 warmup + 1 capture forward (S/model_executor/runner_backend/full_cuda_graph_backend.py:180-189,221) [FH].
- Verify: 2 graph variants (candidate_unfiltered/filtered) x 3 = **6 verify forwards**; draft: 1 x 3 = **3 draft forwards**.
  Proof from data: idx_source 3 + idx_page8 12 (=3x4) = 3 filtered fwds; idx_plain 33 = 3x3 (filtered L2,8,14) + 3x8
  (unfiltered: all 8 layers plain) -> 3 unfiltered fwds; smla_orig_swa_only_n6B 12 = 6x2 (layers 0,1); _n5B 9 = 3x3 draft stages.
- Warmup (3) and measured decode steps replay the bs=[B] graphs -> 0 counted verify/draft forwards (no idx_orig_* key).
- Prefill: bootstrap runs TWICE when warmup>0 (T3:673-678); groups of whole requests <= chunked_prefill 16384 tokens, only
  the 2048-token tail is prefilled (T3:478-499) -> extend fwds E = 2 x ceil(2048B/16384) = 2 / 8 / 10 for B8/32/40 [FH+INF].
  No draft forward at prefill (draft-only keys are B-independent) [FH data].
- Eager per decode step outside graphs: DSpark commit KV = main_proj + stacked wkv GEMM (S/models/deepseek_v4_dspark.py:843-868,
  kernels/ops/speculative/dspark/dspark_draft_model.py:259-275) on 6B rows. Steps = 3 warmup + ~9 measured (OSL 32 / acc 3.51;
  exact count UNVERIFIED: read verify_iterations in result_<SOURCE_SUFFIX>.json).
## Table (B8 / B32 / B40)
| key | measured | expected | gap | explanation |
|---|---|---|---|---|
| gemm | 1338 all B | 6x210 + 3x18 + 12x2 = 1338 [INF] | 0 | verify/fwd: 40x(wqkv_a,wq_b,wo_b,shared gate_up,down)=200 + indexer wq_b 8 + Engram wkv 2; draft/fwd: 3 stages x (wq_a,wkv,wq_b,wo_b,gate_up,down) (fuse_wqa_wkv=False, deepseek_v4_dspark.py:117); eager 2/step x 12. Fit only: per-shape split UNVERIFIED (run KFOV_GEMM_DETAIL=1). Prefill M>256 -> orig, uncounted (_ov_gemm.py:51-65). |
| mhc_boundary / mhc_norm | 444 / 444 | 6 x 74 = 444 | 0 | per verify fwd 80 boundaries: 40 FFN (pre_prev=attn pre, always hit) + 34 attn. Attn boundary declines (x None or pre_prev None, _ov_mhc.py:142) at layer 0, at 1 and 14 (next layer has Engram -> prev layer not deferred, deepseek_v4_platform_stage.py:632-636) and at 37,38,39 (DSpark capture layers; model_arch.md:94). Orig mHC has NO counter. Draft stages use mhc.combine/mix_stats/hc_post (platform_stage.py:568-600), not hooked. Prefill M>256 -> orig. |
| mhc_norm_rowxcd | 0 / 444 / 444 | = mhc_norm when M in E._K2_ROW_XCD and M>8 | 0 | M=48 not in the row-XCD set (set contents UNVERIFIED), 192/240 are. |
| moe_R{24B} | 240 | 6 x 40 = 240 | 0 | every layer MoE, R = 4 DP x 6 x B covered (_ov_moe.py:77-78). |
| moe_orig_rows | 89/329/409 | 40E + 9 = 89/329/409 | 0 | prefill R=4x16384 not covered (40/extend fwd); draft MoE 3 fwd x 3 stages, R=20B not a 24xB row (rows checked before w_shape, _ov_moe.py:237-243). |
| topk | 320/560/640 | 240 + 40E | 0 | verify 6x40; prefill also takes main's kernel (any R, _ov_topk.py:22-27). |
| topk_orig_e128 | 9 | 3 x 3 | 0 | draft 128-expert gate. |
| smla_n48 / smla_gen_n{192,240} | 228 | 6 x 38 = 228 | 0 | layers 2-39 have a compressed cache; B8 table route, B32/B40 generic route (no per-shape plan). |
| smla_orig_swa_only n6B / n5B | 12 / 9 | 6x2 / 3x3 | 0 | layers 0,1 (ratio 0); 3 draft SWA stages. Orig body still runs the commit's kernel modules (_ov_smla.py:228-231). |
| smla_orig_big | 40/160/200 | 20 x E | 0 | n>=1024 (hip_flash_mla.py:13). Only 20 of 40 layers reach it per extend fwd; the others presumably take _forward_prefill_opus (radix:3339-3348, gate 3119-3147) - which 20 UNVERIFIED. |
| idx_source / plain / page8 | 3 / 33 / 12 | see counted fwds | 0 | 8 indexer layers (2,8,14,20,24,28,32,36) x 6 verify fwds = 48. |
| idx_extend | 16/64/80 | 8 x E | 0 | guarded production body (_ov_indexer.py:198-201). |
| smla_orig_is_commit | 1/process | 1 | 0 | install-time probe (_ov_smla.py:311-313); the 5th process is the launcher importing sglang. |

No measured key deviates from the derived total; the only non-code-proven parts are the gemm split and the measured step count.
## Not covered by any hit key (decode step)
mHC: 6/80 verify boundaries+norms (silent orig), all draft mHC, final mhc_combine. GEMM: wo_a (aiter batched mxscale / draft bf16),
compressor bf16, index wk tiny_gemm, weights_proj GEMV, router GEMM, lm_head (verify + draft), Markov/confidence heads.
Attention: draft + layers 0,1 (orig). MoE/topk: draft (orig). Engram gather/collectives, accept, metadata: not hooked.
## Commit-path share per step in GRAPH REPLAY (calls, from the per-forward derivation; time share UNVERIFIED)
| op | verify fwd | draft fwd | eager | per step |
|---|---|---|---|---|
| gemm (hooked fn only) | 210/210 | 18/18 | 2/2 | 100% of aiter-MXFP8 calls for 6B<=256 [INF] |
| mhc | 74/80 | 0/6 (other fns) | - | 74/86 boundaries (+ same for norms) |
| moe | 40/40 | 0/3 | - | 40/43 |
| topk | 40/40 | 0/3 | - | 40/43 |
| smla | 38/40 | 0/3 | - | 38/43 (orig ones still run commit module code) |
| indexer | 8/8 (L=131072 -> filtered graph: 1 source entry + 3 plain + 4 page8) | none | - | 8/8 |
