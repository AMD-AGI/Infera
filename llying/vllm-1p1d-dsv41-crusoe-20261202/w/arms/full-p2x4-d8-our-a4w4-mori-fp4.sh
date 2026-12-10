# Full-scale two-node stage (12-10, crusoe), decode variant "our decode":
#   node A: four independent prefill instances, each DP2 with k50's prefill as it runs on the 8a13616 image (the same prefill
#           as arms/full-p2x4-d8-amd-recipe.sh), on GPUs 0,1 / 2,3 / 4,5 / 6,7;
#   node B: one 8-GPU decode instance = DEP8 (TP1 x DP8 + EP8) with OUR expert-parallel decode MoE (the best DEP2 decode, k62c):
#           aiter fused_moe a4w4 experts on MoRI EPv1 dispatch/combine + instr/d_mori_fp4 (MXFP4 dispatch, 10,240 -> 2,720
#           bytes per token; zero-copy p2p combine), no MegaMoE, fused_ep8 off, stock expert placement. Everything else
#           (amd_kernels routes, attention, DSpark k = 2, KV fp8) is the same as the AMD recipe arm.
#   Run with scripts/pipeline_xnf.sh; plan: opt/.../analysis/p4d4-pipeline-plan.zh-CN.md section 10.
# Decode = arms/x02-p2-d8dep8k62c.sh (read it for why fused_ep8 / S49 stay off) with the full-scale scheduling shell of
# arms/full-p2x4-d8-amd-recipe.sh (max-num-seqs 512, MNBT 2048, the same graph sizes; see that file for the load, the
# amd_kernels row ranges and the routes that fall back above 1,024 rows per rank -- they apply here too, except fused_ep8,
# which is off), so the two arms differ only in the MoE path:
#   MoRI capacity: max_num_inp_token_per_rank = MNBT = 2,048 -> receive capacity 8 x 2,048 = 16,384 rows (k61/k62c at EP2:
#     2 x 4,096 = 8,192). d_mori_fp4's p2p combine copies back only the received rows (bounded copy), so the larger capacity
#     does not add a full-capacity copy per layer; aiter's stage-1 sort still sees M = capacity (risk: per-step cost that grows
#     with MNBT -- compare the d-step-bins at low running counts with M1's x02 at MNBT 1,024).
#   MoRI symmetric heap 16G (XF_MORI_HEAP; k62c's value; EPv1's buffers at 16,384 rows x 10 KiB are a few hundred MB) and
#     GMU 0.88 (XF_D_GMU; x01/x02's AMD value: 16G heap leaves ~268 GiB free, 0.88 x 288 = 253).
#   d_mori_fp4 at EP8 (48 experts per rank) has not run yet: its unit test was EP2 (job 398411); the code is world-size
#     generic (num_local_experts = E / world). The M1 queue X/020 is its first EP8 start.
# Knobs: XF_D_MNS XF_D_MNBT XF_MORI_HEAP XF_D_GMU XF_GRAPH_FINE_MAX XF_GRAPH_STEP, x02's X02_S49. GATE=1 forced by k38.
X_D_MNS=${XF_D_MNS:-512} X_D_MNBT=${XF_D_MNBT:-2048} X_MORI_HEAP=${XF_MORI_HEAP:-16G} X_D_GMU=${XF_D_GMU:-0.88} X_D_GRAPH_LIST=0
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/x02-p2-d8dep8k62c.sh
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/_full_d8_graphs.inc
export AGENTX_DECODE_EP=8
