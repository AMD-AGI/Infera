# Full-scale two-node stage (12-10, crusoe), decode variant "scaled baseline decode": the literal extension of today's best
# 4-GPU deployment (k50: P DP2 + D DP2 with the MoE tensor-parallel across the 2 decode ranks, main image) to two nodes.
#   node A: four independent prefill instances, each DP2 with k50's FULL prefill (main image 9c1d45c2, so p_spf and
#           p_smla_rope are in, unlike the 8a13616 arms), on GPUs 0,1 / 2,3 / 4,5 / 6,7;
#   node B: one 8-GPU decode instance = DP8 attention + the MoE tensor-parallel across all 8 ranks (vLLM's default for DP
#           without --enable-expert-parallel: every MoE layer all-gathers the 8 ranks' tokens, each rank runs every expert on
#           1/8 of the intermediate width, then reduce-scatters), k50's decode scheduling shell unchanged: max-num-seqs 512,
#           MNBT 4096, graphs up to 2304 rows, GMU 0.945 + the allocator cushion, D_PSI 2, DSpark k = 2.
#   Image: the main image (env.sh IMAGE) for both nodes; the cross-node Mooncake path of THIS image is the one the two-node
#   RDMA test (job 402294) verified.
#   Run with scripts/pipeline_xnf.sh; plan: opt/.../analysis/p4d4-pipeline-plan.zh-CN.md section 10.
# k50 decode patches that CANNOT apply at 8 ranks (each checks the MoE group size and silently returns to the stock path when
# it is not 2), dropped here so the logs and the env say what really runs:
#   fp8_combine_g (VPD_FP8_COMBINE_G)   FP8 combine replacing the bf16 reduce-scatter: 2-rank PyNccl send/recv (world_size != 2 -> stock RS)
#   d_moe_overlap (VPD_D_MOE_OVERLAP*)  combine overlapped with GEMM2 column splits: built on fp8_combine_g's 2-rank exchange
#   d_a4w4_dispatch (VPD_D_A4W4_*)      MXFP4 all-gather handed to the a4w4 experts as is: 2-rank all-gather (len(sizes) != 2 -> stock)
#   d_fp8_dispatch                      already inert in k50 (its env was dropped by k38); removed from the mounts too
#   the a4w4 tuned table (k38 DMOE_A4_TAG a4map4096to2048s, AITER_CONFIG_FMOE): tuned for the TP2 expert shapes (intermediate
#     1,152 per rank); at TP8 the shapes (288 per rank) are not in it, and the file would REPLACE aiter's default table ->
#     DMOE_A4_TAG=none (XF_SB_DMOE_TAG to force one).
# k50 decode patches that DO apply at 8 ranks (rank-local or row-count generic), kept: a4w4 experts
#   (VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1; XF_SB_A4W4=0 drops it -- see the risk below), mxfp4_quant_rt, d_topk_single,
#   d_smla_flydsl (+ its python3.12 FlyDSL overlay), d_alloc_cushion, the shared-expert stream threshold + aux priority,
#   the classic HIP graph executor + crash backtraces.
# Risks (all decode-side; this is the configuration expected to lose, kept as the "no new technique" reference):
#   * TP8 expert shards are 2304 / 8 = 288 wide: a4w4 / MXFP4 kernels tile in 64-256 columns, so aiter may pad (wasted work)
#     or refuse the shape at load -> start-up failure means XF_SB_A4W4=0 next;
#   * every MoE layer all-gathers 8 x ~1,200 rows and reduce-scatters them (bf16, no FP8 combine at 8 ranks): the decode step
#     is expected to be communication-bound -- the d-step-bins against the DEP8 arms answer by how much.
X_DROP_D_INSTR=" fp8_combine_g d_moe_overlap d_a4w4_dispatch d_fp8_dispatch "
DMOE_A4_TAG=${XF_SB_DMOE_TAG:-none}
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k50-k45-plpt8k.sh
_x=""; for _m in ${EXTRA_INSTR:-}; do [[ $X_DROP_D_INSTR == *" $_m "* ]] || _x+=" $_m"; done
EXTRA_INSTR="${_x# }"; export EXTRA_INSTR
_d=(); for _e in "${D_ENV_X[@]}"; do
    [[ $_e == VPD_FP8_COMBINE_G=* || $_e == VPD_D_MOE_OVERLAP*=* || $_e == VPD_D_A4W4_*=* || $_e == AITER_CONFIG_FMOE=* ]] && continue
    [[ ${XF_SB_A4W4:-1} == 0 && $_e == VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=* ]] && continue
    _d+=("$_e")
done; D_ENV_X=("${_d[@]}")
export AGENTX_DECODE_EP=1
# 12-11: IMAGE_MAIN_MC selects the main image rebuilt with Mooncake v0.3.14 + #4540 + #4541 (same transport as the 8a13616-mc4540 arms).
[[ -n ${IMAGE_MAIN_MC:-} ]] && { IMAGE=$IMAGE_MAIN_MC; export IMAGE; }
