# x01 (12-10, crusoe, P8D8 milestone M1) = two nodes: P = k50's prefill (DP2, node A GPUs 0,1) + D8 = DEP8 on node B
# (TP1 x DP8 + EP8, all 8 GPUs) with AMD's DEP8 decode recipe, KV over cross-node Mooncake RDMA (scripts/pipeline_xn.sh,
# run_queue_xn.sbatch; design / risks: opt/.../analysis/p4d4-pipeline-plan.zh-CN.md "P8D8 M1").
# Image: infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616 for BOTH legs (one image per deployment: P and D must agree on
#   vLLM's MooncakeConnector, Mooncake 0.3.14 and the instr mount dir SP; the AgentX client stays on CLIENT_IMAGE, as k60).
#
# P = k50's P as it runs on 8a13616 = k60's P (k45's P minus p_spf / p_smla_rope, whose target code changed in
#   9c1d45c2..8a136163; amd_kernels off as AMD's non-DEP points) + k50's only P delta --long-prefill-token-threshold 8192.
#   GMU 0.93, MNBT 32768, p_moe_chunk3 + shexp window, p_fp4_passthrough, p_fp8_combine, mxfp4_quant_rt (from _c30.inc's
#   EXTRA_INSTR, filtered by k60), UMBP standalone (UMBP_GB from the queue entry, 800 via _c30.inc).
#
# D8 = AMD's DEP8 decode (InferenceX #5195 override_dep8_* / #5383 decode; analysis/inferencex-mi355x-diff.zh-CN.md and
#   analysis/dep-decode-bringup.zh-CN.md), now WITHOUT the EP2 restrictions k60 documented:
#   --enable-expert-parallel --all2all-backend mori --moe-backend aiter_mega_moe, amd_kernels enabled with ALL routes incl.
#   fused_ep8 (k60 had to disable it: it needs EP8), serving_transient_gib 4 (#5383 decode), expert_perm = S49 static
#   placement (384 experts -> 392 slots, 49/rank; k60: "world_size 8", rejected at EP2) when pipeline_xn.sh finds the plan
#   (XN_EXPERT_PERM, resolved per run and written into arm.sh; X_S49=0 forces stock placement),
#   MORI_SHMEM_HEAP_SIZE 16G (#5383 decode), VLLM_RPC_TIMEOUT 600000, VLLM_RANDOMIZE_DP_DUMMY_INPUTS default 0 (#5383),
#   GMU 0.88 (#5383 decode), max-num-seqs 72 (#5383 decode: 72 x 8 ranks = 576 >= c512), MNBT 1024 (#5383 decode),
#   CUDA graphs at every multiple of (1 + k) up to max-num-seqs x (1 + k) (#5383 builds per 1+5 step up to 432; ours is
#   k=2 -> 3, 6, ..., 216), FULL_DECODE_ONLY.
#   Kept ours (unchanged variables vs every k-arm): DSpark k=2 + golden AL 2.43 (k24), KV fp8_e4m3 (kit), Engram
#   cpu_offload (kit; AMD's single-node DEP8 keeps Engram in HBM with embedding_across_dp -- a separate variable),
#   D_PSI 2, classic HIP graph executor + crash backtraces (_d_classic_abrt.inc; DP lockstep hangs do not depend on DP size).
#
# k50 decode instr patches DROPPED here (all of them; same list and reasons as k60 at EP2):
#   d_a4w4_dispatch + VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4 + the tune/dmoe a4w4 table (AITER_CONFIG_FMOE): TP2-MoE all-gather
#     passthrough and TP2 shapes; MegaMoE runs its own dispatch + experts (x02 brings a4w4 back on the MoRI EP path).
#   fp8_combine_g + d_moe_overlap: patch the TP-MoE reduce-scatter / combine (2-rank PyNccl send/recv); EP has no RS.
#   d_topk_single, d_smla_flydsl (+ its python3.12 FlyDSL overlay mounts): amd_kernels' indexer / sparse_mla routes replace
#     them on 8a13616, and the overlays target the old image's python3.12 tree.
#   d_alloc_cushion (VPD_D_CUSHION_*): sized for k11-k24's TP2 verify-row growth at GMU 0.945; AMD's GMU 0.88 leaves the room.
#   VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD / AUX_STREAM_PRIORITY on D: shared-expert stream tuning of the TP-MoE path
#     (MegaMoE fuses the shared expert); dp_never_pause: off on 8a13616 (_c30.inc DP_NEVER_PAUSE=0; engine/core.py changed).
# Knobs: X_D_MNS (72) X_D_MNBT (1024) X_D_GMU (0.88) X_MORI_HEAP (16G) X_TRANSIENT_GIB (4) X_S49 (1) X_D_GRAPH_LIST (1;
#   0 = only --max-cudagraph-capture-size, vLLM picks the sizes) X_DISABLED_ROUTES (none; JSON list body, e.g. '"fused_ep8"').
# GATE=1 is forced by k38 (numerics change: EP8 MegaMoE + amd_kernels).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k60-dep2-8a13616.sh
P_ARGS_X+=(--long-prefill-token-threshold 8192)   # k50

_rows=$(( 1 + ${SPEC_K:-5} ))
_mns=${X_D_MNS:-72}
_gmax=$(( _mns * _rows ))
_cc='{"cudagraph_mode":"FULL_DECODE_ONLY"}'
[[ ${X_D_GRAPH_LIST:-1} == 1 ]] && _cc="{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[$(seq -s, "$_rows" "$_rows" "$_gmax")]}"
_perm=${XN_EXPERT_PERM:-}; [[ ${X_S49:-1} == 1 ]] || _perm=""
[[ $_perm == auto ]] && _perm=""
_akr="{\"amd_kernels\":{\"enabled\":true,\"disabled_routes\":[${X_DISABLED_ROUTES:-}],\"serving_transient_gib\":${X_TRANSIENT_GIB:-4}${_perm:+,\"expert_perm\":\"$_perm\"}}}"
D_ARGS_X=(--max-cudagraph-capture-size "$_gmax" --compilation-config "$_cc"
          --max-num-batched-tokens "${X_D_MNBT:-1024}" --max-num-seqs "$_mns"
          --enable-expert-parallel --all2all-backend mori --moe-backend aiter_mega_moe
          --kernel-config "$_akr")
D_ENV_X=(VLLM_ROCM_ENGRAM_HIP_VMM=1 ROCPROFILER_REGISTER_ENABLED=0
         MORI_SHMEM_HEAP_SIZE=${X_MORI_HEAP:-16G} VLLM_RPC_TIMEOUT=600000)
export DECODE_GMU=${X_D_GMU:-0.88}
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/_d_classic_abrt.inc
