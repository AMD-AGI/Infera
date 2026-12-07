# k60 (12-07, crusoe) = decode DEP2 on AMD's official DSV4.1-Flash image (analysis/dep-decode-bringup.zh-CN.md).
# Question: x = D per-GPU capacity (D step time at equal running reqs / rank, D KV capacity, output tok/s per D GPU) of
#   D = DEP2: TP1 x DP2 + EP2, --moe-backend aiter_mega_moe, --all2all-backend mori, amd_kernels routes on
#   vs k45's D (DP2, TP2-MoE, a4w4 + fp4 dispatch + combine overlap). Same node, same c, same P recipe as far as it runs.
# Image: infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616 = kit 054985cc1e03 layer on vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616
#   (scripts/build_image_8a13616.sh; pipeline_cr.sh loads the tar). Python 3.14 -> SP (instr mount dir) from <tar>.sitepkg.
#   The AgentX client keeps the old image (CLIENT_IMAGE), so aiperf is identical in both arms.
# D flags follow InferenceX #5195 (override_dep8_*) / #5383 decode, except: DP2/EP2 instead of 8; no expert_perm (S49 is an
#   EP8 plan, world_size 8, rejected at EP2); fused_ep8 off (needs EP8; listed in disabled_routes so the log says so);
#   serving_transient_gib 4 (#5383 decode; default 20 GiB would come out of KV); Engram stays cpu_offload (our recipe;
#   embedding_across_dp at DP2 = ~95 GiB / GPU of HBM, more than EP2 frees, which is nothing: see the doc);
#   our D scheduling shell is kept: max-num-seqs 512, MNBT 4096, graphs to 2304 FULL_DECODE_ONLY, D_PSI 2, classic HIP graph.
#   KV fp8_e4m3 and DSpark k=2 golden AL 2.43 (ours; AMD uses k=5) via k24.
# P = k45's P on the new image with amd_kernels off (as AMD's non-DEP points) minus the instr whose target code changed in
#   9c1d45c2..8a136163: p_spf (v1/core/sched/scheduler.py, 18 commits incl. the prefill hold) and p_smla_rope
#   (models/deepseek_v41/amd/rocm.py, 4 commits incl. #67364 / #67365, and its vendored aiter7997 predates AITER .post1).
#   K60_P=min also drops p_fp4_passthrough / mxfp4_quant_rt / p_fp8_combine / p_moe_chunk3 (fallback if smoke fails on them).
# Mooncake canonical_kv: vLLM #71196 is NOT needed here: Infera's gem_mooncake MooncakeConnector already claims
#   only_restores_canonical_kv with "canonical_kv":true (leg.sh), UMBPStoreConnector claims it itself, MultiConnector ANDs
#   them (verified by the image self-check). #71862 is for SimpleCPUOffload (we use UMBP). #72215 = our kit's
#   patch_mooncake_zmq_max_sockets (in the image).
DMOE_A4_TAG=none   # k38's decode a4w4 table is not used by MegaMoE
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k45-k43-pshexpwin.sh

IMAGE=${K60_IMAGE:-infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616}
IMAGE_TAR_X=/shared_nfs/liyingli/images/${IMAGE//[:\/]/_}.tar
SP=$(cat "$IMAGE_TAR_X.sitepkg" 2>/dev/null || echo /usr/local/lib/python3.14/dist-packages)
CLIENT_IMAGE=${CLIENT_IMAGE:-infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2}
export IMAGE IMAGE_TAR_X SP CLIENT_IMAGE

# ---- instr: keep only the P-side modules that still apply -------------------------------------------------------
_drop=" p_spf p_smla_rope fp8_combine_g d_fp8_dispatch d_topk_single d_smla_flydsl d_alloc_cushion d_a4w4_dispatch d_moe_overlap "
[[ ${K60_P:-full} == min ]] && _drop+=" p_fp4_passthrough mxfp4_quant_rt p_fp8_combine p_moe_chunk3 "
_x=""; for _m in ${EXTRA_INSTR:-}; do [[ $_drop == *" $_m "* ]] || _x+=" $_m"; done
EXTRA_INSTR="${_x# }"; export EXTRA_INSTR
# mounts: the aiter7997 tree (p_smla_rope), the python3.12 flydsl overlays (d_smla_flydsl) and any dmoe table go
_x=""; for _mt in ${EXTRA_MOUNTS:-}; do [[ $_mt == *aiter7997* || $_mt == *python3.12* || $_mt == */tune/dmoe/* ]] || _x+=" $_mt"; done
EXTRA_MOUNTS="${_x# }"; export EXTRA_MOUNTS

# ---- P ---------------------------------------------------------------------------------------------------------
_p=(); for _e in "${P_ENV_X[@]}"; do
    [[ $_e == VPD_P_SPF*=* || $_e == VPD_P_SMLA_ROPE=* ]] && continue
    [[ ${K60_P:-full} == min && ( $_e == VPD_P_*=* ) ]] && continue
    _p+=("$_e")
done; P_ENV_X=("${_p[@]}")
P_ARGS_X+=(--kernel-config '{"amd_kernels":{"enabled":false}}')

# ---- D: DEP2 (replaces k45's D overrides entirely) --------------------------------------------------------------
D_ARGS_X=(--max-cudagraph-capture-size 2304 --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
          --max-num-batched-tokens 4096 --max-num-seqs 512
          --enable-expert-parallel --all2all-backend mori --moe-backend aiter_mega_moe
          --kernel-config "{\"amd_kernels\":{\"enabled\":true,\"disabled_routes\":[\"fused_ep8\"],\"serving_transient_gib\":${K60_TRANSIENT_GIB:-4}}}")
D_ENV_X=(VLLM_ROCM_ENGRAM_HIP_VMM=1 ROCPROFILER_REGISTER_ENABLED=0
         MORI_SHMEM_HEAP_SIZE=${K60_MORI_HEAP:-16G} VLLM_RPC_TIMEOUT=600000)
export DECODE_GMU=${K60_D_GMU:-0.92}   # 12-07 K/010: 0.93 failed (MoRI heap leaves 267.8 GiB free < 0.93x288). AMD: 0.88 (#5383 decode) / 0.9 (agg); k45: 0.945 + d_alloc_cushion (dropped)
# decode DP2 deadlock workaround + crash backtraces, as in every k-arm (GEM allocator stays first in LD_PRELOAD)
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/_d_classic_abrt.inc
# k38/k43 forced GATE=1 (numerics change); DEP2 MegaMoE (a8w4) is one too.
