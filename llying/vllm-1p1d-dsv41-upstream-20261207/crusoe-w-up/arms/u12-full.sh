# u12 (12-07; final PR set, v2 image): k45-equivalent on the upstream image: every k45 change as an upstream PR commit in the image (vllm-prs.txt),
# switched on here by its own option. No instr modules, no VPD_* switches.
#   k45 instr / env                     -> here
#   p_fp4_passthrough, d_a4w4_dispatch  -> VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1 (#71277 + DSV4.1 window; draft MoE stays a8w4)
#   p_fp8_combine, fp8_combine_g        -> VLLM_MOE_AG_RS_FP8_COMBINE=1, _MIN_TOKENS=1024 (instr default)
#   p_moe_chunk3 (K=3)                  -> VLLM_ROCM_MOE_SPLIT_AG_RS=1, _CHUNKS=3, _MIN_TOKENS=4096 (instr default), _SHARED_EXPERTS=1
#   p_spf (+ lookahead)                 -> --scheduling-policy shortest_prefill_first (P) + UMBP lookup_prefetch_limit 8 (#72396/#72397)
#   aux_prio                            -> VLLM_AUX_STREAM_HIGH_PRIORITY=1
#   uva_vmm                             -> VLLM_ROCM_UVA_HIP_VMM=1 (min 1 MiB, the PR default)
#   d_alloc_cushion                     -> #69230 (verify-step logits profiled; no cushion)
#   d_topk_single / d_smla_flydsl       -> vLLM main (#65742) / amd_kernels sparse_mla route (#69415)
#   mxfp4_quant_rt                      -> not needed (HIP per_1x32 quant)
#   thp_off, listen_backlog, rocprofiler-> kit (INFERA_VLLM_THP_DISABLE, router --listen-backlog, leg.sh env)
#   deferred: p_smla_rope (#8), d_moe_overlap (#13)
UMBP_EXTRA_JSON='"lookup_prefetch_limit":8'
SPEC_K=2 GOLDEN_AL=2.43 D_PSI=2 PREFILL_GMU=0.93 DECODE_GMU=0.945
P_ARGS_X=(--compilation-config '{"cudagraph_mode":"NONE"}' --max-num-batched-tokens 32768
          --scheduling-policy shortest_prefill_first)
D_ARGS_X=(--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' --max-num-batched-tokens 4096
          --max-cudagraph-capture-size 2304 --max-num-seqs 512)
_common=(VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 VLLM_ROCM_ENGRAM_HIP_VMM=1 VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536
         ROCPROFILER_REGISTER_ENABLED=0 VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1
         VLLM_MOE_AG_RS_FP8_COMBINE=${FP8_COMBINE:-1} VLLM_MOE_AG_RS_FP8_COMBINE_MIN_TOKENS=1024
         VLLM_AUX_STREAM_HIGH_PRIORITY=1 VLLM_ROCM_UVA_HIP_VMM=1)
P_ENV_X=("${_common[@]}" VLLM_ROCM_MOE_SPLIT_AG_RS=1 VLLM_ROCM_MOE_SPLIT_AG_RS_CHUNKS=3
         VLLM_ROCM_MOE_SPLIT_AG_RS_MIN_TOKENS=4096 VLLM_ROCM_MOE_SPLIT_AG_RS_SHARED_EXPERTS=1)
D_ENV_X=("${_common[@]}" AITER_CONFIG_FMOE=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/tune/dmoe/a4map4096to2048s/tuned_fmoe.csv)
EXTRA_MOUNTS="${EXTRA_MOUNTS:-} /shared_nfs/liyingli/vllm-pd-dpsk/w-up/tune/dmoe/a4map4096to2048s:/shared_nfs/liyingli/vllm-pd-dpsk/w-up/tune/dmoe/a4map4096to2048s:ro"
EXTRA_INSTR=""
export SPEC_K GOLDEN_AL D_PSI PREFILL_GMU DECODE_GMU EXTRA_MOUNTS EXTRA_INSTR
