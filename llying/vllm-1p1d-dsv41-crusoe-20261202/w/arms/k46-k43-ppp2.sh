# k46 (12-05, crusoe, DRAFT -- bring-up probe only, NOT a screening candidate) = k43 + prefill as DP1 x PP2 (TP1 per
# stage: no per-layer MoE AG/RS, each stage holds ALL experts of its layers). analysis/p-pp2-feasibility.zh-CN.md.
# Verdict there: no-go as a throughput item in this image. The only cuts the AMD model accepts are KV-source layers
# (8 / 14 / 20: models/deepseek_v41/attention.py:687-698 raises for a cut inside a kv-sharing group), and with bounded
# replay ~94% of the P step sits in layers 0-19 (k95 per-layer: L0-7 175 ms, L8-19 246, L20-39 29 of 449): 8|32 ~ -2%,
# 14|26 ~ -8%, 20|20 ~ -34% vs DP2. The balanced cuts 10|30 / 11|29 (+16..18%) need a cross-stage KV-source relay that
# AMD lacks and upstream refuses with spec decode + KV transfer (nvidia/model.py:833-845).
# What this probe is for (one burst job, STOP_AFTER_SMOKE=1 PROFILE_SMOKE=1 PROFILE_AT=1 UMBP=0): (1) TP1 per-layer cost
# from the PP traces (the model assumes PP full layer ~= DP2 main-queue busy - 0.15 ms; if it is <= 0.9x, 8|32 turns
# positive and the relay project is worth reopening), (2) plumbing: PP start-up with DSpark (instr/dsv41_pp_aux2),
# Engram (layer 14 not at stage entry), bounded replay on stage 1, Mooncake PP2 -> DP2 pull with vllm#69577
# (w/instr/ovl69577, file overlay, both legs share the container), stage-1 memory (32 layers' experts, ~233 GiB weights).
# Checks: prefill.log "[dsv41_pp_aux2] patched" x3 + "input embedding on the last PP rank", "Decoder SWA bounded replay:"
# from Worker_PP1, "PP transport: ...", both workers "Model loading took", "Actual usage is" (stage 1 non-torch + peak
# activation), "GPU KV cache size"; NO "shared-group set mismatch" / "registered group index mismatch" in decode.log;
# smoke: RDMA bytes > 10 MB, the Paris answers. Smoke's "prefill runs DP2" check FAILS by design (kit smoke.sh reads
# data_parallel_size), so GATE / AgentX runs need a kit smoke change first; this arm refuses them unless PP_SCREEN=1.
# Knobs: PP_PART (8,32), PPT (nccl | copy_engine = SDMA, vLLM opt-in on ROCm), P_PP_MNBT (16384: stage-1 memory),
# P_PP_GMU (0.96), PP_SCREEN (0).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k43-k39-dmoeoverlap.sh
PP_PART=${PP_PART:-8,32} PPT=${PPT:-nccl} P_PP_MNBT=${P_PP_MNBT:-16384}
case $PP_PART in
    8,32) ;;
    14,26) echo "k46: PP_PART=14,26 starts stage 1 at Engram layer 14: the AMD model skips the Engram injection there (vllm#64642, needs #64051 rebased; not in the image)" >&2; exit 1 ;;
    20,20) echo "k46: PP_PART=20,20 starts stage 1 at the replay cut: write_kv crashes on a stage without residual (vllm#64051, 2 of 3 hunks do not apply to 9c1d45c2)" >&2; exit 1 ;;
    *) echo "k46: PP_PART=$PP_PART cuts inside a kv-sharing group: attention.py:687-698 NotImplementedError (no cross-stage relay on AMD)" >&2; exit 1 ;;
esac
[[ $PPT == nccl || $PPT == copy_engine ]] || { echo "k46: PPT must be nccl or copy_engine, got $PPT" >&2; exit 1; }
# UMBPStoreConnector raises NotImplementedError for PP (umbp/connector.py:131-134) until vllm#68559 is overlaid.
[[ ${UMBP:-1} == 0 ]] || { echo "k46: run with UMBP=0 (UMBP rejects PP; vllm#68559 not overlaid yet)" >&2; exit 1; }
# In the pipeline (STOP_AFTER_SMOKE is set there, not in leg.sh): probe runs only.
if [[ -n ${STOP_AFTER_SMOKE:-} && ${STOP_AFTER_SMOKE} != 1 && ${STOP_AFTER_GATE:-0} != 1 && ${PP_SCREEN:-0} != 1 ]]; then
    echo "k46: bring-up probe: set STOP_AFTER_SMOKE=1 (or STOP_AFTER_GATE=1 after the kit smoke change; PP_SCREEN=1 to override)" >&2; exit 1
fi
# P patches that assume the DP2 all-gather / reduce-scatter MoE (MoEPrepareAndFinalizeNaiveDPEPModular + AgRsAll2AllManager).
# With DP1 the engine uses MoEPrepareAndFinalizeNoDPEPModular, so they would be inert or (p_moe_chunk*) chunk for nothing.
# The UMBP lookahead of p_spf needs UMBP. Kept: p_spf (scheduler order), p_smla_rope (per layer), a4w4 experts (aiter
# quantizes inline without the passthrough), Engram CPU offload, aux stream priority.
_p=(); for _e in "${P_ENV_X[@]}"; do
    case $_e in
        VPD_P_FP8_COMBINE*=*|VPD_P_MOE_CHUNK*=*|VPD_P_FP4_*=*|VPD_P_MOE_SHEXP_WINDOW*=*|VPD_P_SPF_LOOKAHEAD*=*) ;;
        VLLM_PP_*=*|VPD_DSV41_PP_AUX2=*) ;;
        *) _p+=("$_e") ;;
    esac
done; P_ENV_X=("${_p[@]}")
P_ENV_X+=(VPD_DSV41_PP_AUX2=1 VLLM_PP_LAYER_PARTITION=$PP_PART VLLM_PP_TRANSPORT=$PPT)
_x=""
for _m in ${EXTRA_INSTR:-}; do
    case $_m in p_fp4_passthrough|p_fp4_dispatch|p_fp4_dispatch2|p_fp8_combine|p_moe_chunk|p_moe_chunk2|p_moe_chunk3|mxfp4_dequant) continue ;; esac
    [[ " $_x " == *" $_m "* ]] || _x+=" $_m"
done
[[ " $_x " == *" dsv41_pp_aux2 "* ]] || _x+=" dsv41_pp_aux2"
EXTRA_INSTR="${_x# }"; export EXTRA_INSTR
# vllm#69577 (Mooncake: align SWA layer views by name across heterogeneous PP; 22/23 hunks applied, the
# _build_pull_metadata hunk by hand: the image has no requires_draft_context_kv field). backport.diff = vs the image.
_ovl=/shared_nfs/liyingli/vllm-pd-dpsk/w/instr/ovl69577
_sp=/usr/local/lib/python3.12/dist-packages
_f=vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py
# (inside the container leg.sh sees the overlay at $_sp/$_f only)
[[ -r $_ovl/$_f || -r $_sp/$_f ]] || { echo "k46: $_ovl/$_f missing" >&2; exit 1; }
[[ " ${EXTRA_MOUNTS:-} " == *" $_ovl/$_f:"* ]] || EXTRA_MOUNTS="${EXTRA_MOUNTS:-} $_ovl/$_f:$_sp/$_f:ro"
export EXTRA_MOUNTS
# leg.sh passes --data-parallel-size 2 (GPU count) first; argparse keeps the last value.
P_ARGS_X+=(--data-parallel-size 1 --pipeline-parallel-size 2 --max-num-batched-tokens "$P_PP_MNBT")
# Stage 1 (layers 8-39 + head + drafter) holds ~233 GiB of weights (b3-ppp2d: 6.97 GiB per layer, +10.2 GiB on the last
# rank); 0.93 would leave no KV at 32k-token steps.
export PREFILL_GMU=${P_PP_GMU:-0.96}
if [[ ${GATE:-1} != 1 ]]; then
    echo "k46: numerics change (prefill MoE TP1, no FP8 combine) -> forcing GATE=1 (was GATE=$GATE)" >&2
    GATE=1
fi
