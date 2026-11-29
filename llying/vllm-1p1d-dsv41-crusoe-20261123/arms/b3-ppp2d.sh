# Prefill as DP1 x PP2 (blocked; kept to reproduce the blockers, see LESSONS.zh-CN.md "PP2"): no per-layer MoE
# collectives, one prefix cache over both GPUs. UMBP rejects PP, so the CPU tier is the OffloadingConnector (run with
# UMBP=0 SMOKE_MIN_OK=7). instr/dsv41_pp_aux2.py relays DSpark's aux hidden states over PP and gives the last stage the
# drafter's input embedding. 14 / 26 split: kv_source_layer_ids [2, 8, 14, 20] allow boundaries at 8 / 14 / 20 only.
P_OFFLOAD_BYTES=${P_OFFLOAD_BYTES:-448000000000}
source /home/liyingli/bench_agentx/vllm-dsv41-crusoe-20261123/arms/b3-pfp8c-offload.sh
P_ARGS_X+=(--data-parallel-size 1 --pipeline-parallel-size 2)
P_ENV_X+=(VPD_DSV41_PP_AUX2=1 VLLM_PP_LAYER_PARTITION=${P_PP_PARTITION:-14,26})
