# c9 (11-29, AUS) = c8 + prefill MoE chunk pipeline v2 (instr/p_moe_chunk2.py, K=MOE_CHUNKS, default 3). v1 (a05) ran
# the prefill out of device memory on long prompts: record_stream kept every cross-stream block cached until its event
# completed while the CPU ran a whole forward ahead (synthetic: +28 GiB reserved); v2 holds those tensors until the end of
# the MoE call and joins the streams there (+1.45 GiB, bit-exact vs unchunked). Needs EXTRA_INSTR += p_moe_chunk2
# (not p_moe_chunk). Run with GATE=1 (needle 16k/64k/128k exercises the long-prompt path).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c8-pfp4rt.sh
P_ENV_X+=(VPD_P_MOE_CHUNKS=${MOE_CHUNKS:-3})
