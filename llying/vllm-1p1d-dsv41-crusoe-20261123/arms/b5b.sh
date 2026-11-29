# b5 with instr/offload_vmm3.py (VMM chunks interleaved over the NUMA nodes) instead of offload_vmm2 (all on the GPUs'
# node: R33-A compaction storm, 390 KFD evictions). Run with UMBP=0, SESSION_AFFINITY=off and
# EXTRA_INSTR="p_fp4_dispatch mxfp4_dequant p_fp8_combine offload_canonical offload_vmm3".
source /home/liyingli/bench_agentx/vllm-dsv41-crusoe-20261123/arms/b3-pfp8c-offload.sh
P_ENV_X+=(VPD_OFFLOAD_VMM3=1 VPD_OFFLOAD_VMM_NUMA=interleave)
