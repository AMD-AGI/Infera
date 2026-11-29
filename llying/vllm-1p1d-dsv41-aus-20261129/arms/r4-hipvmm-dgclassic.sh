# r4-hipvmm + decode HIP graphs on the classic executor (HANDOFF 11, E3). Every decode DP2 deadlock with native stacks had the
# stuck rank's CPU in hipGraphLaunch -> GraphExecSegmented::Run -> EnqueueSegment -> a rocvirtual.cpp blocking signal wait,
# its GPU idle, the peer GPU in RCCL ReduceScatter (LL). In libamdhip64 7.16.26361-25e14349f2 graph instantiation builds
# GraphExecClassic (vtable with Classic::Run 0x1a6790) only when DEBUG_HIP_GRAPH_CLASSIC_PATH is set; the default is segmented.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/r4-hipvmm.sh
D_ENV_X+=(DEBUG_HIP_GRAPH_CLASSIC_PATH=1)
