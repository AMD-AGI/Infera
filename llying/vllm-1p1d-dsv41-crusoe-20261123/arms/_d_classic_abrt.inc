# Decode on the classic HIP graph executor (decode DP2 deadlock workaround, HANDOFF 12: 0 deadlocks in 12 runs, 1 heap-corruption
# crash) plus the native-backtrace shim, so any crash is captured in passing. Needs HOSTALLOC_LOG=0 (this LD_PRELOAD must be
# decode's only override; the GEM allocator stays first as the kit requires). Sourced at the end of an arm.
mkdir -p "$LOG_DIR/abrt" && chmod 777 "$LOG_DIR/abrt" && cp -n /home/liyingli/bench_agentx/vllm-dsv41-crusoe-20261123/instr/abrt_bt.so "$LOG_DIR/abrt_bt.so"
D_ENV_X+=(DEBUG_HIP_GRAPH_CLASSIC_PATH=1 LD_PRELOAD=/usr/local/lib/libhip_gem_alloc.so:$LOG_DIR/abrt_bt.so ABRT_BT_DIR=$LOG_DIR/abrt)
