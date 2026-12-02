# Decode on the classic HIP graph executor (decode DP2 deadlock workaround, HANDOFF 12: 0 deadlocks in 12 runs, 1 heap-corruption
# crash) plus the native-backtrace shim, so any crash is captured in passing. Needs HOSTALLOC_LOG=0 (this LD_PRELOAD must be
# decode's only override; the GEM allocator stays first as the kit requires). Sourced at the end of an arm.
mkdir -p "$LOG_DIR/abrt" && chmod 777 "$LOG_DIR/abrt" && cp -n /shared_nfs/liyingli/vllm-pd-dpsk/w/instr/abrt_bt.so "$LOG_DIR/abrt_bt.so"
# amdgpu < 6.19 (peermem nodes, AUS mixes both): no GEM allocator in the legs, so preload only the crash shim.
# crusoe runs 6.16.13 but in GEM mode (no peer memory): MR_MODE=gem (set by the cluster wrapper) decides first.
if [ "${MR_MODE:-}" = gem ] || [ "$(printf '%s\n6.19\n' "$(cut -d. -f1,2 /sys/module/amdgpu/version 2>/dev/null)" | sort -V | head -1)" = "6.19" ]; then
  D_ENV_X+=(DEBUG_HIP_GRAPH_CLASSIC_PATH=1 LD_PRELOAD=/usr/local/lib/libhip_gem_alloc.so:$LOG_DIR/abrt_bt.so ABRT_BT_DIR=$LOG_DIR/abrt)
else
  D_ENV_X+=(DEBUG_HIP_GRAPH_CLASSIC_PATH=1 LD_PRELOAD=$LOG_DIR/abrt_bt.so ABRT_BT_DIR=$LOG_DIR/abrt)
fi
