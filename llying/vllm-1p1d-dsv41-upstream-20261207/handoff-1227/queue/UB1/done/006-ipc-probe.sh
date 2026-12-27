# Two-container NCCL probe (12-14 08:00): the A/A rounds' second arm died in ncclCommInitRank (hipIpcGetMemHandle
# failed: invalid argument) with worker PIDs identical to the first arm's; does a PID offset in the second container
# avoid it? scripts/ipc_probe.sh, modes same / offset. Informational: the A/A entries carry the offset either way.
EST_MIN=10; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash $W/scripts/ipc_probe.sh "$RUN"
}
# rc=0 node=crsuse2-m2m-v3-080 job=419966 run=cr-UB1-006-ipc-probe-1214T0812 start=2026-12-14T08:12:21Z min=4
