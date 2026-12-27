# DS 010 (12-25): does a decode-only two-GPU sweep reproduce the example's slower decode? T4R's stack (A) against the
# example's 44d stack (B); expected from the AgentX rounds: B 10-24% slower at equal load. Phase 0 is the node's first
# round and is not compared; phases 1 and 2 swap the GPU pairs.
EST_MIN=130
entry_main() {
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash "$W/scripts/dsweep.sh" $W/ab/ds/t4.conf $W/ab/ds/ex44d.conf "$RUN"
}
# rc=0 node=crsuse2-m2m-v3-243 job=468025 run=cr-DS-010-dsweep-validate-1225T0856 start=2026-12-25T08:56:09Z min=60
