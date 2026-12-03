# Same test with GPU_MAX_HW_QUEUES=1 (aux and comm streams forced onto one HW queue, as suspected in the engine).
EST_MIN=40
entry_main() { GPUS=$PREFILL_GPUS bash "$W/scripts/moe_chunk3_test.sh" "$RUN" GPU_MAX_HW_QUEUES=1; local rc=$?; echo "$(ts) $RUN: rc=$rc $(tail -1 "$W/logs/moe-chunk3-test/$RUN.log")" | tee -a "$W/logs/summary.log"; return $rc; }
# rc=0 node=crsuse2-m2m-v3-215 job=381099 run=cr-burst5-002-k26-unittest-q1-1203T1838 start=2026-12-03T18:38:38Z min=1
