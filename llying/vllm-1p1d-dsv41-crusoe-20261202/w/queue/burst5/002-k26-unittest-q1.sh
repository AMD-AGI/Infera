# Same test with GPU_MAX_HW_QUEUES=1 (aux and comm streams forced onto one HW queue, as suspected in the engine).
EST_MIN=40
entry_main() { GPUS=$PREFILL_GPUS bash "$W/scripts/moe_chunk3_test.sh" "$RUN" GPU_MAX_HW_QUEUES=1; local rc=$?; echo "$(ts) $RUN: rc=$rc $(tail -1 "$W/logs/moe-chunk3-test/$RUN.log")" | tee -a "$W/logs/summary.log"; return $rc; }
