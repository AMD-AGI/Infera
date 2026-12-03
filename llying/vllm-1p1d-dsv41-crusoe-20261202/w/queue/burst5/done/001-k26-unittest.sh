# k26 (instr/p_moe_chunk3.py) GPU unit test on two of this job's GPUs (DP2 like production): bit-exactness vs unchunked / chunk2,
# bucket check against the image's aiter csv, refusal / fallback paths, timing. No engine.
EST_MIN=40
entry_main() { GPUS=$PREFILL_GPUS bash "$W/scripts/moe_chunk3_test.sh" "$RUN"; local rc=$?; echo "$(ts) $RUN: rc=$rc $(tail -1 "$W/logs/moe-chunk3-test/$RUN.log")" | tee -a "$W/logs/summary.log"; return $rc; }
# rc=0 node=crsuse2-m2m-v3-215 job=381099 run=cr-burst5-001-k26-unittest-1203T1837 start=2026-12-03T18:37:20Z min=1
