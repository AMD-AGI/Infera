# k04 (P Engram host prefetch) GPU unit test, parked candidate: correctness + CPU gather GB/s on crusoe. No engine.
EST_MIN=30
entry_main() { GPUS=${DECODE_GPUS%%,*} bash "$W/scripts/p_engram_prefetch_test.sh" "$RUN"; local rc=$?; echo "$RUN: $(tail -1 "$W/logs/p-engram-prefetch/$RUN.log")" | tee -a "$W/logs/summary.log"; return $rc; }
# rc=0 node=crsuse2-m2m-v3-231 job=377662 run=cr-burst3-002-k04-unittest-1202T1143 start=2026-12-02T11:43:36Z min=0
