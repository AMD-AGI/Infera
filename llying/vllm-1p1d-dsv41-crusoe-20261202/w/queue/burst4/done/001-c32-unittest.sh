# c32 (D single-kernel top-k, vllm#65742) GPU unit test on one of this job's GPUs; no engine.
EST_MIN=30
entry_main() { GPU=${DECODE_GPUS%%,*} bash "$W/scripts/decode_backport_test.sh" "$RUN" d_topk_single_test.py; local rc=$?; echo "$(ts) $RUN: rc=$rc $(tail -3 "$W/logs/d-backports/$RUN.log" | tr '\n' ' ' | cut -c1-300)" | tee -a "$W/logs/summary.log"; return $rc; }
# rc=0 node=crsuse2-m2m-v3-199 job=377871 run=cr-burst4-001-c32-unittest-1202T1528 start=2026-12-02T15:28:15Z min=0
