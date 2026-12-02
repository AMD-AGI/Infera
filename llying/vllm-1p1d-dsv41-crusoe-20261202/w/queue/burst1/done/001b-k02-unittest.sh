# k02 prerequisite: GPU unit test of instr/p_smla_rope.py (vllm#67800 + aiter#7997) on one of this job's GPUs; no engine.
EST_MIN=30
entry_main() { GPUS=${DECODE_GPUS%%,*} bash "$W/scripts/p_smla_rope_test.sh" "$RUN"; local rc=$?; echo "$RUN: $(tail -1 "$W/logs/p-smla-rope/$RUN.log")" | tee -a "$W/logs/summary.log"; return $rc; }
# rc=0 node=crsuse2-m2m-v3-117 job=377293 run=cr-001b-k02-unittest-1202T0849 start=2026-12-02T08:49:44Z min=0
