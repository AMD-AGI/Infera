# k02 prerequisite: GPU unit test of instr/p_smla_rope.py (vllm#67800 + aiter#7997) on one of this job's GPUs; no engine.
EST_MIN=30
entry_main() { GPUS=${DECODE_GPUS%%,*} bash "$W/scripts/p_smla_rope_test.sh" "$RUN"; local rc=$?; echo "$RUN: $(tail -1 "$W/logs/p-smla-rope/$RUN.log")" | tee -a "$W/logs/summary.log"; return $rc; }
