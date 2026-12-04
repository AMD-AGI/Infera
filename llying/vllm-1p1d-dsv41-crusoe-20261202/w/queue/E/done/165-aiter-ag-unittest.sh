# Unit test (no AgentX): instr/d_aiter_ag (decode MoE AG via aiter IPC custom AG inside FULL graphs) vs PyNccl, bit-exact +
# timing, on this node's decode GPUs, between E/160 and E/170 (the burst node could not load the image).
EST_MIN=20
entry_main() { GPUS=$DECODE_GPUS bash "$W/scripts/d_aiter_ag_test.sh" "$RUN"; local rc=$?; echo "$(ts) $RUN: rc=$rc $(tail -1 "$W/logs/d-aiter-ag-test/$RUN.log")" | tee -a "$W/logs/summary.log"; return $rc; }
# rc=1 node=crsuse2-m2m-v3-030 job=379209 run=cr-E-165-aiter-ag-unittest-1204T0532 start=2026-12-04T05:32:39Z min=0
