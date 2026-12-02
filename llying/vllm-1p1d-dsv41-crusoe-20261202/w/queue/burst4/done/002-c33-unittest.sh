# c33 (D FlyDSL fp8 sparse MLA decode, vllm#68996 + aiter#8366 vendored; image FlyDSL 0.4.2 vs >= 0.5 wanted) GPU unit
# test: does the kernel compile, numerics, timing. No engine.
EST_MIN=30
entry_main() { GPU=${DECODE_GPUS%%,*} bash "$W/scripts/decode_backport_test.sh" "$RUN" d_smla_flydsl_test.py; local rc=$?; echo "$(ts) $RUN: rc=$rc $(tail -3 "$W/logs/d-backports/$RUN.log" | tr '\n' ' ' | cut -c1-300)" | tee -a "$W/logs/summary.log"; return $rc; }
# rc=0 node=crsuse2-m2m-v3-199 job=377871 run=cr-burst4-002-c33-unittest-1202T1528 start=2026-12-02T15:28:37Z min=0
