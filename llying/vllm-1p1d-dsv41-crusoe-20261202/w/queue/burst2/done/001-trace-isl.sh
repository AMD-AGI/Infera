# Trace context-length distribution (decides whether --max-model-len can be tightened); CPU only, ~1 min.
EST_MIN=15
entry_main() { python3 "$W/scripts/trace_isl.py" "$(ls "$HFC"/hub/datasets--semianalysisai--cc-traces-weka-062126/snapshots/*/traces.jsonl | head -1)" | tee "$W/logs/trace-isl.txt" | sed "s/^/$RUN: /" | tee -a "$W/logs/summary.log"; }
# rc=1 node=crsuse2-m2m-v3-117 job=377454 run=cr-burst2-001-trace-isl-1202T1003 start=2026-12-02T10:03:19Z min=0
