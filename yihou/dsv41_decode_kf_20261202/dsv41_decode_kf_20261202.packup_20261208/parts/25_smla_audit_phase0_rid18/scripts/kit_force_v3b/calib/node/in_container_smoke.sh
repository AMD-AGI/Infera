#!/bin/bash
# INSIDE an AKLR-image container with one visible GPU (started by calib_smoke.sh). gap kit 2026-12-09 = part 1_measure
# calibprof/node/in_container_smoke.sh steps 1a (gating) and 1b (informative); the team native HIP probes (1c) and the
# stock rocprofv3 comparison are dropped (rocprofv3 aborts on import torch on these ROCm 10 images, AKLR KB profile.md:27-31).
#   1a torch CUDA-graph probe, mode window  (the D server path)           -> validate_probe.py (gating)
#   1b torch CUDA-graph probe, mode capture (capture attribution)          -> validate_probe.py (informative)
set -uo pipefail
SDK=/lcp/build
CP=/kitcal
# LD_LIBRARY_PATH comes from calib_smoke.sh (= /lcp/build/lib + the image's); ROCPROFILER_REGISTER_LIBRARY unset: the fork
# SDK is mounted over the image SDK files (part 1_measure env.sh: ROCm 10 register refuses a differing sibling library)
export ROCP_TOOL_LIBRARIES=$SDK/lib/rocprofiler-sdk/librocprofiler-sdk-json-tool.so
export ROCPROFILER_TOOL_CONTEXTS=HIP_API_BUFFERED,KERNEL_DISPATCH_BUFFERED,CODE_OBJECT
export ROCPROFILER_QUEUE_INTERPOSITION=0
export ROCPROFILER_EXPERIMENTAL_GRAPH_COPYBUFFER=1
mkdir -p "$OUT"
echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
rc=0
for mode in window capture; do
  echo "=== probe $mode"
  ROCPROFILER_TOOL_OUTPUT_FILE=$OUT/trace-$mode.json timeout 300 python3 "$CP/smoke/probe_torch_graph.py" \
    --mode $mode --sdk-build "$SDK" --out "$OUT" > "$OUT/probe-$mode.log" 2>&1
  echo "probe rc=$?"; tail -5 "$OUT/probe-$mode.log"
  timeout 300 python3 "$CP/smoke/validate_probe.py" "$OUT" $mode > "$OUT/validate-$mode.log" 2>&1; v=$?
  python3 -c "import json;d=json.load(open('$OUT/validate-$mode.json'));print('$mode', d['verdict'], {k:v.get('pass',v) for k,v in d.items() if k[:1] in 'GI'})" 2>&1
  [ "$mode" = window ] && [ $v -ne 0 ] && rc=1
done
# v3b: 1c multiwin probe (3 windows, paused between) -> validate each window; decides GAP windows in gap_pass.sh
# (informative for rc; the line "multiwin PASS|FAIL" is read by gap_pass.sh)
echo "=== probe multiwin"
ROCPROFILER_TOOL_OUTPUT_FILE=$OUT/trace-multiwin.json timeout 300 python3 "$CP/smoke/probe_torch_graph.py" \
  --mode multiwin --windows 3 --replays 10 --sdk-build "$SDK" --out "$OUT" > "$OUT/probe-multiwin.log" 2>&1
echo "probe rc=$?"; tail -3 "$OUT/probe-multiwin.log"
mv_ok=1
for k in 1 2 3; do
  if [ -f "$OUT/sidecar-multiwin$k.json" ]; then
    timeout 300 python3 "$CP/smoke/validate_probe.py" "$OUT" multiwin$k multiwin > "$OUT/validate-multiwin$k.log" 2>&1 || mv_ok=0
    python3 -c "import json;d=json.load(open('$OUT/validate-multiwin$k.json'));print('multiwin$k', d['verdict'], {k:v.get('pass',v) for k,v in d.items() if k[:1] in 'GI'})" 2>&1
  else mv_ok=0; echo "multiwin$k missing sidecar"; fi
done
[ "$mv_ok" = 1 ] && echo "multiwin PASS" || echo "multiwin FAIL"
echo "smoke rc=$rc"
exit $rc
