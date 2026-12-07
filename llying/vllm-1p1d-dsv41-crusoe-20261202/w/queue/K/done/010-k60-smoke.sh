# K/010 (12-07): k60 bring-up = deploy P (k45 P on the new image) + D DEP2 (aiter_mega_moe + MoRI + amd_kernels), smoke,
# stop. Writes queue/K/.k60-smoke-ok when the smoke passes; prints the D route / MegaMoE / KV lines to summary.log.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k60-dep2-8a13616.sh GATE=1 STOP_AFTER_SMOKE=1 EST_MIN=70; export ARM GATE STOP_AFTER_SMOKE
entry_main() {
    local W=/shared_nfs/liyingli/vllm-pd-dpsk/w L
    bash "$snap/pipeline_cr.sh"; local rc=$?
    L=$W/logs/$RUN
    echo "$(date -u +%FT%TZ) $RUN: k60 decode: $(tr '\r' '\n' < "$L/decode.log" 2>/dev/null | grep -aoE 'amd_kernels routes: .{0,300}|amd_kernels route [a-z_0-9]+ disabled: .{0,120}|GPU KV cache size: [0-9,]+|Available KV cache memory: [0-9.]+ GiB|MegaMoE.{0,120}|mori.{0,80}(heap|HEAP).{0,60}' | sort | uniq -c | sort -rn | head -14 | tr -s ' ' | tr '\n' ';' | cut -c1-1500)" >> "$W/logs/summary.log"
    echo "$(date -u +%FT%TZ) $RUN: k60 prefill instr: $(grep -ahoE '\[(p_fp4_passthrough|mxfp4_quant_rt|p_fp8_combine|p_moe_chunk3|vpd_steplog|uva_vmm|aux_prio|thp_off)\][^\r]{0,100}' "$L/prefill.log" 2>/dev/null | sort | uniq -c | sort -rn | head -10 | tr -s ' ' | tr '\n' ';' | cut -c1-1200); steplog-d files $(ls "$L"/steplog-d 2>/dev/null | wc -l)" >> "$W/logs/summary.log"
    if grep -q "$RUN: smoke rc=0" "$W/logs/summary.log"; then touch "$W/queue/K/.k60-smoke-ok"; else rc=1; fi
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-039 job=390261 run=cr-K-010-k60-smoke-1207T0741 start=2026-12-07T07:41:25Z min=23
