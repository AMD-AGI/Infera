#!/bin/bash
# one-shot state probe for the forge2 monitor (v3-233): containers, per-op phase, forge.log age + error count
F=/mnt/m2m_nobackup/yihou/dsv41_decode_kf/forge; NS=/shared_nfs/yihou/dsv41_decode_kf/forge_status_consolidated
now=$(date +%s)
for c in $(docker ps --format '{{.Names}}' | grep '^yihou-dsv41kf-' | sort); do echo "CTR $c"; done
for o in dsv41_mxfp8_gemm_decode dsv41_sparse_mla_decode dsv41_mhc_boundary_decode dsv41_moe_experts_decode dsv41_indexer_decode; do
  L=$F/runs/$o/logs/forge.log
  age=$([ -f $L ] && echo $((now - $(stat -c %Y $L))) || echo -1)
  err=$(grep -cE "Traceback|FAILED|graph guard" $L 2>/dev/null); err=${err:-0}
  ph=$(cut -c21-60 $NS/$o/phase.txt 2>/dev/null | tr ' ' '_')
  echo "OP $o age=$age err=$err phase=$ph"
done
