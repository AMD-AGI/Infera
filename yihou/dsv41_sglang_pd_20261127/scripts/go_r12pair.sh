#!/bin/bash
# Round 12 same-node MoE pair on one node: (1) base = HiCache 1.5 default MoE (a8w4), (2) a4w4 = same + P env
# SGLANG_USE_AITER_MOE_GU_ITLV=0. Both via go_r12ab.sh (GSM8K-200 accuracy before the bench point, persistent Triton cache).
# During each run's warmup a P torch profile (8 prefill steps) is captured to confirm the MoE kernel names actually used.
# Usage: go_r12pair.sh <job> <node>
JOB=${1:?job}; NODE=${2:?node}; N=/shared_nfs/yihou/dsv41_vllm_pd_20261119
prof() {  # <tag>: wait until the client is in warmup with P waiting > 0, then capture 8 P steps
  local T=$1
  for i in $(seq 1 240); do grep -q "Phase warmup" $N/runs/$T-c768/bench/client.log 2>/dev/null && break; sleep 15; done
  sleep 240
  curl -s -m 60 -X POST http://127.0.0.1:6100/start_profile -H 'Content-Type: application/json' -d "{\"output_dir\": \"/tmp/prof_$T\", \"num_steps\": 8, \"profile_by_stage\": true, \"activities\": [\"CPU\",\"GPU\"], \"with_stack\": false, \"record_shapes\": false, \"detailed_annotations\": true, \"profile_prefix\": \"$T\"}"
  echo " $(date -u +%FT%TZ) prof requested $T"
  sleep 120; mkdir -p $N/runs/$T/prof_p0; cp /mnt/m2m_nobackup/yihou/dsv41_sgl/$T/p0/tmp/prof_$T/*.trace.json.gz $N/runs/$T/prof_p0/ 2>/dev/null
  echo "$(date -u +%FT%TZ) prof copied: $(ls $N/runs/$T/prof_p0 2>/dev/null | wc -l) files"
}
for v in base a4w4; do
  T=s12-$NODE-$v-c768f
  ( prof $T ) &
  if [ $v = base ]; then bash $N/runs/chain/go_r12ab.sh $JOB $NODE $v "" ""
  else bash $N/runs/chain/go_r12ab.sh $JOB $NODE $v "" "SGLANG_USE_AITER_MOE_GU_ITLV=0"; fi
  wait
done
echo "$(date -u +%FT%TZ) go_r12pair: done"
