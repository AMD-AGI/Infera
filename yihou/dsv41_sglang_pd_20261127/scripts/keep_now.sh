#!/bin/bash
# Keepalive now (round 9 scored 09:58:28Z): stop leftover round-9 engines on v3-158/v3-190, then start a single-node HiCache run on
# v3-055, v3-158, v3-190 so their old jobs stay busy until they end (else idle release cancels the replacements).
SR=~/.claude/skills/machine-pool/scripts/spur_remote.sh; N=/shared_nfs/yihou/dsv41_vllm_pd_20261119
for x in 335176:b 335063:c; do j=${x%%:*}; s=${x##*:}
  timeout 150 $SR "spur exec $j -- bash -c 'for c in \$(docker ps --format {{.Names}} | grep ^yihou-dsv41-s10-p16d8-hic-$s-); do timeout 60 docker stop -t 15 \$c >/dev/null 2>&1; done; docker ps --format {{.Names}} | grep ^yihou || echo none'" 2>&1 | grep -v WARNING | sed "s/^/$j: /"
done
for x in 335176:v3158k 335063:v3190k 334947:v3055k; do j=${x%%:*}; t=${x##*:}
  for i in $(seq 1 20); do c=$(timeout 60 $SR "spur exec $j -- bash -c 'docker ps --format {{.Names}} | grep -c ^yihou-dsv41-'" 2>&1 | grep -E '^[0-9]+$' | tail -1); [ "${c:-1}" = 0 ] && break; sleep 15; done
  timeout 90 $SR "spur exec $j -- bash -c 'N=$N; cd /tmp; setsid nohup bash \$N/runs/chain/go_r8ab.sh $j $t keep \"--enable-hierarchical-cache --hicache-ratio 1.5\" > \$N/runs/chain/r8ab-$t.log 2>&1 < /dev/null & disown; echo started $t'" 2>&1 | grep -v WARNING
  echo "$(date -u +%T) $t launched (containers before: ${c:-?})"
done
