#!/bin/bash
# Round 3, ON the node host (12-04): stage the round-1 capture data (NFS kfcap_v3121: routing.pt v2 + 63 indexer chains)
# node-local into $FR/kfcap and write DONE so the MoE / indexer campaigns leave WAIT_DATA (same step as r2_node_t3prof.sh
# step 6, without the profile). The indexer ws links data/idx -> $FR/kfcap (ctr_role.sh stage_data). Deletes nothing.
set -uo pipefail
F=${FR:-/mnt/m2m_nobackup/yihou/dsv41_decode_kf/forge}; N=/shared_nfs/yihou/dsv41_decode_kf
NS=${NS:-$N/forge_status_r3}
say() { echo "$(date -u +%FT%TZ) [r3_node_prep] $*" | tee -a "$NS/r3_node_prep.log"; }
mkdir -p "$F/kfcap" "$NS"
[ -f "$F/kfcap/DONE" ] && { say "kfcap already DONE"; exit 0; }
t0=$SECONDS
cp -n "$N/kfcap_v3121/routing.pt" "$N/kfcap_v3121/routing_stats.md" "$F/kfcap/" \
  && ls "$N"/kfcap_v3121/idx/idx.*.pt | xargs -P 8 -I{} cp -n {} "$F/kfcap/" \
  && [ "$(ls "$F"/kfcap/idx.*.pt | wc -l)" = "$(ls "$N"/kfcap_v3121/idx/idx.*.pt | wc -l)" ] \
  && touch "$F/kfcap/DONE" && say "kfcap staged ($(du -sh "$F/kfcap" | cut -f1), $((SECONDS - t0)) s) + DONE: MoE/indexer campaigns start" \
  || { say "ERROR kfcap staging"; exit 1; }
