#!/bin/bash
# Run round_p7.sh points one after another. Usage: queue_p7.sh CONTAINER "NAME ARM PRESETKEY ARGS..." ...
# PRESETKEY: ep2 | ep2ds (ep2 + DSPARK block 5 + SIM acc 3.51 env). Deletes nothing.
K=/data/yihou/moefix_20261130/kvfmt_decode; C=$1; shift
P=sglang_inproc/presets
SIM="SGLANG_SIMULATE_ACC_LEN=3.51 SGLANG_SIMULATE_ACC_METHOD=match-expected SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token"
for spec in "$@"; do
  read -r -a a <<< "$spec"; N=${a[0]} ARM=${a[1]} PK=${a[2]}
  case $PK in
    ep2) PR="$P/dsv41_p2_tp2_dpa2_ep2.args"; X="";;
    ep2ds) PR="$P/dsv41_p2_tp2_dpa2_ep2.args $P/dsv41_dspark.args"; X="$SIM";;
  esac
  CONTAINER=$C PRESET="$PR" P7_EXTRA_ENV="$X" bash $K/round_p7.sh "$N" "$ARM" "${a[@]:3}"
done
echo "$(date -u +%FT%TZ) queue $C done" >> $K/round_p7.status
