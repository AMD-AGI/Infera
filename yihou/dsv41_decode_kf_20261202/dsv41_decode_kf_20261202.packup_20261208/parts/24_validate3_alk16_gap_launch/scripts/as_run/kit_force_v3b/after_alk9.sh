#!/usr/bin/env bash
# Node side (lead 12-05 ~07:50Z, v3-158). After the alk9 4-op overlay pass:
#  (1) NATIVE c320 arm (no AKLR, no overlay; tag nax10): the clean baseline. Every AKLR-loaded arm (off/on/main) runs
#      aiter's PRESHUFFLED MXFP8 GEMM by AKLR main #515's default (SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE via dsv41_glue),
#      the overlay and native arms run the image's default GEMM path.
#  (2) the 5-way table native / AKLR-off / AKLR-on / AKLR-main / overlay (compare.py) + that note.
#  (3) the indexer gate + idx-off (alk7) + idx-on (alk8) ONLY if forge2's fixed idx dirs are marked ready
#      ($O6_idx/GATE_READY and $O6_idxoff/GATE_READY exist) AND gate + both arms fit before DEADLINE_Z (145 min); else skip.
# Usage: after_alk9.sh <job>
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd); source "$K/env.sh"
JOB=${1:?job}; DL=$(date -u -d "today ${DEADLINE_Z:-11:30}" +%s); O6=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523
N=/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs
mkdir -p "$RES/pd"; exec > >(tee -a "$RES/after_alk9.log") 2>&1
left() { echo $(( (DL - $(date +%s)) / 60 )); }
say "after_alk9 start; deadline $(date -u -d @"$DL" +%H:%MZ), $(left) min left"
for t in nax10 alk7 alk8; do [ -e "$N/s16-$t-2p1d4-stickyp2-mr1024-m085d084" ] && { say "REFUSE: $t already used"; exit 9; }; done
while pgrep -f "combined.sh" > /dev/null; do sleep 20; done
while docker ps --format '{{.Names}}' | grep -q '^yihou-dsv41-s16-'; do sleep 20; done
say "alk9 pass ended"

# (1) native arm
[ "$(left)" -ge 60 ] || { say "SKIP native arm: $(left) min left"; sync_results; exit 0; }
bash "$K/pd/run_ab.sh" "$JOB" native 320 10 native || { say "STOP: native arm failed"; sync_results; exit 4; }

# (2) 5-way table
a=()
for x in s16-nax10:native s16-alf6:aklr_off s16-aln6:aklr_on s16-alm6:aklr_main s16-alk9:overlay; do
  f=$N/${x%%:*}-2p1d4-stickyp2-mr1024-m085d084-c320/bench/inferencex_result.json
  [ -f "$f" ] && a+=("${x##*:}=/n/${f#$N/}")
done
{ echo "# c320 5-way, v3-158, AKLR image (single runs)"
  echo "Note: AKLR main #515 (b2bea5af) makes AKLR set SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE by default when it loads, so the AKLR"
  echo "arms (aklr_off/aklr_on/aklr_main) run aiter's preshuffled MXFP8 GEMM; native and overlay run the image's default"
  echo "GEMM path. The overlay covers smla/mhc/gemm/topk; the AKLR PRs cover mhc/indexer/smla/moe/gemm (gemm 0 served there)."
  echo
  docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$N:/n:ro" -v "$K/pd:/k:ro" --entrypoint python3 "$IMG" /k/compare.py "${a[@]}"
} > "$RES/pd/all.5way.md" 2>&1
cat "$RES/pd/all.5way.md"; sync_results

# (3) indexer gate + pair, only if ready and it fits
if [ ! -f "${O6}_idx/GATE_READY" ] || [ ! -f "${O6}_idxoff/GATE_READY" ]; then say "SKIP idx gate + pair: fixed idx dirs not marked GATE_READY"; sync_results; exit 0; fi
[ "$(left)" -ge 145 ] || { say "SKIP idx gate + pair: needs 145 min, $(left) min left"; sync_results; exit 0; }
G=$LOC/overlay/gate_idx3; O=$RES/gate_idx3; mkdir -p "$O"; cp -a "${O6}_idx" "$G"
OVL=$G IMG=$IMG GPU=0 OUT=$O bash "$G/smoke_idx_0523_run.sh" > "$O/gate_driver.log" 2>&1; rc=$?
say "gate rc=$rc last: $(tail -1 "$O/gate_driver.log")"; sync_results
[ "$rc" = 0 ] && tail -1 "$O/gate_driver.log" | grep -q GATE_PASS || { say "STOP: indexer gate failed"; exit 3; }
OVL_DIR=${O6}_idxoff bash "$K/combined.sh" "$JOB" overlay 7 || { say "STOP: idx-off failed"; exit 5; }
[ "$(left)" -ge 60 ] || { say "SKIP idx-on: $(left) min left"; sync_results; exit 0; }
OVL_DIR=${O6}_idx bash "$K/combined.sh" "$JOB" overlay 8 || { say "STOP: idx-on failed"; exit 6; }
sync_results; say "after_alk9 done; $(left) min left"
