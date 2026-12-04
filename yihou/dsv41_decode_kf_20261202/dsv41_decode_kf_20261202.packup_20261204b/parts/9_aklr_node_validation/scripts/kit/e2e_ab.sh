#!/usr/bin/env bash
# Phase 2: e2e A/B for ONE op (one PR): two servers at once on the node's halves, arm "off" (AKLR on,
# AKLR_DISABLE=<this PR's contract ids>) and arm "on" (AKLR_DISABLE=0), same checkout (the pr-mode validated one,
# with the measurements validate wrote back, as #469 ran its "on" column), same everything else. Then the client
# (InferenceX bench_serving @e2e.yaml's sha, e2e.yaml 8k1k workload args) at each concurrency, both arms concurrently.
# Usage: e2e_ab.sh <op> [config recipe|d4 = d4] [conc list = "64 128" for d4, "16 48" for recipe] [swap 0|1]
#   swap=0: off on GPUs 0-3, on on 4-7; swap=1: the reverse (replicate on the other halves).
# Env: AITER (image|stack, default image = the recipe), ACC_LEN (4.07 recipe), SRC (checkout, default validated pr),
#      ISL/OSL (8192/1024), EXTRA_ARGS (extra serve args, both arms), TRACE (AKLR_TRACE for a served-check run).
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd); source "$K/env.sh"
op=${1:?op}; config=${2:-d4}; swap=${4:-0}
[ "$config" = d4 ] && dconc="64 128" || dconc="16 48"; concs=${3:-$dconc}
S=$(stamp); T=$op.$config.s$swap.$S; R=$RES/e2e/$T; mkdir -p "$R"
exec > >(tee -a "$R/host.log") 2>&1
[ -f "$MODEL/.complete" ] || { say "ERROR model not staged at $MODEL"; exit 1; }
src=${SRC:-$(cat "$RES/validate/$op.pr.latest" 2>/dev/null)}
[ -d "$src/.git" ] || { say "ERROR no validated pr checkout for $op (run validate_op.sh $op pr first)"; exit 1; }
# this PR's contract ids = contract_id of every schema the branch adds/changes
ids=$(cd "$src" && git diff --name-only --diff-filter=AM origin/main...HEAD -- ':(glob)aklr/plugins/**/impls/**/*.json' 2>/dev/null \
  | while read -r f; do grep -m1 -o '"contract_id": *"[^"]*"' "$f" | sed 's/.*: *"\(.*\)"/\1/'; done | sort -u | paste -sd, -)
[ -n "$ids" ] || { say "ERROR no contract ids found in $src"; exit 1; }
say "e2e $op config=$config concs=[$concs] swap=$swap src=$src head=$(git -C "$src" rev-parse --short HEAD) ids=$ids aiter=${AITER:-image}"
echo "$ids" > "$R/disable_ids.txt"; git -C "$src" status --short > "$R/src_status.txt" 2>&1

if [ "$swap" = 0 ]; then G_off=0,1,2,3; G_on=4,5,6,7; else G_off=4,5,6,7; G_on=0,1,2,3; fi
declare -A G=([off]=$G_off [on]=$G_on) PORT=([off]=30000 [on]=30100) NCCL=([off]=31000 [on]=31100) OFF=([off]=0 [on]=30000)
for arm in off on; do
  name=yihou-dsv41-aklr-e2e-$op-$arm
  docker ps -a --format '{{.Names}}' | grep -qx "$name" && { say "ERROR $name exists"; exit 1; }
  mkdir -p "$R/$arm" "$LOC/cache/e2e-$arm"
  # Private copy per arm: install_aklr.sh's editable install writes into the source tree.
  cp -a "$src" "$LOC/src/e2e.$T.$arm"
  cp "$K/e2e_server.sh" "$R/$arm/e2e_server.sh"
  docker_common "$name" "${G[$arm]}"
  docker run -d "${DOCKER_ARGS[@]}" -v "$LOC:/w" -v "$MODEL:/models/DeepSeek-V4.1-Flash:ro" \
    -v "$LOC/src/e2e.$T.$arm:/aklr" -v "$LOC/cache/e2e-$arm:/cache" -v "$R/$arm:/run" -v "$LOC/src/inferencex-e2e:/ix:ro" \
    -e ARM=$arm -e PORT=${PORT[$arm]} -e NCCL_PORT=${NCCL[$arm]} -e CONFIG=$config -e AITER=${AITER:-image} \
    -e DISABLE_IDS="$ids" -e PID_OFFSET=${OFF[$arm]} -e ACC_LEN=${ACC_LEN:-4.07} -e EXTRA_ARGS="${EXTRA_ARGS:-}" \
    -e TRACE="${TRACE:-}" -e TRITON_CACHE_DIR=/cache/triton -e XDG_CACHE_HOME=/cache/xdg \
    --label yihou.aklr.run="$T" --entrypoint bash "$IMG" /run/e2e_server.sh > "$R/$arm/cid.txt"
  say "started $name on GPUs ${G[$arm]} port ${PORT[$arm]}"
done
# server logs to files (docker logs -f, one per arm)
for arm in off on; do docker logs -f yihou-dsv41-aklr-e2e-$op-$arm > "$R/$arm/server.log" 2>&1 & done

stop_all() { for arm in off on; do docker stop -t 30 yihou-dsv41-aklr-e2e-$op-$arm > /dev/null 2>&1; done; }
wait_ready() {  # wait_ready <arm>
  local arm=$1 t0; t0=$(date +%s)
  while (( $(date +%s) - t0 < 7200 )); do
    docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41-aklr-e2e-$op-$arm" || { say "ERROR $arm container exited"; return 1; }
    curl -sf -m 5 "http://127.0.0.1:${PORT[$arm]}/v1/models" > /dev/null 2>&1 && { say "$arm ready in $(( $(date +%s) - t0 ))s"; return 0; }
    sleep 10
  done; say "ERROR $arm not ready in 7200s"; return 1
}
wait_ready off & w1=$!; wait_ready on & w2=$!
wait $w1 && wait $w2 || { stop_all; sync_results; exit 1; }
for arm in off on; do grep -m3 -E 'aklr hooks|outside their version policy' "$R/$arm/server.log" | sed "s/^/[$arm] /"; done

run_point() {  # run_point <arm> <conc>
  local arm=$1 c=$2 n=$(( 10 * $2 > 100 ? 10 * $2 : 100 ))
  docker exec "yihou-dsv41-aklr-e2e-$op-$arm" bash -c "cd /ix && PYTHONPATH=/ix python3 -m infx.bench_serving.benchmark_serving \
    --backend vllm --base-url http://127.0.0.1:${PORT[$arm]} --model $SERVED --tokenizer /models/DeepSeek-V4.1-Flash \
    --trust-remote-code --dataset-name random --random-input-len ${ISL:-8192} --random-output-len ${OSL:-1024} \
    --random-range-ratio 1.0 --seed $c --num-prompts $n --max-concurrency $c --request-rate inf --ignore-eos \
    --num-warmups $(( 2 * c )) --percentile-metrics ttft,tpot,itl,e2el --save-result --result-dir /run \
    --result-filename c$c.json" > "$R/$arm/client_c$c.log" 2>&1
}
for c in $concs; do
  say "point c$c both arms"
  run_point off "$c" & p1=$!; run_point on "$c" & p2=$!
  wait $p1; r1=$?; wait $p2; r2=$?
  say "c$c done rc off=$r1 on=$r2"
done
for arm in off on; do docker exec "yihou-dsv41-aklr-e2e-$op-$arm" bash -c 'pip list 2>/dev/null | grep -iE "^(amd-aiter|aklr|sglang|triton|flydsl|torch) "' > "$R/$arm/pip.txt" 2>&1; done
stop_all
say "e2e $op done -> $R"
docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$R:/r" -v "$K:/k:ro" --entrypoint python3 "$IMG" /k/summarize_e2e.py /r \
  | tee "$R/summary.md"
sync_results
