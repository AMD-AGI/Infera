#!/usr/bin/env bash
# One experiment on THIS node (one-node P4D4), run by the queue runner or a burst job:
#   item.sh NAME VARIANT KIND [CONC]
#   KIND smoke  deploy with real MTP acceptance, kit smoke.sh (PD registration, chat / stream, 66k needle twice)
#        gate   smoke + GSM8K 1,319 (InferenceX run_eval through the router, real acceptance)
#        score  deploy with InferenceX's golden acceptance for MTP_STEPS, AgentX CONC lanes for DURATION s (3600)
# VARIANT is config/<VARIANT>.env (sourced after config/site.env); OVR="K=V ..." is exported after it (one-variable
# arms on top of a variant). Results: results/NAME/ (summary.txt, engine config, smoke / GSM8K / AgentX summaries,
# gzipped engine logs, host telemetry); one line per step in results/summary.txt. Exits non-zero only on a setup error.
set -uo pipefail
W=/home/liyingli/bench_agentx/sglang-main-20261203
name=${1:?name} variant=${2:?variant} kind=${3:?kind} conc=${4:-104}
O=$W/results/$name; mkdir -p "$O"
say() { echo "$(date -u +%FT%TZ) [$name] $*" | tee -a "$O/summary.txt" >> "$W/results/summary.txt"; }
set -a; . "$W/config/site.env"; . "$W/config/$variant.env"; for kv in ${OVR:-}; do export "$kv"; done; set +a
export CONC=$conc
golden() { case $1 in 3) echo 2.99;; 4) echo 3.33;; 5) echo 3.61;; esac; }
if [[ $kind == score || $kind == profile ]]; then export SIM_ACCEPT_LEN=$(golden "$MTP_STEPS"); else export SIM_ACCEPT_LEN=; fi
ip=$(ip -o -4 route get 1.1.1.1 | awk '{for (i = 1; i < NF; i++) if ($i == "src") {print $(i + 1); exit}}')
export PREFILL_NODE_IP=$ip DECODE_NODE_IP=$ip
[[ -n "$IMAGE" ]] || { say "variant $variant has no IMAGE"; exit 1; }
say "start $kind variant=$variant OVR='${OVR:-}' conc=$conc K=$MTP_STEPS sim=${SIM_ACCEPT_LEN:-real} node=$(hostname -s) image=$IMAGE"
K=$(mktemp -d /tmp/kit.XXXXXX) && cp -a "$W/kit/." "$K/" && chmod -R a+rX "$K"   # node-local snapshot: kit edits never hit a running item
(cd "$K" && bash engine/down.sh) > "$O/predown.log" 2>&1
# image (load from the tar where missing)
if ! docker image inspect "$IMAGE" > /dev/null 2>&1; then
    t0=$(date +%s); timeout 1800 docker load -i "$IMAGE_TAR" > "$O/load.log" 2>&1
    docker image inspect "$IMAGE" > /dev/null 2>&1 || { say "cannot load $IMAGE from $IMAGE_TAR"; exit 1; }
    say "loaded $IMAGE in $(( $(date +%s) - t0 )) s"
fi
bash "$W/scripts/stage_model.sh" "$MODEL_SRC" "$MODEL" >> "$O/stage.log" 2>&1 || { say "model staging failed"; exit 1; }
# GPUs free (a removed engine's VRAM can take minutes to come back), max 20 min
t0=$(date +%s)
while rocm-smi --showmemuse 2>/dev/null | awk '/VRAM%/ {if ($NF + 0 > 2) b = 1} END {exit !b}'; do
    (( $(date +%s) - t0 > 1200 )) && { say "VRAM still in use after 20 min, starting anyway"; break; }
    sleep 20
done
bash "$W/scripts/host_telemetry.sh" "$O/host-telemetry.txt" 5 > /dev/null 2>&1 & tel=$!
export RUN_ID=$name-$(date -u +%m%dT%H%M)
cleanup() {
    kill $tel 2>/dev/null
    # engine logs straight from the containers first: a failed start leaves none under runs/
    for c in $(docker ps -a --format "{{.Names}}" | grep "^${CTR:-glm52_agentx}-"); do docker logs "$c" 2>&1 | gzip -c > "$O/$c.docker.log.gz"; done
    (cd "$K" && bash engine/down.sh) > "$O/down.log" 2>&1
    run=$WORK_DIR/runs/$RUN_ID
    # keep what matters, not the AIPerf artifacts: configs, summaries, engine logs (gzipped)
    (cd "$run" 2>/dev/null && find . -maxdepth 3 \( -name '*.env' -o -name '*.json' -o -name '*.txt' -o -name '*.csv' -o -name '*.md' \) -size -20M \
        -print0 | tar --null -cf - -T - | tar -xf - -C "$O") 2>/dev/null
    for f in "$run"/logs/*.log; do [[ -f $f ]] && gzip -c "$f" > "$O/$(basename "$f").gz"; done
}
trap cleanup EXIT
# SIGTERM (preemption, scancel): containers down first, within Slurm's kill grace period, then the EXIT cleanup.
trap '(cd "$K" && timeout 25 bash engine/down.sh > /dev/null 2>&1); exit 143' TERM
t0=$(date +%s)
if ! (cd "$K" && bash engine/up.sh) > "$O/up.log" 2>&1; then
    say "up failed after $(( $(date +%s) - t0 )) s: $(grep -aE 'die|Error|error|stopped' "$O/up.log" | tail -2 | tr '\n' ' ')"; exit 0
fi
say "up in $(( $(date +%s) - t0 )) s"
# KV capacity per role (max_total_num_tokens from the engine logs), the decode-capacity screen's number
for c in prefill0 decode; do
    k=$(docker logs "${CTR:-glm52_agentx}-$c" 2>&1 | grep -a "KV Cache is allocated" | grep -aoE "#tokens: [0-9]+, KV size: [0-9.]+ GB" | sort | uniq -c | tr -s ' ' | tr '\n' ';')
    say "kv $c: ${k:-?}"
done
case $kind in
smoke|gate)
    (cd "$K" && bash engine/smoke.sh) > "$O/smoke.log" 2>&1; say "smoke rc=$? $(tail -3 "$O/smoke.log" | tr '\n' ' ' | cut -c1-300)"
    if [[ $kind == gate ]]; then
        (cd "$K" && bash engine/eval.sh) > "$O/eval.log" 2>&1
        say "gsm8k rc=$? $(grep -aE 'strict|flexible|exact_match' "$O/eval.log" | tail -4 | tr -s ' ' | tr '\n' ' ' | cut -c1-300)"
    fi
    docker logs "${CTR:-glm52_agentx}-decode" 2>&1 | grep -aoh 'accept len: [0-9.]*' | awk '{s += $3; n++} END {if (n) printf "%.2f %d\n", s / n, n}' |
        { read -r m n; say "real accept mean ${m:-?} over ${n:-0} decode log lines"; } ;;
cold)
    # repeated cold long-prefix correctness (kit/engine/cold_prefix.py): 3 lengths x COLD_REPEATS fresh needles, one at a
    # time, then 4 at once (several cold prefills entering decode together)
    (cd "$K" && COLD_REPEATS=${COLD_REPEATS:-8} COLD_PAR=1 bash engine/cold.sh) > "$O/cold-seq.log" 2>&1
    say "cold sequential rc=$? $(tail -1 "$O/cold-seq.log" | cut -c1-200)"
    (cd "$K" && COLD_REPEATS=${COLD_REPEATS:-8} COLD_PAR=4 bash engine/cold.sh) > "$O/cold-par4.log" 2>&1
    say "cold 4-parallel rc=$? $(tail -1 "$O/cold-par4.log" | cut -c1-200)" ;;
score)
    DURATION=${DURATION:-3600} bash -c "cd $K && bash engine/agentx/agentx.sh" > "$O/agentx.log" 2>&1
    rc=$?
    row=$(python3 "$K/engine/agentx/summarize.py" "$WORK_DIR/runs/$RUN_ID" 2>/dev/null | tail -1)
    echo "$row" > "$O/score-row.md"
    say "score rc=$rc: $row" ;;
profile)
    # Steady-state AgentX load at the golden acceptance, then a torch-profiler trace of PROFILE_STEPS steps on every
    # decode rank, GPU activity only and without Python stacks (SGLang defaults with_stack to True, which made the export
    # outlast 45 min: 12-04 runs r2-r4) (the variant sets DEBUG_CLR_GRAPH_PACKET_CAPTURE=0 so kernels inside HIP graphs show up); the traces
    # are copied out of the decode container into results/NAME/decode-prof/. Not a score: the load is cut short.
    DURATION=${PROFILE_LOAD_S:-1500} bash -c "cd $K && bash engine/agentx/agentx.sh" > "$O/agentx.log" 2>&1 &
    load=$!
    sleep "${PROFILE_WARM_S:-900}"
    # PROFILE_ROLE=prefill profiles the prefill server (all PP stages) instead of the decode
    if [[ ${PROFILE_ROLE:-decode} == prefill ]]; then prof_port=${PREFILL_PORT:-27201} prof_ctr=${CTR:-glm52_agentx}-prefill0
    else prof_port=${DECODE_PORT:-27301} prof_ctr=${CTR:-glm52_agentx}-decode; fi
    curl -s -m 900 -X POST "http://$DECODE_NODE_IP:$prof_port/start_profile" -H 'Content-Type: application/json' \
        ${PROFILE_ADMIN_KEY:+-H "Authorization: Bearer $PROFILE_ADMIN_KEY"} \
        -d "{\"output_dir\": \"/tmp/sgl-prof\", \"num_steps\": ${PROFILE_STEPS:-10}, \"activities\": ${PROFILE_ACTIVITIES:-[\"GPU\"]}, \"with_stack\": ${PROFILE_WITH_STACK:-false}, \"record_shapes\": false}" \
        > "$O/profile-req.txt" 2>&1
    say "start_profile rc=$? $(head -c 200 "$O/profile-req.txt")"
    # Every rank logs "Stop profiling" after its steps; the trace export then takes minutes (a 40-step GPU + CPU trace
    # took over 10 min). Wait for the stops, then for /tmp/sgl-prof to stop growing for 2 min, at most 45 min in all.
    t1=$(date +%s); last=-1; still=0
    while (( $(date +%s) - t1 < 2700 )); do
        sleep 30
        stops=$(docker logs "$prof_ctr" 2>&1 | grep -ac "Stop profiling")
        (( stops >= 4 )) || continue
        size=$(docker exec "$prof_ctr" du -sb /tmp/sgl-prof 2>/dev/null | cut -f1)
        if [[ -n "$size" && "$size" == "$last" && "$size" != 0 ]]; then still=$((still + 30)); else still=0; fi
        last=$size
        (( still >= 120 )) && break
    done
    say "profile export settled after $(( $(date +%s) - t1 )) s (stops=${stops:-0}, bytes=${last})"
    docker cp "$prof_ctr:/tmp/sgl-prof" "$O/${PROFILE_ROLE:-decode}-prof" > /dev/null 2>&1
    say "${PROFILE_ROLE:-decode} traces: $(ls "$O/${PROFILE_ROLE:-decode}-prof" 2>/dev/null | wc -l) files, $(du -sh "$O/${PROFILE_ROLE:-decode}-prof" 2>/dev/null | cut -f1)"
    docker logs --since 20m "${CTR:-glm52_agentx}-decode" 2>&1 | grep -a "Decode batch" | tail -200 > "$O/decode-batches.txt"
    wait $load ;;
*) say "unknown kind $kind" ;;
esac
python3 "$W/scripts/kfd_evict_summary.py" "$O" > "$O/kfd_evictions.txt" 2>&1 || true
say "end ($(( $(date +%s) - t0 )) s since up)"
