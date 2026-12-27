#!/usr/bin/env bash
# xn_node.sh SUBCOMMAND ...: per-node steps of the two-node (P8D8) runner, run on the node they concern -- locally on
# node A, through scripts/xn_on.sh (srun --overlap) on node B. One file so no step needs nested shell quoting.
#   nodeok                     node_check.sh's node_ok; last line "XN_NODEOK ok|busy-ours|fail"
#   prep JOB                   node_prep.sh (weights to NVMe, images, GSM8K, trace dataset, RDMA preflight) -> logs/job-JOB-prep-<node>.log;
#                              last line "prep ok ..." / "prep FAILED ..."
#   memprep JOB                run_queue.sbatch's node_prime + compaction + order-10 check (lines 46-83, verbatim logic);
#                              last line "XN_O10 <GB>"
#   imgload IMAGE TAR          docker load TAR when IMAGE is missing; last line "XN_IMAGE ok|missing"
#   gpufree IMAGE GPUS         free VRAM (GiB) of GPUS, space separated (pipeline_cr.sh:141-143)
#   ports P...                 the given TCP ports that already listen
#   ionic OUT                  scripts/ionic_counters.sh > OUT
#   telemetry OUT [S]          exec scripts/host_telemetry.sh OUT S (background, killed by `killwatch`)
#   hangwatch LOG_DIR CTR PORT LEG TAG    exec scripts/hang_watch2.sh (dumps to LOG_DIR/hang-dumps-LEG)
#   ctrlogs CTR OUT            docker logs CTR > OUT
#   killwatch LOG_DIR          stop this run's telemetry / hang watchers on this node
#   cleanup                    remove our lyl-dsv41* containers, the UMBP dir and leftover run watchers (node B, around
#                              every queue entry; queue_loop.sh does the same for containers on node A)
#   s49 IMAGE SP OUT           look for an S49 expert-placement plan (*.npz) in IMAGE and for expert_perm's consumer
#                              in vLLM; last line "XN_S49 <path or empty>"
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
source "$W/scripts/env.sh"
h=$(hostname -s)
cmd=${1:-}; shift || true
gids() { local g gid; for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [[ -n "$gid" ]] && echo "--group-add $gid"; done; }
case $cmd in
nodeok)
    source "$W/scripts/node_check.sh"
    NODE_BUSY_OURS=""
    if node_ok; then echo "XN_NODEOK ok"
    elif [[ -n "${NODE_BUSY_OURS:-}" ]]; then echo "XN_NODEOK busy-ours"
    else echo "XN_NODEOK fail"; fi ;;
prep)
    job=${1:?JOB}
    bash "$W/scripts/node_prep.sh" > "$W/logs/job-$job-prep-$h.log" 2>&1
    tail -1 "$W/logs/job-$job-prep-$h.log" ;;
memprep)
    job=${1:?JOB}
    plog=$W/logs/job-$job-prime-$h.log
    cache=$(free -g | awk '/Mem:/ {print $6}')
    if (( cache > ${PRIME_ABOVE_GB:-500} )); then
        # Whole node (--exclusive): no co-tenant, keep 50 GB as run_queue.sbatch does when alone on the node.
        others=$(squeue -w "$h" -h -o %i 2>/dev/null | grep -vcx "${SLURM_JOB_ID:-x}")
        keep=300; (( others == 0 )) && keep=50
        (( keep > 100 )) && keep=100
        echo "-- $(ts) $h page cache ${cache} GB -> node_prime (keep ${keep} GB free, other jobs ${others})"
        bash "$W/scripts/node_prime_ctr.sh" "$keep" > "$plog" 2>&1
        { echo "== buddyinfo after prime"; cat /proc/buddyinfo; grep -h -E " (MemFree|FilePages):" /sys/devices/system/node/node*/meminfo; } >> "$plog" 2>&1
        if [[ ${NODE_COMPACT:-1} == 1 ]]; then
            t0c=$SECONDS
            timeout 900 docker run --rm --privileged --network none --entrypoint sh "$IMAGE" -c 'sync; echo 1 > /proc/sys/vm/compact_memory' > /dev/null 2>&1
            { echo "== compact_memory rc=$? in $((SECONDS - t0c)) s; buddyinfo after compaction"; cat /proc/buddyinfo; } >> "$plog" 2>&1
            echo "-- $(ts) $h compact_memory in $((SECONDS - t0c)) s"
        fi
        tail -3 "$plog"
    fi
    o10=$(awk '$4=="Normal" {gb=$NF*4/1024; if (min=="" || gb<min) min=gb} END {printf "%d", min+0}' /proc/buddyinfo)
    echo "XN_O10 $o10" ;;
imgload)
    img=${1:?IMAGE} tar=${2:-}
    if ! docker image inspect "$img" > /dev/null 2>&1 && [[ -s "$tar" ]]; then
        timeout 2400 docker load -i "$tar" > /dev/null 2>&1 && echo "$(ts) $h loaded $img from $tar"
    fi
    docker image inspect "$img" > /dev/null 2>&1 && echo "XN_IMAGE ok" || echo "XN_IMAGE missing" ;;
gpufree)
    img=${1:?IMAGE} g=${2:?GPUS}
    # shellcheck disable=SC2046
    timeout 300 docker run --rm --network none --device /dev/kfd --device /dev/dri $(gids) -e HIP_VISIBLE_DEVICES="$g" \
        --entrypoint python3 "$img" \
        -c 'import torch; print(" ".join(str(int(torch.cuda.mem_get_info(i)[0] / 2**30)) for i in range(torch.cuda.device_count())))' 2>/dev/null | tail -1 ;;
ports)
    busy=""
    for p in "$@"; do ss -ltnH "sport = :$p" 2>/dev/null | grep -q . && busy+=" $p"; done
    echo "${busy# }" ;;
ionic)
    bash "$W/scripts/ionic_counters.sh" > "${1:?OUT}" 2>&1 ;;
telemetry)
    exec bash "$W/scripts/host_telemetry.sh" "${1:?OUT}" "${2:-2}" ;;
hangwatch)
    ld=${1:?} ctr=${2:?} port=${3:?} leg=${4:?} tag=${5:?}
    exec bash "$W/scripts/hang_watch2.sh" "$ld" "$ctr" "$port" none "$leg" > "$ld/hang-watch-$leg-$tag.log" 2>&1 ;;
ctrlogs)
    docker logs "${1:?CTR}" > "${2:?OUT}" 2>&1 ;;
killwatch)
    ld=${1:?LOG_DIR}
    # [h]/[x] keeps the pattern from matching this command line itself (user rule: no pkill -f on our own command line).
    pkill -f "[h]ost_telemetry.sh $ld" 2>/dev/null
    pkill -f "[h]ang_watch2.sh $ld" 2>/dev/null
    pkill -f "[x]n_node.sh (telemetry|hangwatch) $ld" 2>/dev/null
    true ;;
cleanup)
    docker ps -a --format '{{.Names}}' | grep -E '^lyl-dsv41' | xargs -r docker rm -f > /dev/null 2>&1
    rm -rf /dev/shm/lyl-dsv41-umbp
    pkill -f "[h]ost_telemetry.sh $W/logs/" 2>/dev/null
    pkill -f "[h]ang_watch2.sh $W/logs/" 2>/dev/null
    true ;;
s49)
    img=${1:?IMAGE} sp=${2:?SP} out=${3:?OUT}
    timeout 900 docker run --rm --network none --entrypoint bash "$img" -c "
        echo '== npz files named *S49* / expert_plan* in the image'
        find / -xdev \( -path /proc -o -path /sys -o -path /dev \) -prune -o -type f \( -iname '*S49*.npz' -o -iname 'expert_plan*' \) -print 2>/dev/null | head -20
        echo '== who reads amd_kernels.expert_perm (vLLM / amd-kernels sources)'
        grep -rn --include=*.py -E 'expert_perm' $sp/vllm $sp/amd_kernels* 2>/dev/null | grep -v test | head -30
    " > "$out" 2>&1
    p=$(sed -n '/^== npz/,/^== who/p' "$out" | grep -E '^/' | grep -i 's49' | grep -i '\.npz$' | head -1)
    [[ -z "$p" ]] && p=$(sed -n '/^== npz/,/^== who/p' "$out" | grep -E '^/.*\.npz$' | head -1)
    echo "XN_S49 $p" ;;
*)
    echo "usage: xn_node.sh nodeok|prep|memprep|imgload|gpufree|ports|ionic|telemetry|hangwatch|ctrlogs|killwatch|cleanup|s49 ..." >&2
    exit 2 ;;
esac
