#!/usr/bin/env bash
# Node checks at the start of a run job; sourced by run_once2.sbatch / run_opt.sbatch after env.sh.
# node_ok: 0 if this node can host a run, else prints why and returns 1. resubmit SCRIPT: excludes this node and
# submits SCRIPT again with the same name and exports (up to 4 times; RESUB counts them).
node_ok() {
    local h jobs others foreign load1 dk r memavail shmfree
    h=$(hostname -s)
    id -nG | tr ' ' '\n' | grep -qx docker || { echo "== $h: no docker group for $(id -un) ($(id -nG))"; return 1; }
    dk=$( (timeout 180 docker pull -q busybox:1.36 && timeout 60 docker run --rm --network none busybox:1.36 true && echo run-ok) 2>&1)
    case "$dk" in *run-ok*|*toomanyrequests*) dk=ok ;; *) dk=fail ;; esac
    memavail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
    shmfree=$(df -BG --output=avail /dev/shm | tail -1 | tr -dc 0-9)
    r="amdgpu=$(cat /sys/module/amdgpu/version) docker=$(curl -s -m 15 -o /dev/null -w %{http_code} --unix-socket /var/run/docker.sock http://localhost/images/json) run=$dk memavail_gb=$memavail shm_free_gb=$shmfree"
    echo "-- $r"
    # 12-15: v3-213 started at memavail 2454 GB (other nodes 2647-2658) and every round's Engram tables fell back to
    # /dev/shm ("NUMA node 0 fell below its 68.9 GiB reserve"): log each NUMA node's available memory, same formula as
    # vLLM's get_memory_node_info (free + file pages + reclaimable slab), to learn what a good node has.
    echo "-- per-NUMA available GiB: $(for n in /sys/devices/system/node/node[0-9]*; do awk -v n="${n##*node}" '/ (MemFree|Active\(file\)|Inactive\(file\)|SReclaimable):/ {s += $4} END {printf "node%s=%d ", n, s / 1048576}' "$n/meminfo"; done)"
    # Another of our jobs on this node (11-28: R28's resubmission landed on R27's node and its `wrap down` tore R27's
    # containers down 45 min into the scored hour): the pipelines share container names and ports. Not the node's
    # fault, so resubmit() only avoids it for this submission (NODE_BUSY_OURS) instead of excluding it for good.
    local ours
    ours=$(squeue -w "$h" -u "$(id -un)" -h -o %i 2>/dev/null | grep -vx "${SLURM_JOB_ID:-x}" | paste -sd, -)
    if [[ -n "$ours" ]]; then NODE_BUSY_OURS=1; echo "== $h: our job(s) $ours already run here"; return 1; fi
    [[ "$r" == *docker=200* && "$r" == *run=ok* ]] || { echo "== $h: docker check failed"; return 1; }
    # UMBP 449 GB + two engines' Engram tables (2 x 189 GiB in /dev/shm) + engine and client processes.
    (( memavail >= 1100 && shmfree >= 450 )) || { echo "== $h: not enough free host memory / shm"; return 1; }
    # Containers on a node where spur shows no other job run outside the scheduler (v3-180 on 11-23: ten agent
    # containers, load ~70). They starved AIPerf's workers at start-up and hung the replay, so refuse such nodes,
    # and any node already loaded before we start.
    jobs=$(squeue -w "$h" -h -o %i 2>/dev/null)
    others=$(grep -vcx "${SLURM_JOB_ID:-x}" <<<"$jobs")
    # 12-14: cluster services (the AMD device metrics exporter, crusoe-amd-exporter) are not leftovers: never stop them.
    local infra='^(lyl-dsv41.*|crusoe-amd-exporter)$'
    foreign=$(docker ps --format '{{.Names}}' | grep -vcE "$infra")
    load1=$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)
    echo "-- other jobs $others, other containers $foreign, load $(cut -d' ' -f1-3 /proc/loadavg)"
    # 12-02 (user): containers left behind by others on a node where the scheduler shows no other job are stopped
    # (docker stop only, never removed; LOG "待重点 review"). With another job on the node they may be its own: refuse.
    if (( others == 0 && foreign > 0 )); then
        echo "-- stopping leftover containers (no other job on $h): $(docker ps --format '{{.Names}}' | grep -vE "$infra" | tr '\n' ' ')"
        docker ps --format '{{.Names}}' | grep -vE "$infra" | xargs -r docker stop -t 30 > /dev/null 2>&1
        foreign=$(docker ps --format '{{.Names}}' | grep -vcE "$infra")
        load1=$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)
    fi
    if (( (others == 0 && foreign > 0) || load1 > 32 )); then
        echo "== $h: busy outside the scheduler"; return 1
    fi
    return 0
}

resubmit() {
    local script=$1 n=${RESUB:-0}
    (( n < 4 )) || { echo "== resubmitted $n times already; giving up"; return 0; }
    [[ -n "${NODE_BUSY_OURS:-}" ]] || grep -qx "$(hostname -s)" "$W/exclude_nodes.txt" || hostname -s >> "$W/exclude_nodes.txt"
    # Also avoid this node (busy with our own job) and every node our other jobs run on.
    local avoid
    avoid=$( (cat "$W/exclude_nodes.txt"; hostname -s; squeue -u "$(id -un)" -h -t R,CG -o %N 2>/dev/null) | grep -v '^$' | sort -u | paste -sd, -)
    # Drop this job's own scheduler and GPU variables so the new job gets fresh ones (SPUR_* stays: it names the
    # controller).
    local drop=() v
    for v in $(env | grep -oE '^(SLURM_[A-Z0-9_]+|ROCR_VISIBLE_DEVICES|CUDA_VISIBLE_DEVICES|GPU_DEVICE_ORDINAL|HIP_VISIBLE_DEVICES|PREFILL_GPUS|DECODE_GPUS)='); do
        drop+=(-u "${v%=}")
    done
    # Keep the job's account / QOS (11-27: a burst job resubmitted without them fell back to the script's hyperloom header).
    # spur requires a time limit on every submission (12-02: A's resubmission failed without one): keep this job's.
    local tl; tl=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %l 2>/dev/null | tr -d ' '); [[ -z "$tl" || "$tl" == UNLIMITED ]] && tl=12:00:00
    ( cd "$W" && env "${drop[@]}" sbatch -J "${SLURM_JOB_NAME:-lyl-dsv41}" -x "$avoid" -t "$tl" \
        ${SLURM_JOB_ACCOUNT:+-A "$SLURM_JOB_ACCOUNT"} ${SLURM_JOB_QOS:+-q "$SLURM_JOB_QOS"} \
        --export=ALL,RESUB=$((n + 1)) "$script" ) 2>&1 | sed 's/^/== /'
}
