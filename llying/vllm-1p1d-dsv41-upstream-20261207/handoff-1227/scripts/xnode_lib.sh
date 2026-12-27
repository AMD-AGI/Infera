#!/usr/bin/env bash
# Helpers for scripts/xnode_rdma.sbatch (two-node RDMA + Mooncake check, P8D8 M0). The sbatch copies this file and
# xnode_mc.py into $XN_OUT/bin and runs the copies, so editing these files never touches a running job.
# Subcommands run either on a node's HOST (via `srun -w <node> --overlap`) or INSIDE the test container (via
# `docker exec`); which one is noted per subcommand. All settings come from $XN_OUT/cfg.sh (written by the sbatch).
# Every external command has its own `timeout`: a killed `docker exec` client does not stop the process it started.
set -uo pipefail
: "${XN_OUT:?XN_OUT must name the output dir of the run}"
OUT=$XN_OUT
# shellcheck source=/dev/null
source "$OUT/cfg.sh"
read -r -a NIC <<<"${NICS:-}"
N=${#NIC[@]}
ts() { date -u +%FT%TZ; }
mgmtip() { ip -o -4 route get 8.8.8.8 2>/dev/null | awk '{for (i = 1; i < NF; i++) if ($i == "src") print $(i + 1)}'; }
say() { echo "[$(ts) ${XN_NODE:-$(hostname -s)}] $*"; }

# Poll a file in a directory by readdir, not stat: NFS caches a negative stat for ~30 s.
wait_name() { # path timeout_s
    local d n end; d=$(dirname "$1"); n=$(basename "$1"); end=$((SECONDS + $2))
    while ((SECONDS < end)); do ls "$d" 2>/dev/null | grep -qxF "$n" && return 0; sleep 0.5; done
    return 1
}
gid_addr() { # sysfs GID -> an address ping understands (IPv4-mapped GIDs -> dotted IPv4)
    local g=$1
    if [[ $g == 0000:0000:0000:0000:0000:ffff:* ]]; then
        local h=${g#0000:0000:0000:0000:0000:ffff:}; h=${h//:/}
        printf '%d.%d.%d.%d\n' $((16#${h:0:2})) $((16#${h:2:2})) $((16#${h:4:2})) $((16#${h:6:2}))
    else echo "$g"; fi
}

# --- HOST: per-node RDMA inventory -> info-<node>.txt (human) and nics-<node>.tsv (one row per RDMA device) ---------
nicinfo() {
    local node=$1 d p nd gid typ v4 v6 i
    local tsv=$OUT/nics-$node.tsv txt=$OUT/info-$node.txt
    printf 'dev\tstate\tphys\trate\tnetdev\tgid\tgid_type\tnuma\tpci\tmtu\tipv4\tipv6\n' > "$tsv"
    {
        echo "== $node $(ts) kernel $(uname -r) amdgpu $(cat /sys/module/amdgpu/version 2>/dev/null)"
        echo "mgmt ip: $(mgmtip)"
        echo "host ib_write_bw: $(command -v ib_write_bw || echo none)   host rdma tool: $(command -v rdma || echo none)"
        for d in $(ls /sys/class/infiniband 2>/dev/null | sort -V); do
            p=/sys/class/infiniband/$d/ports/1
            nd=$(ls "/sys/class/infiniband/$d/device/net" 2>/dev/null | head -1)
            gid=$(cat "$p/gids/$GIDX" 2>/dev/null); typ=$(cat "$p/gid_attrs/types/$GIDX" 2>/dev/null)
            v4=""; v6=""
            if [[ -n "$nd" ]]; then
                v4=$(timeout 5 ip -o -4 addr show dev "$nd" 2>/dev/null | awk '{print $4}' | paste -sd, -)
                v6=$(timeout 5 ip -o -6 addr show dev "$nd" scope global 2>/dev/null | awk '{print $4}' | paste -sd, -)
            fi
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$d" "$(awk '{print $2}' "$p/state" 2>/dev/null)" \
                "$(cut -d: -f2- "$p/phys_state" 2>/dev/null | tr -d ' ')" "$(tr ' ' '_' < "$p/rate" 2>/dev/null)" "${nd:--}" \
                "${gid:--}" "$(tr ' ' '_' <<<"${typ:--}")" "$(cat "/sys/class/infiniband/$d/device/numa_node" 2>/dev/null)" \
                "$(basename "$(readlink -f "/sys/class/infiniband/$d/device")")" "$(cat "/sys/class/net/$nd/mtu" 2>/dev/null || echo -)" \
                "${v4:--}" "${v6:--}" >> "$tsv"
            echo "-- $d netdev=${nd:--} state=$(cat "$p/state" 2>/dev/null) rate=$(cat "$p/rate" 2>/dev/null)"
            for i in 0 1 2 3; do echo "   gid[$i]=$(cat "$p/gids/$i" 2>/dev/null) $(cat "$p/gid_attrs/types/$i" 2>/dev/null)"; done
            [[ -n "$nd" ]] && { echo "   routes v4: $(timeout 5 ip -4 route show dev "$nd" 2>/dev/null | paste -sd';' -)"
                                echo "   routes v6: $(timeout 5 ip -6 route show dev "$nd" 2>/dev/null | grep -v '^fe80' | paste -sd';' -)"; }
        done
        echo "-- policy routing rules (a rail with its own table shows up here)"
        timeout 5 ip -6 rule show 2>/dev/null | head -40
        timeout 5 ip -4 rule show 2>/dev/null | head -40
        echo "-- AMD GPUs by PCI address (HIP index order is usually this order; check against nics' pci/numa)"
        for p in /sys/bus/pci/devices/*; do
            [[ $(cat "$p/vendor" 2>/dev/null) == 0x1002 && $(cat "$p/class" 2>/dev/null) == 0x0380* ]] || continue
            echo "   gpu $(basename "$p") numa=$(cat "$p/numa_node" 2>/dev/null)"
        done
        echo "-- rdma link"; timeout 10 rdma link show 2>&1 | head -20
        echo "-- nicctl qos / dcqcn (needs passwordless sudo; InferenceX MI355X hook expects DSCP + PFC + DCQCN)"
        timeout 20 sudo -n nicctl show qos 2>&1 | head -30
        timeout 20 sudo -n nicctl show dcqcn 2>&1 | grep -E 'ROCE device|Status|DSCP' | head -30
        echo "-- non-zero ionic counters at start"
        for d in /sys/class/infiniband/ionic_*; do
            for f in "$d"/ports/1/hw_counters/* "$d"/ports/1/counters/*; do
                [[ -f "$f" ]] || continue; v=$(cat "$f" 2>/dev/null) || continue
                [[ "$v" != 0 ]] && echo "   $(basename "$d") $(basename "$f") $v"
            done
        done | grep -iE 'err|retx|retry|timeout|drop|discard|nak|cnp|ecn' | head -80
    } > "$txt" 2>&1
}

# --- HOST: make the image present, start the test container (non-privileged), probe the tools in it ---------------
prep() {
    local node=$1 g gid gids=()
    rm -f "$OUT/rdv/prep-$node.ok"
    id -nG | tr ' ' '\n' | grep -qx docker || { say "no docker group"; return 1; }
    nicinfo "$node"
    if ! timeout 60 docker image inspect "$IMAGE" > /dev/null 2>&1; then
        say "image $IMAGE missing: docker load from $IMAGE_TAR"
        [[ -r "$IMAGE_TAR" ]] && timeout 2400 docker load -q -i "$IMAGE_TAR"
        timeout 60 docker image inspect "$IMAGE" > /dev/null 2>&1 || { say "image unavailable"; return 1; }
    fi
    timeout 120 docker rm -f "$CTRN" > /dev/null 2>&1
    local life=$((CTR_END - $(date +%s))); ((life < 120)) && life=120   # ends with the job's budget even if no cleanup runs
    for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [[ -n "$gid" ]] && gids+=(--group-add "$gid"); done
    # Same device / capability set as the kit's engine container (common.sh start_container); never --privileged
    # (docker-authz refuses it). --rm + a bounded sleep: the container ends by itself even if no cleanup runs.
    timeout 300 docker run -d --rm --name "$CTRN" --network host --ipc host --shm-size 16g \
        --device /dev/kfd --device /dev/dri --device /dev/infiniband "${gids[@]}" \
        --cap-add IPC_LOCK --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 \
        -v "$W:$W" -e XN_OUT="$OUT" -e XN_NODE="$node" --entrypoint '' "$IMAGE" sleep "$life" > /dev/null \
        || { say "docker run failed"; return 1; }
    timeout 300 docker exec "$CTRN" bash "$BIN/xnode_lib.sh" tools > "$OUT/tools-$node.txt" 2>&1
    echo "host_ib_write_bw=$(command -v ib_write_bw || echo none)" >> "$OUT/tools-$node.txt"
    echo "host_ib_tclass=$( (timeout 10 ib_write_bw --help 2>&1 || true) | grep -c -- '--tclass')" >> "$OUT/tools-$node.txt"
    touch "$OUT/rdv/prep-$node.ok"
    say "prep ok: $(paste -sd' ' "$OUT/tools-$node.txt" | cut -c1-400)"
}

# --- CONTAINER: what the image offers (key=value lines) -------------------------------------------------------------
tools() {
    echo "ib_write_bw=$(command -v ib_write_bw || echo none)"
    echo "ib_tclass=$( (timeout 10 ib_write_bw --help 2>&1 || true) | grep -c -- '--tclass')"
    echo "ibv_ports_active=$(timeout 30 ibv_devinfo 2>/dev/null | grep -c PORT_ACTIVE)"
    echo "ping=$(command -v ping || echo none)"
    echo "te_bench=$( (command -v transfer_engine_bench || timeout 60 find /usr/local /opt /usr/lib/python3* -maxdepth 7 -name 'transfer_engine_bench*' -type f 2>/dev/null) | head -1)"
    local d
    d=$(timeout 120 python3 -c 'import mooncake, os; print(os.path.dirname(mooncake.__file__))' 2>/dev/null | tail -1)
    echo "mooncake_dir=${d:-none}"
    echo "mooncake_version=$(timeout 60 pip show mooncake-transfer-engine-rocm mooncake-transfer-engine 2>/dev/null | awk '/^Version/ {print $2}' | head -1)"
    # Which Mooncake env knobs this build knows (the name is in the binary iff the build reads it).
    local s
    for s in MC_ENABLE_DEST_DEVICE_AFFINITY MC_ENABLE_HCA_PEER_AFFINITY MC_CUSTOM_TOPO_JSON MC_IB_TC MC_IB_TRAFFIC_CLASS MC_GID_INDEX; do
        if [[ -n "$d" ]] && timeout 60 grep -rlaq "$s" "$d" --include='*.so*' 2>/dev/null; then echo "mc_knows_$s=1"; else echo "mc_knows_$s=0"; fi
    done
    echo "gem_so=$([[ -r $GEM_SO ]] && echo "$GEM_SO" || echo none)"
    echo "torch_gpus=$(timeout 120 python3 -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null | tail -1)"
}

# --- HOST on A (falls back to the container): ping every B rail address from every A rail netdev -------------------
pingmx() {
    local A=$1 B=$2 i j nd addr r rtt
    local pingcmd=(ping)
    if ! command -v ping > /dev/null || ! timeout 5 ping -c 1 -W 1 127.0.0.1 > /dev/null 2>&1; then
        if [[ ${XN_IN_CTR:-0} == 0 ]]; then
            timeout 400 docker exec -e XN_IN_CTR=1 "$CTRN" bash "$BIN/xnode_lib.sh" ping "$A" "$B"; return
        fi
        say "ping not usable here"; echo "# ping unavailable" > "$OUT/ping.tsv"; return
    fi
    : > "$OUT/ping.tsv"
    for ((i = 0; i < N; i++)); do
        nd=$(awk -F'\t' -v d="${NIC[i]}" '$1 == d {print $5}' "$OUT/nics-$A.tsv")
        (
            for ((j = 0; j < N; j++)); do
                addr=$(gid_addr "$(awk -F'\t' -v d="${NIC[j]}" '$1 == d {print $6}' "$OUT/nics-$B.tsv")")
                r=$(timeout 6 "${pingcmd[@]}" -c 2 -i 0.2 -W 2 -I "$nd" "$addr" 2>&1); rc=$?
                rtt=$(grep -oE 'rtt [^=]+= [0-9.]+' <<<"$r" | grep -oE '[0-9.]+$')
                printf '%d\t%d\t%s\t%s\t%s\n' "$i" "$j" "$rc" "${rtt:--}" "$(tail -1 <<<"$r" | tr '\t' ' ' | cut -c1-80)"
            done > "$OUT/ping/i$i.tsv"
        ) &
    done
    wait
    cat "$OUT"/ping/i*.tsv > "$OUT/ping.tsv"
}

# --- CONTAINER or HOST: one ib_write_bw round. Round r pairs A nic i with B nic (i+r)%N (each NIC once per side per
# round, all N in parallel). Round N is the diagonal again with --tclass=$IB_TC (the AMD MI355X fabric's tc 104). ---
ibargs() { local r=$1; echo "-x $GIDX -s $IB_SIZE -D $IB_DUR --report_gbits -F $( ((r >= N)) && echo "--tclass=$IB_TC")"; }
ibport() { echo $((IB_PORT0 + $1 * 32 + $2)); }
listening() { # port -> 0 if a TCP socket listens on it
    local hex; hex=$(printf '%04X' "$1")
    awk -v h="$hex" '$4 == "0A" {split($2, a, ":"); if (a[2] == h) f = 1} END {exit !f}' /proc/net/tcp /proc/net/tcp6
}
ibbw_server() {
    local r=$1 i j port up
    for ((i = 0; i < N; i++)); do
        j=$(((i + r) % N)); port=$(ibport "$r" "$i")
        # shellcheck disable=SC2046
        timeout $((IB_DUR + 60)) ib_write_bw -d "${NIC[j]}" -p "$port" $(ibargs "$r") > "$OUT/ib/r$r-i$i-j$j.srv" 2>&1 &
    done
    for ((up = 0; up < 40; up++)); do
        local all=1; for ((i = 0; i < N; i++)); do listening "$(ibport "$r" "$i")" || all=0; done
        ((all)) && break; sleep 0.5
    done
    sleep 3   # ib_write_bw needs a few seconds of RDMA setup after LISTEN (Infera netperf: >= 3 s)
    date -u +%FT%TZ > "$OUT/rdv/ib-r$r.ready"
    wait
}
ibbw_client() {
    local r=$1 peer=$2 i j
    wait_name "$OUT/rdv/ib-r$r.ready" 90 || { say "round $r: server never ready"; return 1; }
    for ((i = 0; i < N; i++)); do
        j=$(((i + r) % N))
        (
            # shellcheck disable=SC2046
            timeout $((IB_DUR + 30)) ib_write_bw -d "${NIC[i]}" -p "$(ibport "$r" "$i")" $(ibargs "$r") "$peer" > "$OUT/ib/r$r-i$i-j$j.cli" 2>&1
            echo $? > "$OUT/ib/r$r-i$i-j$j.rc"
        ) &
    done
    wait
}

# --- CONTAINER: Mooncake endpoints. Env exactly as the kit's leg.sh (GEM mode on crusoe) + the per-process topology
# json from leg.sh:99-109 (cuda:i -> nics[GPUS[i]], cpu:0 = first half, cpu:1 = second half). -----------------------
topo() { # gpus nics_csv path   (verbatim logic of KIT/engine/leg.sh)
    python3 - "$1" "$2" "$3" <<'PY'
import json, sys
gpus = [int(g) for g in sys.argv[1].split(",")]
nics = sys.argv[2].split(",")
half = len(nics) // 2
t = {f"cuda:{i}": [[nics[g]], []] for i, g in enumerate(gpus)}
t.update({"cpu:0": [list(dict.fromkeys(nics[:half])), []], "cpu:1": [list(dict.fromkeys(nics[half:])), []]})
json.dump(t, open(sys.argv[3], "w"))
PY
}
variant() { # name -> sets V_DEVS (device_name list) V_GPUNICS (8 entries) V_EXTRA (space-separated K=V)
    local spec f
    spec=$(tr ';' '\n' <<<"$MC_VARIANTS" | awk -F'|' -v n="$1" '$1 == n')
    [[ -n "$spec" ]] || { say "unknown variant $1"; return 1; }
    IFS='|' read -r _ f V_GPUNICS V_EXTRA <<<"$spec"
    local all; all=$(IFS=,; echo "${NIC[*]}")
    [[ $f == all ]] && V_DEVS=$all || V_DEVS=$f
    if [[ $V_GPUNICS == rail ]]; then V_GPUNICS=$all
    else V_GPUNICS=$(printf "$V_GPUNICS,%.0s" $(seq 1 "$N") | sed 's/,$//'); fi
    V_EXTRA=${V_EXTRA//,/ }
}
mcenv() { # gpu topo -> prints env assignments for one endpoint
    echo "HIP_VISIBLE_DEVICES=$1 MC_GID_INDEX=$GIDX MC_DISABLE_HIP=1 MC_DISABLE_HIP_TRANSPORT=1 MC_MAX_MR_SIZE=1073741824"
    echo "MC_RDMA_NOTIFY_ENABLED=0 ${2:+MC_CUSTOM_TOPO_JSON=$2} $MC_EXTRA"
    case $MR_MODE in
        gem) echo "INFERA_AMD_GEM_ALLOCATOR=$GEM_SO LD_PRELOAD=$GEM_SO MOONCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0" ;;
        dmabuf) echo "MOONCAKE_DISABLE_HIP_DMABUF=0" ;;
    esac
}
mc_targets() { # variant b_ip   (on B): one target process per B GPU, each with its own GPU-memory buffer
    local v=$1 ip=$2 j t
    variant "$v" || return 1
    for j in $B_GPUS; do
        t=$OUT/mc/topo-$v-B-g$j.json; topo "$j" "$V_GPUNICS" "$t"
        # shellcheck disable=SC2046
        timeout "$MC_TGT_T" env -u MC_ENABLE_DEST_DEVICE_AFFINITY -u MC_ENABLE_HCA_PEER_AFFINITY $(mcenv "$j" "$t") $V_EXTRA \
            python3 "$BIN/xnode_mc.py" target --tag "$v-b$j" --rdv "$OUT/rdv" --stop "stop-$v" \
            --ip "$ip" --port $((MC_PORT0 + j)) --devices "$V_DEVS" --mem gpu --timeout "$MC_TGT_T" \
            > "$OUT/mc/$v-b$j.target.log" 2>&1 &
    done
    wait
}
mc_init() { # variant a_ip   (on A): GPU $A_GPU writes into each B GPU in turn, one fresh process per target
    local v=$1 ip=$2 j t
    variant "$v" || return 1
    t=$OUT/mc/topo-$v-A-g$A_GPU.json; topo "$A_GPU" "$V_GPUNICS" "$t"
    local hung=0 rc
    for j in $B_GPUS; do
        # Two hung transfers in a row (killed by timeout) = this layout does not connect; do not spend 8 x MC_INIT_T on it.
        if ((hung >= 2)); then echo "skipped: two earlier targets of $v hung" > "$OUT/mc/$v-b$j.init.log"; continue; fi
        # shellcheck disable=SC2046
        timeout "$MC_INIT_T" env -u MC_ENABLE_DEST_DEVICE_AFFINITY -u MC_ENABLE_HCA_PEER_AFFINITY $(mcenv "$A_GPU" "$t") $V_EXTRA \
            python3 "$BIN/xnode_mc.py" init --tag "$v-b$j" --rdv "$OUT/rdv" \
            --ip "$ip" --port $((MC_PORT0 + 50 + j)) --devices "$V_DEVS" --mem gpu --seconds "$MC_SECONDS" \
            --out "$OUT/mc/res-$v-b$j.json" > "$OUT/mc/$v-b$j.init.log" 2>&1
        rc=$?; echo "rc=$rc" >> "$OUT/mc/$v-b$j.init.log"
        if ((rc == 124)); then hung=$((hung + 1)); else hung=0; fi
        say "mooncake $v A:gpu$A_GPU -> B:gpu$j: $(cat "$OUT/mc/res-$v-b$j.json" 2>/dev/null | cut -c1-300)"
    done
    touch "$OUT/rdv/stop-$v"
}
# Fallback NIC matrix through Mooncake (host-DRAM buffers, one device on each end) when no ib_write_bw exists.
mcmat_targets() { # round b_ip
    local r=$1 ip=$2 i j
    for ((i = 0; i < N; i++)); do
        j=$(((i + r) % N))
        # shellcheck disable=SC2046
        timeout "$MC_INIT_T" env -u MC_ENABLE_DEST_DEVICE_AFFINITY -u MC_ENABLE_HCA_PEER_AFFINITY $(MR_MODE=none mcenv 0 "") \
            python3 "$BIN/xnode_mc.py" target --tag "mat-r$r-i$i-j$j" --rdv "$OUT/rdv" --stop "stop-mat-r$r" \
            --ip "$ip" --port $((MC_PORT0 + 100 + i)) --devices "${NIC[j]}" --mem cpu --timeout "$MC_INIT_T" \
            > "$OUT/mc/mat-r$r-i$i-j$j.target.log" 2>&1 &
    done
    wait
}
mcmat_init() { # round a_ip
    local r=$1 ip=$2 i j
    for ((i = 0; i < N; i++)); do
        j=$(((i + r) % N))
        # shellcheck disable=SC2046
        timeout $((MC_INIT_T - 20)) env -u MC_ENABLE_DEST_DEVICE_AFFINITY -u MC_ENABLE_HCA_PEER_AFFINITY $(MR_MODE=none mcenv 0 "") \
            python3 "$BIN/xnode_mc.py" init --tag "mat-r$r-i$i-j$j" --rdv "$OUT/rdv" \
            --ip "$ip" --port $((MC_PORT0 + 150 + i)) --devices "${NIC[i]}" --mem cpu --seconds "$MC_SECONDS" \
            --out "$OUT/mc/res-mat-r$r-i$i-j$j.json" > "$OUT/mc/mat-r$r-i$i-j$j.init.log" 2>&1 &
    done
    wait
    touch "$OUT/rdv/stop-mat-r$r"
}

cmd=${1:-}; shift || true
case $cmd in
    prep) prep "$@" ;;
    nicinfo) nicinfo "$@" ;;
    tools) tools ;;
    ping) pingmx "$@" ;;
    ibbw-server) ibbw_server "$@" ;;
    ibbw-client) ibbw_client "$@" ;;
    mc-targets) mc_targets "$@" ;;
    mc-init) mc_init "$@" ;;
    mcmat-targets) mcmat_targets "$@" ;;
    mcmat-init) mcmat_init "$@" ;;
    *) echo "usage: XN_OUT=<dir> $0 prep|nicinfo|tools|ping|ibbw-server|ibbw-client|mc-targets|mc-init|mcmat-targets|mcmat-init ..." >&2; exit 2 ;;
esac
