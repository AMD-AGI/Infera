#!/usr/bin/env bash
#SBATCH -J lyl-dsv41-xnode
#SBATCH -p amd-spur-v2
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --gres gpu:8
#SBATCH --exclusive
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w-up/logs/job-%j.out
# P8D8 milestone M0: does cross-node RDMA work between two crusoe nodes, and which ionic pairs connect? Our single-node
# pipeline only ever used one loopback NIC (ionic_i reaches ionic_i on loopback). Steps, all through
# `srun -N1 -w <node> --overlap` (no ssh):
#   (a) per node: ionic devices, state, rate, GID[1], netdev IPs, routes, GPU/NIC PCI+NUMA -> info-<node>.txt, nics-<node>.tsv
#   (b) NxN rail matrix A ionic_i -> B ionic_j: ping of the B GID address from each A netdev, then ib_write_bw (RoCE v2,
#       GID index 1; in the image or on the host, whichever has it; else the same matrix through Mooncake with host-DRAM
#       buffers), plus the diagonal again with --tclass 104 (InferenceX's MI355X fabric setting)
#   (c) Mooncake TransferEngine GPU -> GPU writes, A GPU0 -> B GPU0..7, with the kit's env (GEM allocator, MC_GID_INDEX=1,
#       MC_IB_TIMEOUT=18) and the kit's per-process topology json (leg.sh), for three NIC layouts (MC_VARIANTS):
#       rail = per-GPU NIC both sides; rail-destaff = same + MC_ENABLE_DEST_DEVICE_AFFINITY=1; nic0 = everything on ionic_0
#   (d) logs/xnode-<job>/summary.txt and one "XNODE ..." line in logs/summary.log
# Containers: one non-privileged container per node (lyl-dsv41-xnode-<job>, --rm, bounded `sleep`), removed by name on
# both nodes at exit. Nothing else on the nodes is touched (no node_prime, no docker stop of other containers).
# Submit from the login node (2 nodes: agentx QOS allows it, GrpNodeLimit may keep it pending):
#   cd /shared_nfs/liyingli/vllm-pd-dpsk/w-up && sbatch -A amd-agentx -q amd-agentx-qos -t 01:00:00 \
#       -x "$(paste -sd, exclude_nodes.txt)" scripts/xnode_rdma.sbatch
# Knobs (--export=ALL,K=V): XN_VARIANTS, XN_B_GPUS, XN_A_GPU, XN_IB_SIZE, XN_IB_DUR, XN_IB_TC, XN_MR_MODE (gem|dmabuf),
# XN_NICS (default: the ionic_* devices ACTIVE on both nodes), XN_FORCE_MCMAT=1 (Mooncake DRAM matrix even with perftest).
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
cd "$W" || exit 0
source scripts/env.sh
set -uo pipefail
JOB=${SLURM_JOB_ID:?run under sbatch}
OUT=$W/logs/xnode-$JOB
BIN=$OUT/bin
CTRN=lyl-dsv41-xnode-$JOB
T0=$SECONDS
BUDGET=${XN_BUDGET:-3300}          # seconds of work before the summary (1 h job)
left() { echo $((BUDGET - (SECONDS - T0))); }
log() { echo "== $(ts) $*" | tee -a "$OUT/run.log"; }
mkdir -p "$OUT"/{bin,ib,mc,rdv,ping} && chmod 777 "$OUT" "$OUT"/{ib,mc,rdv,ping}
# Frozen copies: editing scripts/ while this job runs cannot break it.
cp scripts/xnode_lib.sh scripts/xnode_mc.py "$BIN/" || { echo "cannot copy helpers"; exit 0; }
export XN_OUT=$OUT

on() { # node timeout_s cmd... : one task on one node of this job, alongside other steps
    local n=$1 t=$2; shift 2
    timeout -k 15 "$t" srun -N1 -n1 -w "$n" --overlap "$@"
}
ctr() { # node timeout_s lib-args... : run a lib subcommand inside that node's test container
    local n=$1 t=$2; shift 2
    on "$n" "$t" docker exec -e XN_NODE="$n" "$CTRN" timeout "$((t - 5))" bash "$BIN/xnode_lib.sh" "$@"
}
host() { local n=$1 t=$2; shift 2; on "$n" "$t" env XN_NODE="$n" bash "$BIN/xnode_lib.sh" "$@"; }

A=${SLURMD_NODENAME:-$(hostname -s)}
mapfile -t NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST:-}" 2>/dev/null)
((${#NODES[@]} == 2)) || mapfile -t NODES < <(timeout 120 srun -N2 --ntasks-per-node=1 --overlap hostname -s 2>/dev/null | sort -u)
B=""; for n in "${NODES[@]}"; do [[ "$n" != "$A" ]] && B=$n; done
finish() { # one line for logs/summary.log; the report itself is summary.txt
    local msg=$1
    echo "$(ts) XNODE job $JOB ${A:-?}->${B:-?}: $msg (logs/xnode-$JOB/summary.txt)" >> "$W/logs/summary.log"
    log "XNODE $msg"
}
cleanup() {
    trap - EXIT TERM INT
    timeout 60 docker rm -f "$CTRN" > /dev/null 2>&1
    [[ -n "$B" ]] && timeout -k 10 90 srun -N1 -n1 -w "$B" --overlap docker rm -f "$CTRN" > /dev/null 2>&1
    log "containers removed (rc on B: $?)"
}
trap cleanup EXIT
trap 'log "signal: cleaning up"; exit 1' TERM INT

log "job $JOB (${SLURM_JOB_ACCOUNT:-?}/${SLURM_JOB_QOS:-?}) nodes ${NODES[*]:-?}: A=$A (initiator / prefill side) B=${B:-?} (target / decode side)"
if [[ -z "$B" ]]; then finish "FAILED: could not name the second node (nodelist ${SLURM_JOB_NODELIST:-?})"; exit 0; fi
pb=$(on "$B" 90 hostname -s 2>&1 | tail -1)
[[ "$pb" == "${B%%.*}"* ]] || { finish "FAILED: srun --overlap -w $B did not run there (got '$pb')"; exit 0; }
ipof() { on "$1" 60 bash -c "ip -o -4 route get 8.8.8.8 | awk '{for (i = 1; i < NF; i++) if (\$i == \"src\") print \$(i + 1)}'" 2>/dev/null | tail -1; }
IPA=$(ipof "$A"); IPB=$(ipof "$B")
log "mgmt IPs: A $IPA, B $IPB"
[[ -n "$IPA" && -n "$IPB" ]] || { finish "FAILED: no mgmt IP (A '$IPA', B '$IPB')"; exit 0; }

# Default ionic list is filled in after the inventory; the rest is fixed here. Mooncake variants: name|device_name list
# (all = every NIC)|per-GPU NIC map (rail = position k -> NIC k, or one NIC for every GPU)|extra env (comma-separated).
cat > "$OUT/cfg.sh" <<EOF
JOB=$JOB
W="$W"
IMAGE="$IMAGE"
IMAGE_TAR="$IMAGE_TAR"
CTRN="$CTRN"
BIN="$BIN"
GIDX=${XN_GIDX:-1}
CTR_END=$(($(date +%s) + BUDGET + 240))
IB_SIZE=${XN_IB_SIZE:-1048576}
IB_DUR=${XN_IB_DUR:-3}
IB_TC=${XN_IB_TC:-104}
IB_PORT0=18600
MC_PORT0=17100
MR_MODE=${XN_MR_MODE:-gem}
GEM_SO=/usr/local/lib/libhip_gem_alloc.so
MC_EXTRA="${XN_MC_EXTRA:-MC_IB_TIMEOUT=18}"
MC_VARIANTS="${XN_VARIANTS:-rail|all|rail|;rail-destaff|all|rail|MC_ENABLE_DEST_DEVICE_AFFINITY=1;nic0|ionic_0|ionic_0|}"
A_GPU=${XN_A_GPU:-0}
B_GPUS="${XN_B_GPUS:-0 1 2 3 4 5 6 7}"
MC_SECONDS=${XN_MC_SECONDS:-3}
MC_TGT_T=1200
MC_INIT_T=120
EOF
chmod 644 "$OUT/cfg.sh"

# (a) inventory + image + container on both nodes in parallel (docker load of the image tar can take ~20 min)
log "(a) prep on both nodes"
host "$A" 2700 prep "$A" > "$OUT/prep-$A.log" 2>&1 &
host "$B" 2700 prep "$B" > "$OUT/prep-$B.log" 2>&1 &
wait
for n in "$A" "$B"; do
    ls "$OUT/rdv" | grep -qx "prep-$n.ok" || { finish "FAILED: prep on $n ($(tail -2 "$OUT/prep-$n.log" | tr '\n' ' ' | cut -c1-200))"; exit 0; }
done
if [[ -n "${XN_NICS:-}" ]]; then NICS=${XN_NICS//,/ }
else
    act() { awk -F'\t' '$1 ~ /^ionic_/ && $2 == "ACTIVE" {print $1}' "$OUT/nics-$1.tsv" | sort -V; }
    NICS=$(comm -12 <(act "$A" | sort) <(act "$B" | sort) | sort -V | paste -sd' ' -)
fi
echo "NICS=\"$NICS\"" >> "$OUT/cfg.sh"
read -r -a NIC <<<"$NICS"; N=${#NIC[@]}
log "NICs active on both nodes ($N): $NICS; prep took $((SECONDS - T0)) s"
((N > 0)) || { finish "FAILED: no ionic device ACTIVE on both nodes"; exit 0; }
for n in "$A" "$B"; do log "$n: $(grep -E '^(ib_write_bw|host_ib_write_bw|mooncake_version|mc_knows_MC_ENABLE_DEST|gem_so|torch_gpus)=' "$OUT/tools-$n.txt" | paste -sd' ' -)"; done

# (b0) ping matrix (L3 reachability of every B rail address from every A rail netdev)
log "(b0) ping matrix"
host "$A" 500 ping "$A" "$B" >> "$OUT/run.log" 2>&1

# (b) ib_write_bw matrix: image first, else host, else Mooncake DRAM matrix
kv() { grep -E "^$2=" "$OUT/tools-$1.txt" | cut -d= -f2-; }
IBMODE=none
if [[ $(kv "$A" ib_write_bw) == /* && $(kv "$B" ib_write_bw) == /* ]]; then IBMODE=ctr
elif [[ $(kv "$A" host_ib_write_bw) == /* && $(kv "$B" host_ib_write_bw) == /* ]]; then IBMODE=host; fi
log "(b) NIC matrix with ${IBMODE/none/Mooncake DRAM (no ib_write_bw on either side)}"
if [[ $IBMODE != none ]]; then
    tcok=$(kv "$A" "$([[ $IBMODE == ctr ]] && echo ib_tclass || echo host_ib_tclass)")
    last=$((N - 1)); [[ ${tcok:-0} != 0 ]] && last=$N    # round N = diagonal with --tclass
    for ((r = 0; r <= last; r++)); do
        (( $(left) > 600 )) || { log "time budget: stopping the matrix at round $r"; break; }
        if [[ $IBMODE == ctr ]]; then
            ctr "$B" 150 ibbw-server "$r" >> "$OUT/run.log" 2>&1 & sp=$!
            ctr "$A" 150 ibbw-client "$r" "$IPB" >> "$OUT/run.log" 2>&1
        else
            host "$B" 150 ibbw-server "$r" >> "$OUT/run.log" 2>&1 & sp=$!
            host "$A" 150 ibbw-client "$r" "$IPB" >> "$OUT/run.log" 2>&1
        fi
        wait "$sp"
        line=""; for ((i = 0; i < N; i++)); do j=$(((i + r) % N)); line+=" $i>$j:$(cat "$OUT/ib/r$r-i$i-j$j.rc" 2>/dev/null || echo x)"; done
        log "  round $r rc$line"
    done
fi
if [[ $IBMODE == none || ${XN_FORCE_MCMAT:-0} == 1 ]]; then
    for ((r = 0; r < N; r++)); do
        (( $(left) > 900 )) || { log "time budget: stopping the Mooncake matrix at round $r"; break; }
        ctr "$B" 200 mcmat-targets "$r" "$IPB" >> "$OUT/run.log" 2>&1 & sp=$!
        ctr "$A" 200 mcmat-init "$r" "$IPA" >> "$OUT/run.log" 2>&1
        touch "$OUT/rdv/stop-mat-r$r"; wait "$sp"
        log "  mooncake matrix round $r done"
    done
fi

# (c) Mooncake GPU -> GPU, one variant at a time (targets on all B GPUs, then A GPU0 writes into each in turn)
IFS=';' read -r -a VS <<<"$(grep '^MC_VARIANTS=' "$OUT/cfg.sh" | cut -d'"' -f2)"
for vs in "${VS[@]}"; do
    v=${vs%%|*}; [[ -n "$v" ]] || continue
    (( $(left) > 420 )) || { log "time budget: skipping Mooncake variant $v"; continue; }
    log "(c) Mooncake GPU->GPU variant $v ($vs)"
    ctr "$B" 1300 mc-targets "$v" "$IPB" >> "$OUT/run.log" 2>&1 & sp=$!
    ctr "$A" $((120 * 8 + 120)) mc-init "$v" "$IPA" >> "$OUT/run.log" 2>&1
    touch "$OUT/rdv/stop-$v"
    wait "$sp"
done

# (d) report
cp "$OUT/cfg.sh" "$OUT/cfg.txt" 2>/dev/null
verdict=$(timeout 120 python3 "$BIN/xnode_mc.py" summary "$OUT" "$A" "$B" 2>> "$OUT/run.log" | tail -1)
finish "${verdict:-summary failed} in $((SECONDS - T0)) s"
exit 0
