#!/usr/bin/env bash
# pipeline_xn.sh (12-10, P8D8 milestone M1) = pipeline_cr.sh for a TWO-node deployment: prefill leg (P_GPUS on node A,
# with etcd, UMBP and the router) + decode leg (D_GPUS on node B), KV over cross-node Mooncake RDMA. Started by
# scripts/queue_loop.sh (QL_PIPELINE=pipeline_xn.sh) inside run_queue_xn.sbatch, which exports
#   XN_NODE_A XN_NODE_B XN_IP_A XN_IP_B (A = this node), PREFILL_GPUS (on A, default 0,1), DECODE_GPUS (on B, 0..7).
# Same run as pipeline_cr.sh (ARM, CONC, GATE, PROFILE_AT, STEPLOG, STOP_AFTER_SMOKE, STOP_AFTER_GATE, AX_RETRY_S, ... keep
# their meaning; one AgentX point, the same in-job analysis and pack); pipeline_cr.sh itself is unchanged. Differences:
#   * wrapper scripts/cluster_xn.sh (per-GPU rail NIC map on both legs + MC_ENABLE_DEST_DEVICE_AFFINITY=1 + MC_IB_TC;
#     the kit reaches node B through scripts/xn_on.sh = srun --overlap). Frozen copies of xn_on.sh / xn_node.sh /
#     cluster_xn.sh / xnode_lib.sh / xnode_mc.py go to $LOG_DIR/bin at start, so editing scripts/ never touches a run.
#   * the arm's IMAGE is loaded on BOTH nodes (one image for the whole deployment: P and D must agree on vLLM / Mooncake).
#   * XN_PREFLIGHT (1): before bring-up, a Mooncake GPU->GPU write test with the deployment's own image and NIC settings
#     (scripts/xnode_lib.sh, the M0 harness): A GPU<first P GPU> writes 1 GiB into every D GPU on B, byte-verified.
#     Variant "tc" = rail map + DEST_DEVICE_AFFINITY + MC_IB_TC=$XN_MC_TC; if it is not 8/8, variant "notc" (no traffic
#     class); notc 8/8 -> the run continues with XN_MC_TC= (said in summary.log); neither -> "XN INFRA FAIL", no bring-up.
#   * XN_EXPERT_PERM (auto): the amd_kernels expert_perm the arm may use (S49 static placement). auto = the first
#     *S49*.npz / expert_plan* file found in the image (xn_node.sh s49; report in analysis/s49-probe.txt); a value = used
#     verbatim (a path inside the container); XN_S49_FILE=<host file> mounts it at the same path and uses it. Written
#     into arm.sh so both legs (leg.sh sources arm.sh on its own node) build the same flags.
#   * free VRAM / listening-port checks per node; ionic counters, host telemetry, container logs and the decode hang
#     watch on node B too (files *-B.txt / docker-ctr-B.log; hang-dumps-decode written from B into the shared LOG_DIR).
#   * smoke verdict: the kit's smoke.sh insists on "decode runs DP2"; here the decode check is replaced by "decode runs
#     DP<n D GPUs> with fp8_e4m3 KV" (read off decode.log), plus a CROSS-NODE RDMA check over the smoke: A's ionic tx and
#     B's ionic rx bytes both moved (>= XN_RDMA_MIN_MB, 10), on the same rails, and B logged no RDMA error counters
#     moving; and both legs' logs show Mooncake RDMA only (no TCP), Found 8 HCAs.
#   * per-leg tables: GPUs / node / IP / service port / fixed internal ports (kit leg.sh: DP RPC 29610+2*LEG, DP master
#     29511+2*LEG, VLLM_PORT 40000+2000*LEG, Mooncake bootstrap 28390+LEG; LEG 0 = prefill, 1 = decode).
#   * XN_WIN ("1200 2400"): window_metrics.py's window (s into the scored window); a short DURATION run sets e.g. "300 1200".
# Markers in summary.log for queue entries: "XN INFRA FAIL" (preflight / cross-node RDMA / prefill side: the next entries
# would fail the same way), "XN GATE PASSED" (smoke + accuracy + kv-aware passed).
set -uo pipefail
source "$(dirname "$0")/env.sh"
: "${ARM:?ARM=arms/<name>.sh}"
[[ "$ARM" == /* ]] || ARM=$W/$ARM
: "${XN_NODE_A:?run inside run_queue_xn.sbatch}" "${XN_NODE_B:?}" "${XN_IP_A:?}" "${XN_IP_B:?}"
[[ "$XN_NODE_A" == "$(hostname -s)" ]] || { echo "pipeline_xn.sh must run on XN_NODE_A ($XN_NODE_A), not $(hostname -s)" >&2; exit 1; }
CONC=${CONC:-512} GATE=${GATE:-1} PROFILE_AT=${PROFILE_AT:-3000}
UMBP_POOL=${UMBP_POOL:-vmm} UMBP_VMM_NUMA=${UMBP_VMM_NUMA:-interleave} THP_OFF=${THP_OFF:-1} HOSTALLOC_LOG=${HOSTALLOC_LOG:-1}
UVA_VMM=${UVA_VMM:-1} UVA_VMM_MIN_BYTES=${UVA_VMM_MIN_BYTES:-1048576}
SHEXP_PROBE=${SHEXP_PROBE:-0} STOP_AFTER_SMOKE=${STOP_AFTER_SMOKE:-0} AUX_PRIO=${AUX_PRIO:-0} PROFILE_SMOKE=${PROFILE_SMOKE:-0}
DP_NEVER_PAUSE=${DP_NEVER_PAUSE:-1}
XN_PREFLIGHT=${XN_PREFLIGHT:-1} XN_MC_TC=${XN_MC_TC-104} XN_EXPERT_PERM=${XN_EXPERT_PERM-auto} XN_RDMA_MIN_MB=${XN_RDMA_MIN_MB:-10}
read -r XN_WIN_A XN_WIN_B <<<"${XN_WIN:-1200 2400}"
arm_name=$(basename "$ARM" .sh)
RUN=${RUN:-xn-c$CONC-$arm_name-$(date -u +%m%dT%H%M)}
export LOG_DIR=$W/logs/$RUN
mkdir -p "$LOG_DIR"/{steplog-p,steplog-d,trace-p,trace-d,analysis,bin} && chmod -R 777 "$LOG_DIR"
say() { echo "$(ts) $RUN: $*" | tee -a "$W/logs/summary.log"; }
A=$XN_NODE_A B=$XN_NODE_B
export PREFILL_GPUS=${PREFILL_GPUS:-0,1} DECODE_GPUS=${DECODE_GPUS:-0,1,2,3,4,5,6,7}
export ETCD_PORT=${ETCD_PORT:-22379} ROUTER_PORT=${ROUTER_PORT:-28700} PREFILL_PORT=${PREFILL_PORT:-31300} DECODE_PORT=${DECODE_PORT:-31301}
ngpu() { echo $(( $(tr -cd , <<<"$1" | wc -c) + 1 )); }
NP=$(ngpu "$PREFILL_GPUS") ND=$(ngpu "$DECODE_GPUS")
# Per-leg table (the kit's fixed internal ports for LEG 0 / 1, PORT_SHIFT 0).
declare -A L_NODE=([prefill]=$A [decode]=$B) L_IP=([prefill]=$XN_IP_A [decode]=$XN_IP_B) L_GPUS=([prefill]=$PREFILL_GPUS [decode]=$DECODE_GPUS)
declare -A L_PORT=([prefill]=$PREFILL_PORT [decode]=$DECODE_PORT)
declare -A L_PORTS=([prefill]="$ETCD_PORT $((ETCD_PORT + 1)) $ROUTER_PORT $PREFILL_PORT 29511 29610 28390 40000"
                    [decode]="$DECODE_PORT 29513 29612 28391 42000")
# Frozen helpers.
BIN=$LOG_DIR/bin
cp "$W/scripts/xn_on.sh" "$W/scripts/xn_node.sh" "$W/scripts/cluster_xn.sh" "$W/scripts/xnode_lib.sh" "$W/scripts/xnode_mc.py" "$BIN/" \
    || { echo "cannot copy the xn helpers" >&2; exit 1; }
export XN_BIN=$BIN XN_NODE_A XN_NODE_B XN_IP_A XN_IP_B
onB() { XN_ON_TIMEOUT=${XN_T:-5400} bash "$BIN/xn_on.sh" "$B" "$*"; }          # one command string on node B (srun --overlap)
nodeB() { XN_ON_TIMEOUT=${XN_T:-5400} bash "$BIN/xn_on.sh" "$B" "bash $BIN/xn_node.sh $*"; }
nodeA() { bash "$BIN/xn_node.sh" "$@"; }

# ---- arm, image, S49 --------------------------------------------------------------------------------------------
# The arm decides the image (k60 family: 8a13616); read it in a throw-away subshell first, so S49 can be looked up in
# that image before the arm is sourced for real (the arm turns XN_EXPERT_PERM into the decode --kernel-config).
# shellcheck disable=SC1090
IMG_PROBE=$( (source "$ARM" > /dev/null 2>&1; echo "$IMAGE|${IMAGE_TAR_X:-}|${SP:-/usr/local/lib/python3.12/dist-packages}") )
IFS='|' read -r XIMAGE XTAR XSP <<<"$IMG_PROBE"
[[ -n "$XTAR" ]] || XTAR=/shared_nfs/liyingli/images/${XIMAGE//[:\/]/_}.tar
nodeA imgload "$XIMAGE" "$XTAR" > "$LOG_DIR/imgload-A.txt" 2>&1 &
XN_T=2700 nodeB imgload "$XIMAGE" "$XTAR" > "$LOG_DIR/imgload-B.txt" 2>&1
wait
il_a=$(tail -1 "$LOG_DIR/imgload-A.txt"); il_b=$(tail -1 "$LOG_DIR/imgload-B.txt")
[[ "$il_a $il_b" == "XN_IMAGE ok XN_IMAGE ok" ]] || { say "NOT STARTED: image $XIMAGE not on both nodes (A: $il_a, B: $il_b; tar $XTAR)"; exit 1; }
XN_S49_MOUNT=""
case $XN_EXPERT_PERM in
    auto)
        if [[ -n "${XN_S49_FILE:-}" && -s "$XN_S49_FILE" ]]; then XN_EXPERT_PERM=$XN_S49_FILE; XN_S49_MOUNT="$XN_S49_FILE:$XN_S49_FILE:ro"
        else XN_EXPERT_PERM=$(nodeA s49 "$XIMAGE" "$XSP" "$LOG_DIR/analysis/s49-probe.txt" | tail -1 | sed 's/^XN_S49 *//'); fi ;;
    none) XN_EXPERT_PERM="" ;;
esac
export XN_EXPERT_PERM
say "S49 expert placement for the decode arm: '${XN_EXPERT_PERM:-<none found: stock placement>}' (probe: analysis/s49-probe.txt)"

# shellcheck disable=SC1090
source "$ARM"
[[ "$IMAGE" == "$XIMAGE" ]] || { say "NOT STARTED: the arm's IMAGE changed between the probe and the real source ($XIMAGE -> $IMAGE)"; exit 1; }
[[ -n "$XN_S49_MOUNT" ]] && EXTRA_MOUNTS="${EXTRA_MOUNTS:+$EXTRA_MOUNTS }$XN_S49_MOUNT"
{
    echo "# pipeline_xn: S49 expert placement resolved on $A (both legs source this file on their own node)"
    echo "XN_EXPERT_PERM='$XN_EXPERT_PERM'"
    echo "# arm $ARM"
    cat "$ARM"
    echo
    echo "# pipeline11 diagnostics"
    ((SHEXP_PROBE)) && echo "P_ENV_X+=(SHEXP_PROBE=1)"
    ((AUX_PRIO)) && echo "P_ENV_X+=(AUX_STREAM_PRIORITY=1)"
    ((DP_NEVER_PAUSE)) && echo "P_ENV_X+=(VLLM_DP_NEVER_PAUSE=1) D_ENV_X+=(VLLM_DP_NEVER_PAUSE=1)"
    ((UVA_VMM)) && echo "P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=$UVA_VMM_MIN_BYTES) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=$UVA_VMM_MIN_BYTES)"
    ((HOSTALLOC_LOG)) && echo "P_ENV_X+=(LD_PRELOAD=/usr/local/lib/libhip_gem_alloc.so:$LOG_DIR/hostalloc_log.so HOSTALLOC_LOG_DIR=$LOG_DIR/hostalloc) D_ENV_X+=(LD_PRELOAD=/usr/local/lib/libhip_gem_alloc.so:$LOG_DIR/hostalloc_log.so HOSTALLOC_LOG_DIR=$LOG_DIR/hostalloc)"
    [[ -n "${D_DIAG_ENV:-}" ]] && echo "D_ENV_X+=($D_DIAG_ENV)"
    [[ -n "${P_DIAG_ENV:-}" ]] && echo "P_ENV_X+=($P_DIAG_ENV)"
    ((${STEPLOG:-1})) && echo "P_ENV_X+=(VPD_STEPLOG_DIR=$LOG_DIR/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=$LOG_DIR/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)"
    if ((PROFILE_AT > 0)); then
        echo "P_ARGS_X+=(--profiler-config '{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$LOG_DIR/trace-p\",\"torch_profiler_with_stack\":false}')"
        echo "D_ARGS_X+=(--profiler-config '{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$LOG_DIR/trace-d\",\"torch_profiler_with_stack\":false}')"
    fi
} > "$LOG_DIR/arm.sh"
export ARM_FILE=$LOG_DIR/arm.sh
SP=${SP:-/usr/local/lib/python3.12/dist-packages}
mounts=""
((${STEPLOG:-1})) && mounts+=" $W/instr/vpd_steplog.py:$SP/vpd_steplog.py:ro $W/instr/vpd_steplog.pth:$SP/vpd_steplog.pth:ro"
((THP_OFF)) && mounts+=" $W/instr/thp_off.py:$SP/thp_off.py:ro $W/instr/thp_off.pth:$SP/thp_off.pth:ro"
((UVA_VMM)) && mounts+=" $W/instr/uva_vmm.py:$SP/uva_vmm.py:ro $W/instr/uva_vmm.pth:$SP/uva_vmm.pth:ro"
((SHEXP_PROBE)) && mounts+=" $W/instr/shexp_probe.py:$SP/shexp_probe.py:ro $W/instr/shexp_probe.pth:$SP/shexp_probe.pth:ro"
((AUX_PRIO)) && mounts+=" $W/instr/aux_prio.py:$SP/aux_prio.py:ro $W/instr/aux_prio.pth:$SP/aux_prio.pth:ro"
((DP_NEVER_PAUSE)) && mounts+=" $W/instr/dp_never_pause.py:$SP/dp_never_pause.py:ro $W/instr/dp_never_pause.pth:$SP/dp_never_pause.pth:ro"
for _m in ${EXTRA_INSTR:-}; do mounts+=" $W/instr/$_m.py:$SP/$_m.py:ro $W/instr/$_m.pth:$SP/$_m.pth:ro"; done
for _x in ${EXTRA_MOUNTS:-}; do mounts+=" $_x"; done
if [[ -n "${ROUTER_CAP:-}" ]]; then
    [[ -x $W/${ROUTER_BIN_DIR:-router_bin}/infera-router && -r $W/${ROUTER_BIN_DIR:-router_bin}/router_extra_args_$ROUTER_CAP ]] || { echo "ROUTER_CAP=$ROUTER_CAP: router_bin incomplete" >&2; exit 1; }
    mounts+=" $W/${ROUTER_BIN_DIR:-router_bin}/infera-router:/opt/vpd/infera-router:ro $W/${ROUTER_BIN_DIR:-router_bin}/infera-router-wrapper:/usr/local/bin/infera-router:ro"
    mounts+=" $W/${ROUTER_BIN_DIR:-router_bin}/router_extra_args_$ROUTER_CAP:/opt/vpd/router_extra_args:ro"
fi
[[ -n "$mounts" ]] && export CTR_MOUNT_EXTRA="${mounts# }"
export INFERA_IMAGE=$IMAGE MODEL_MOUNT MODEL TOKENIZER=$MODEL SERVED CTR INFERENCEX_DIR UMBP_DIR=/dev/shm/lyl-dsv41-umbp
export ROUTER_RUST_LOG=${ROUTER_RUST_LOG:-info,infera_router::render_probe=debug}
[[ -s $W/data/gsm8k_test.jsonl ]] && cp "$W/data/gsm8k_test.jsonl" "$LOG_DIR/gsm8k_test.jsonl" && export GSM8K_FILE=$LOG_DIR/gsm8k_test.jsonl
((${ROUTER_BACKLOG_SHIM:-1})) && cp "$W/instr/listen_backlog.so" "$LOG_DIR/listen_backlog.so" && export ROUTER_PRELOAD=$LOG_DIR/listen_backlog.so
case $UMBP_POOL in
    vmm) cp "${UMBP_VMM_SO:-$W/instr/umbp_vmm_pool.so}" "$LOG_DIR/umbp_vmm_pool.so" && export UMBP_PRELOAD_EXTRA=$LOG_DIR/umbp_vmm_pool.so
         export UMBP_ENV_EXTRA="UMBP_VMM_NUMA=$UMBP_VMM_NUMA" ;;
    pinned) cp "$W/instr/umbp_pinned_pool.so" "$LOG_DIR/" && export UMBP_PRELOAD_EXTRA=$LOG_DIR/umbp_pinned_pool.so ;;
    register) ;;
    *) echo "UMBP_POOL must be vmm, pinned or register, got $UMBP_POOL" >&2; exit 1 ;;
esac
((HOSTALLOC_LOG)) && { mkdir -p "$LOG_DIR/hostalloc" && chmod 777 "$LOG_DIR/hostalloc" &&
    cp "${HOSTALLOC_SO:-$W/instr/hostalloc_log.so}" "$LOG_DIR/hostalloc_log.so" || exit 1
    export UMBP_PRELOAD_EXTRA="${UMBP_PRELOAD_EXTRA:+$UMBP_PRELOAD_EXTRA:}$LOG_DIR/hostalloc_log.so"
    export UMBP_ENV_EXTRA="${UMBP_ENV_EXTRA:+$UMBP_ENV_EXTRA }HOSTALLOC_LOG_DIR=$LOG_DIR/hostalloc"; }
export XN_MC_TC
wrap() { bash "$BIN/cluster_xn.sh" "$@"; }
nics() { nodeA ionic "$LOG_DIR/ionic-$1-A.txt"; nodeB ionic "$LOG_DIR/ionic-$1-B.txt" > /dev/null 2>&1; }
BG=()                                     # local srun / watcher pids of this run (killed at exit)
bgB() { XN_T=${XN_BG_TIMEOUT:-86400} nodeB "$@" > /dev/null 2>&1 & BG+=($!); }
# 12-11: stopping a run with `kill -TERM <this script's pid>` left its watchers alive (X/036, X/037: 2-4 processes on node A,
# a stall watch kept reporting): cleanup killed only BG, not the stall / profile / tcp watchers, the foreground step (kit
# AgentX client) nor the xn_on.sh -> timeout -> srun children of the bgB subshells. bash runs the EXIT trap at once on TERM
# (default disposition; a TERM trap would wait for the foreground command), so cleanup now first kills the whole process
# tree of this script: one snapshot of every descendant by parent pid (pgrep -P, recursively -- never pkill -f), TERM, then
# KILL whatever is still alive after 10 s; then the teardown as before, plus removing our containers on node A as
# queue_loop.sh does (node B: `xn_node.sh cleanup`). INT exits at the next command (no longer ignored after a step).
run_tree() { local c; for c in $(pgrep -P "$1" 2>/dev/null); do [[ $c == "$2" ]] || { echo "$c"; run_tree "$c" "$2"; }; done; }
kill_run_tree() {
    local pids p left i
    pids=$(run_tree $$ "$BASHPID"); pids=${pids//$'\n'/ }
    [[ -n "${pids// }" ]] || return 0
    echo "$(ts) cleanup: stopping this run's processes: $pids" >> "$LOG_DIR/cleanup.log"
    kill -TERM $pids 2>/dev/null
    for ((i = 0; i < 20; i++)); do
        left=""
        for p in $pids; do [[ $(ps -o stat= -p "$p" 2>/dev/null) == [^Z]* ]] && left+=" $p"; done
        [[ -z "$left" ]] && return 0
        sleep 0.5
    done
    echo "$(ts) cleanup: KILL$left" >> "$LOG_DIR/cleanup.log"
    kill -KILL $left 2>/dev/null
}
cleanup() {
    trap ':' TERM INT                     # a second TERM / INT does not cut the teardown short
    kill_run_tree
    docker logs "$CTR" > "$LOG_DIR/docker-ctr.log" 2>&1
    nodeB ctrlogs "$CTR" "$LOG_DIR/docker-ctr-B.log" > /dev/null 2>&1
    wrap down > "$LOG_DIR/down.log" 2>&1
    ((${#BG[@]})) && kill "${BG[@]}" 2>/dev/null
    nodeB killwatch "$LOG_DIR" > /dev/null 2>&1
    nodeB cleanup > /dev/null 2>&1
    docker ps -a --format '{{.Names}}' | grep -E '^lyl-dsv41' | xargs -r docker rm -f > /dev/null 2>&1
    rm -rf /dev/shm/lyl-dsv41-umbp
}
trap cleanup EXIT
trap 'exit 130' INT
IP=$XN_IP_A
RP=$ROUTER_PORT
cp "$LOG_DIR/arm.sh" "$LOG_DIR/analysis/arm.sh"

say "start (two nodes) job ${SLURM_JOB_ID:-?} arm $arm_name image $IMAGE: A=$A ($XN_IP_A) P GPUs $PREFILL_GPUS (DP$NP) | B=$B ($XN_IP_B) D GPUs $DECODE_GPUS (DP$ND); P_GMU=${PREFILL_GMU:-0.9} D_GMU=${DECODE_GMU:-0.9} D_PSI=${D_PSI:-11} SPEC_K=${SPEC_K:-5}, c$CONC GATE=$GATE PROFILE_AT=$PROFILE_AT MC_TC=${XN_MC_TC:-none}"
wrap down > "$LOG_DIR/down0.log" 2>&1
nodeB cleanup > /dev/null 2>&1

# ---- per-node checks: free VRAM of the leg's GPUs, ports ----------------------------------------------------------
for leg in prefill decode; do
    n=${L_NODE[$leg]} g=${L_GPUS[$leg]}
    if [[ $leg == prefill ]]; then free=$(nodeA gpufree "$IMAGE" "$g"); busy=$(nodeA ports ${L_PORTS[$leg]})
    else free=$(nodeB gpufree "$IMAGE" "$g" | tail -1); busy=$(nodeB ports ${L_PORTS[$leg]} | tail -1); fi
    say "$leg on $n: GPU free GiB ($g): ${free:-unknown}; ports already listening: ${busy:-none}"
    [[ $(wc -w <<<"${free:-}") == "$(ngpu "$g")" ]] || { say "NOT STARTED: could not read the free memory of the $leg GPUs on $n"; exit 1; }
    for x in $free; do (( x >= 250 )) || { say "NOT STARTED: a $leg GPU on $n has only $x GiB free"; exit 1; }; done
    [[ -z "$busy" ]] || { say "NOT STARTED: ports already listening on $n:$busy"; exit 1; }
done

# ---- cross-node Mooncake preflight with this image and these NIC settings ------------------------------------------
xn_preflight() {
    local OUT=$LOG_DIR/xnpf v ok m res sp
    mkdir -p "$OUT"/{mc,rdv,ib,ping} && chmod -R 777 "$OUT"
    local nics; nics=$(tr ',' ' ' <<<"${XN_NICS:-ionic_0,ionic_1,ionic_2,ionic_3,ionic_4,ionic_5,ionic_6,ionic_7}")
    cat > "$OUT/cfg.sh" <<EOF
JOB=${SLURM_JOB_ID:-0}
W="$W"
IMAGE="$IMAGE"
IMAGE_TAR="$XTAR"
CTRN="lyl-dsv41-xnpf-${SLURM_JOB_ID:-0}"
BIN="$BIN"
GIDX=${MC_GID_INDEX:-1}
CTR_END=$(($(date +%s) + 2400))
IB_SIZE=1048576
IB_DUR=3
IB_TC=${XN_MC_TC:-104}
IB_PORT0=18600
MC_PORT0=17100
MR_MODE=gem
GEM_SO=/usr/local/lib/libhip_gem_alloc.so
MC_EXTRA="MC_IB_TIMEOUT=18"
MC_VARIANTS="tc|all|rail|MC_ENABLE_DEST_DEVICE_AFFINITY=1${XN_MC_TC:+,MC_IB_TC=$XN_MC_TC};notc|all|rail|MC_ENABLE_DEST_DEVICE_AFFINITY=1"
A_GPU=${PREFILL_GPUS%%,*}
B_GPUS="$(tr ',' ' ' <<<"$DECODE_GPUS")"
MC_SECONDS=2
MC_TGT_T=900
MC_INIT_T=120
NICS="$nics"
EOF
    chmod 644 "$OUT/cfg.sh"
    local CTRN="lyl-dsv41-xnpf-${SLURM_JOB_ID:-0}"
    XN_OUT=$OUT XN_NODE=$A bash "$BIN/xnode_lib.sh" prep "$A" > "$OUT/prep-A.log" 2>&1 &
    onB "XN_OUT=$OUT XN_NODE=$B bash $BIN/xnode_lib.sh prep $B" > "$OUT/prep-B.log" 2>&1
    wait
    for n in "$A" "$B"; do
        ls "$OUT/rdv" | grep -qx "prep-$n.ok" || { XN_PF_RESULT="prep failed on $n: $(tail -2 "$OUT/prep-$n.log" 2>/dev/null | tr '\n' ' ' | cut -c1-200)"; return 1; }
    done
    XN_PF_RESULT=""
    for v in tc notc; do
        [[ $v == tc && -z "$XN_MC_TC" ]] && continue
        XN_T=1000 onB "docker exec $CTRN timeout 950 bash $BIN/xnode_lib.sh mc-targets $v $XN_IP_B" >> "$OUT/run.log" 2>&1 & sp=$!
        timeout 1150 docker exec "$CTRN" timeout 1140 bash "$BIN/xnode_lib.sh" mc-init "$v" "$XN_IP_A" >> "$OUT/run.log" 2>&1
        touch "$OUT/rdv/stop-$v"; wait "$sp"
        ok=0; m=0; res=""
        for j in $(tr ',' ' ' <<<"$DECODE_GPUS"); do
            m=$((m + 1))
            r=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("%s %s %s" % (d.get("gb_s"), d.get("verified"), ",".join(x[0] for x in d.get("tx_top") or [])))' "$OUT/mc/res-$v-b$j.json" 2>/dev/null)
            [[ "$r" == [0-9]*" True "* ]] && ok=$((ok + 1))
            res+=" g$j:${r:-none}"
        done
        XN_PF_RESULT+="$v $ok/$m [$res ]; "
        if ((ok == m && m > 0)); then XN_PF_VARIANT=$v; break; fi
    done
    timeout 60 docker rm -f "$CTRN" > /dev/null 2>&1
    onB "timeout 60 docker rm -f $CTRN" > /dev/null 2>&1
    [[ -n "${XN_PF_VARIANT:-}" ]]
}
nics up0
if ((XN_PREFLIGHT)); then
    t0=$SECONDS; XN_PF_VARIANT=""
    if ! xn_preflight; then
        say "XN INFRA FAIL: cross-node Mooncake preflight A gpu${PREFILL_GPUS%%,*} -> B gpus $DECODE_GPUS failed in $((SECONDS - t0)) s: ${XN_PF_RESULT:-?} (logs xnpf/)"
        exit 1
    fi
    if [[ $XN_PF_VARIANT == notc ]]; then
        say "preflight: MC_IB_TC=$XN_MC_TC did NOT pass, without it 8/8 -> continuing WITHOUT a traffic class"
        XN_MC_TC=""; export XN_MC_TC
    fi
    say "preflight ok in $((SECONDS - t0)) s (variant $XN_PF_VARIANT): ${XN_PF_RESULT}"
fi

# ---- host monitors on both nodes --------------------------------------------------------------------------------
(
    while :; do
        echo "$(ts) load=$(cut -d' ' -f1-3 /proc/loadavg) memavail_gb=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)" \
            "shm_used_gb=$(df -BG --output=used /dev/shm | tail -1 | tr -dc 0-9) containers_other=$(docker ps --format '{{.Names}}' | grep -vc '^lyl-dsv41')"
        sleep 300
    done
) > "$LOG_DIR/host-monitor.txt" 2>&1 &
BG+=($!)
bash "$W/scripts/host_telemetry.sh" "$LOG_DIR/host-telemetry.txt" 2 &
BG+=($!)
bgB telemetry "$LOG_DIR/host-telemetry-B.txt" 2

up_once() { if ((GATE)); then wrap up > "$LOG_DIR/up.log" 2>&1; else SPEC_MODE=golden wrap up > "$LOG_DIR/up.log" 2>&1; fi; }
kv() { for l in prefill decode; do echo -n "$l $(grep -aoE 'GPU KV cache size: [0-9,]+' "$LOG_DIR/$l.log" | grep -oE '[0-9,]+$' | sort -u | tr '\n' '/') "; done; }
infra_or_fail() { # which side broke an up: only "decode leg never became ready" is the decode arm's fault; anything else
    # (containers / etcd / UMBP / router / prefill on A, container on B) would break every later entry too
    if grep -aqE 'decode leg never became ready' "$LOG_DIR/up.log"; then echo "decode side"; else echo "XN INFRA FAIL: not the decode leg"; fi
}
t0=$SECONDS
up_once; rc=$?
if ((rc)) && [[ -n "${PREFILL_GMU:-}${DECODE_GMU:-}" ]]; then
    say "up FAILED after $((SECONDS - t0)) s: $(grep -aE 'ERROR|died|never|out of memory|OutOfMemory' "$LOG_DIR/up.log" "$LOG_DIR"/prefill.log "$LOG_DIR"/decode.log 2>/dev/null | tail -3 | cut -c1-200 | tr '\n' ' ')"
    for l in prefill decode up; do mv "$LOG_DIR/$l.log" "$LOG_DIR/$l-try1.log" 2>/dev/null; done
    lower() { python3 -c "print(f'{max(0.85, float(\"$1\") - 0.03):.2f}')"; }
    [[ -n "${PREFILL_GMU:-}" ]] && export PREFILL_GMU=$(lower "$PREFILL_GMU")
    [[ -n "${DECODE_GMU:-}" ]] && export DECODE_GMU=$(lower "$DECODE_GMU")
    say "retrying with P_GMU=${PREFILL_GMU:-0.9} D_GMU=${DECODE_GMU:-0.9}"
    wrap down > "$LOG_DIR/down1.log" 2>&1
    t0=$SECONDS; up_once; rc=$?
fi
((rc)) && { say "up FAILED after $((SECONDS - t0)) s ($(infra_or_fail)): $(grep -a 'ERROR\|died\|never' "$LOG_DIR/up.log" | tail -3 | tr '\n' ' ' | head -c 600)"; exit 1; }
say "up in $((SECONDS - t0)) s; KV tokens/rank: $(kv); router listen backlog $(ss -Hltn "sport = :$RP" | awk '{print $3}')"
((UVA_VMM)) && say "uva_vmm: $(grep -ahE '\[uva_vmm\] (pid|HIP VMM allocation failed|patch failed)' "$LOG_DIR"/prefill.log "$LOG_DIR"/decode.log | cut -c1-160 | sort | uniq -c | sort -rn | head -6 | tr -s ' ' | tr '\n' ';')"
say "UMBP pool ($UMBP_POOL): $(grep -aE 'umbp_vmm_pool|umbp_pinned_pool|registered for GPU access|hipHostRegister of' "$LOG_DIR/umbp.log" | cut -c1-200 | tr '\n' ';')"
for l in prefill decode; do
    say "$l: $(grep -aoE 'Found [0-9]+ HCAs?|installTransport, type=[a-z]+|couldn.t load driver[^ ]*|TcpTransport' "$LOG_DIR/$l.log" | sort | uniq -c | tr -s ' ' | tr '\n' ';') graphs: $(tr '\r' '\n' < "$LOG_DIR/$l.log" | grep -aoE 'Graph capturing finished in [0-9]+ secs, took [0-9.]+ GiB|Available KV cache memory: [0-9.]+ GiB' | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
done
say "decode DEP: $(tr '\r' '\n' < "$LOG_DIR/decode.log" | grep -aoE 'amd_kernels routes: .{0,240}|amd_kernels route [a-z_0-9]+ disabled: .{0,100}|expert_perm=[^,)]*|MegaMoE.{0,100}|fused_ep8.{0,100}' | sort | uniq -c | sort -rn | head -10 | tr -s ' ' | tr '\n' ';' | cut -c1-1500)"
if grep -aq 'Engram host table cannot use HIP VMM' "$LOG_DIR/prefill.log" "$LOG_DIR/decode.log"; then
    say "INVALID: Engram host table fell back to /dev/shm (KFD userptr): $(grep -ah 'Engram host table cannot use HIP VMM' "$LOG_DIR/prefill.log" "$LOG_DIR/decode.log" | head -1 | cut -c1-220); no AgentX point"; exit 1
fi
# RDMA only, on both legs (user rule), with every NIC of RDMA_IB_DEVICES opened.
for l in prefill decode; do
    if ! grep -aq 'installTransport, type=rdma' "$LOG_DIR/$l.log" || grep -aqE 'TcpTransport|installTransport, type=tcp' "$LOG_DIR/$l.log"; then
        say "XN INFRA FAIL: NOT RDMA: $l Mooncake transport is not RDMA-only; no AgentX point"; exit 1
    fi
done
say "RDMA ok: both legs on Mooncake RDMA; HCAs found: $(for l in prefill decode; do echo -n "$l $(grep -aoE 'Found [0-9]+ HCAs?' "$LOG_DIR/$l.log" | sort | uniq -c | tr -s ' ' | tr '\n' ' ')"; done)"

hang_watch() {
    nohup bash "$W/scripts/hang_watch2.sh" "$LOG_DIR" "$CTR" "$PREFILL_PORT" none prefill > "$LOG_DIR/hang-watch-prefill-$1.log" 2>&1 &
    BG+=($!)
    bgB hangwatch "$LOG_DIR" "$CTR" "$DECODE_PORT" decode "$1"
}
died_legs() { for l in prefill decode; do grep -aqE 'engine core reported fatal failure|LLM became permanently unhealthy' "$LOG_DIR/$l.log" 2>/dev/null && echo -n "$l "; done; }
engine_died() { [[ -n "$(died_legs)" ]]; }
# Smoke verdict for this layout: every kit check except its fixed "decode runs DP2" line, which is replaced by the
# decode DP size of this deployment; plus the cross-node rail check below. Prints "bad oks"; details in smoke-xn.txt.
rail_check() { # tag0 tag1 -> "ok|FAIL <text>": A tx and B rx deltas per ionic over the window
    python3 - "$LOG_DIR/ionic-$1-A.txt" "$LOG_DIR/ionic-$2-A.txt" "$LOG_DIR/ionic-$1-B.txt" "$LOG_DIR/ionic-$2-B.txt" "$XN_RDMA_MIN_MB" <<'PY'
import sys
def load(p):
    d = {}
    try:
        for line in open(p):
            f = line.split()
            if len(f) == 3 and f[2].isdigit(): d[(f[0], f[1])] = int(f[2])
    except OSError: pass
    return d
a0, a1, b0, b1 = (load(p) for p in sys.argv[1:5]); mn = float(sys.argv[5])
def delta(x0, x1, name):
    return {k[0]: (x1.get(k, 0) - x0.get(k, 0)) / 1e6 for k in x1 if k[1] == name}
def big(d):  # the NICs that carried >= 5% of the bytes (control traffic on other rails is not a "rail")
    tot = sum(v for v in d.values() if v > 0)
    return {k: v for k, v in d.items() if v > max(1.0, 0.05 * tot)}
tx = big(delta(a0, a1, "tx_rdma_ucast_bytes"))
rx = big(delta(b0, b1, "rx_rdma_ucast_bytes"))
errs = {}
for k in b1:
    if any(s in k[1] for s in ("err", "retx", "timeout", "nak", "drop", "discard")):
        dv = b1[k] - b0.get(k, 0)
        if dv > 0: errs[f"{k[0]}/{k[1]}"] = dv
ttx, trx = sum(tx.values()), sum(rx.values())
same = set(tx) == set(rx)
ok = ttx >= mn and trx >= mn and same
fmt = lambda d: ",".join(f"{k}:{v:.0f}MB" for k, v in sorted(d.items()))
print(("ok" if ok else "FAIL"), f"A tx {ttx:.0f} MB [{fmt(tx)}] / B rx {trx:.0f} MB [{fmt(rx)}]; rails {'match' if same else 'DIFFER'};"
      f" B error/retx counters moved: {errs if errs else 'none'}")
PY
}
smoke_eval() { # -> sets SMOKE_BAD SMOKE_OK
    local s dp kvd rl
    # $1 = skip-answers (decode on golden acceptance: its answers are not checked, as pipeline_cr.sh's GATE=0 path)
    s=$(sed -r 's/\x1B\[[0-9;]*m//g' "$LOG_DIR/smoke.log" | grep -aE '^  (ok|FAIL)' | grep -avE 'decode runs DP2 with fp8_e4m3 KV')
    [[ ${1:-} == skip-answers ]] && s=$(grep -avE 'answer names Paris|streaming:' <<<"$s")
    dp=$(grep -aoE "data_parallel_size[=:] ?[0-9]+" "$LOG_DIR/decode.log" | head -1 | grep -oE '[0-9]+$')
    kvd=$(grep -aoE "kv_cache_dtype[=:] ?'?[a-z0-9_]+" "$LOG_DIR/decode.log" | head -1 | grep -oE "[a-z0-9_]+$")
    if [[ "${dp:-}" == "$ND" && "${kvd:-}" == fp8_e4m3 ]]; then s+=$'\n'"  ok   decode runs DP$ND with fp8_e4m3 KV"; else s+=$'\n'"  FAIL decode runs DP${dp:-?} with ${kvd:-?} KV (want DP$ND, fp8_e4m3)"; fi
    rl=$(rail_check smoke0 smoke1 2>&1 | tail -1)
    if [[ $rl == ok* ]]; then s+=$'\n'"  ok   cross-node RDMA ${rl#ok }"; else s+=$'\n'"  FAIL cross-node RDMA ${rl#FAIL }"; fi
    echo "$s" > "$LOG_DIR/smoke-xn.txt"
    SMOKE_BAD=$(grep -c '^  FAIL' <<<"$s"); SMOKE_OK=$(grep -c '^  ok' <<<"$s")
    XN_RAIL="$rl"
}
run_smoke() {
    nics smoke0
    wrap smoke > "$LOG_DIR/smoke.log" 2>&1
    nics smoke1
    smoke_eval "${1:-}"
    say "smoke ($SMOKE_BAD failed, $SMOKE_OK ok): $(grep -aE '^  (ok|FAIL)' "$LOG_DIR/smoke-xn.txt" | sed 's/^  //' | tr '\n' ';' | head -c 1200)"
}
SMOKE_MODE=""; ((GATE)) || SMOKE_MODE=skip-answers
hang_watch up
run_smoke $SMOKE_MODE
# 12-10 (X/035): the very first request after bring-up came back empty within 1 s (router -> prefill stream dropped while
# the prefill JIT-compiled _sparse_mla_fp8), so the answer checks and the RDMA rail check (0 MB) failed on a healthy
# deployment. If engines are alive, wait and run the smoke once more before judging.
if (( SMOKE_BAD > 0 )) && ! engine_died; then say "smoke had $SMOKE_BAD failures with all engines alive: retrying once in 60 s"; sleep 60; run_smoke $SMOKE_MODE; fi
rc=$(( SMOKE_BAD > 0 ))
if [[ $XN_RAIL == FAIL* ]] && ! engine_died; then say "XN INFRA FAIL: cross-node RDMA check: $XN_RAIL"; exit 1; fi
if ((STOP_AFTER_SMOKE)); then
    if ((PROFILE_SMOKE)); then
        for leg in prefill decode; do curl -s -m 120 -X POST "http://${L_IP[$leg]}:${L_PORT[$leg]}/start_profile" > /dev/null; done
        python3 - "http://$IP:$ROUTER_PORT/v1/completions" "$SERVED" > "$LOG_DIR/smoke-profiled.log" 2>&1 <<'PYEOF'
import concurrent.futures, json, random, sys, time, urllib.request
url, model = sys.argv[1], sys.argv[2]
words = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau".split()
def one(i):
    rnd = random.Random(time.time_ns() + i)
    prompt = " ".join(rnd.choice(words) + str(rnd.randrange(1000)) for _ in range(12000))
    body = json.dumps({"model": model, "prompt": prompt, "max_tokens": 8}).encode()
    t = time.time()
    r = urllib.request.urlopen(urllib.request.Request(url, body, {"Content-Type": "application/json"}), timeout=600)
    return json.load(r)["usage"]["prompt_tokens"], round(time.time() - t, 1)
with concurrent.futures.ThreadPoolExecutor(2) as ex:
    for res in ex.map(one, range(8)):
        print("request", res, flush=True)
PYEOF
        for leg in prefill decode; do curl -s -m 900 -X POST "http://${L_IP[$leg]}:${L_PORT[$leg]}/stop_profile" > /dev/null; done
        say "PROFILE_SMOKE: traces $(ls "$LOG_DIR"/trace-p "$LOG_DIR"/trace-d 2>/dev/null | grep -c json)"
    fi
    say "STOP_AFTER_SMOKE: smoke rc=$rc"
    exit $rc
fi
if ((rc)) && engine_died; then
    say "engine died during smoke: $(died_legs)($(grep -ah -m1 -oE 'RPC call to [a-z_]+ timed out' "$LOG_DIR/prefill.log" "$LOG_DIR/decode.log" | tr '\n' ' ')); redeploying once"
    sleep 5
    mkdir -p "$LOG_DIR/try1"
    for f in prefill.log decode.log up.log smoke.log smoke-xn.txt router.log umbp.log docker-ctr.log steplog-p steplog-d hang-dumps hang-dumps-decode hang-dumps-prefill hang-watch*.log; do
        mv "$LOG_DIR/$f" "$LOG_DIR/try1/" 2>/dev/null
    done
    docker logs "$CTR" > "$LOG_DIR/try1/docker-ctr.log" 2>&1
    nodeB ctrlogs "$CTR" "$LOG_DIR/try1/docker-ctr-B.log" > /dev/null 2>&1
    nodeB killwatch "$LOG_DIR" > /dev/null 2>&1
    wrap down > "$LOG_DIR/down-try1.log" 2>&1
    mkdir -p "$LOG_DIR"/{steplog-p,steplog-d} && chmod 777 "$LOG_DIR"/{steplog-p,steplog-d}
    t0=$SECONDS; up_once; rc=$?
    ((rc)) && { say "redeploy up FAILED after $((SECONDS - t0)) s: $(grep -a 'ERROR\|died\|never' "$LOG_DIR/up.log" | tail -3 | tr '\n' ' ' | head -c 600)"; exit 1; }
    say "redeployed in $((SECONDS - t0)) s; KV tokens/rank: $(kv)"
    hang_watch up2
    run_smoke $SMOKE_MODE
    rc=$(( SMOKE_BAD > 0 ))
fi
if ((GATE)); then
    ((rc)) && { say "smoke FAILED: no AgentX point"; exit 1; }
    wrap accuracy > "$LOG_DIR/accuracy.log" 2>&1; rc=$?
    say "accuracy: $(grep -ahE '^(gsm8k|needle@)' "$LOG_DIR"/accuracy/*.log | sed -E 's/ prompt_tokens_p50.*completion_tokens_max=/ ctmax=/' | tr '\n' ';' | head -c 700) $(grep -a '^ACCURACY' "$LOG_DIR/accuracy.log")"
    ((rc)) && { say "accuracy gate FAILED: no AgentX point"; exit 1; }
    bash "$W/scripts/kvaware_check.sh" "$LOG_DIR" "http://$IP:$RP" "http://$IP:$PREFILL_PORT" "$SERVED" > "$LOG_DIR/kvaware.log" 2>&1; rc=$?
    say "kv-aware check rc=$rc: $(grep -aE '^two-turn' "$LOG_DIR/kvaware.log" | head -c 300)"
    ((rc)) && { say "kv-aware check FAILED: no AgentX point"; exit 1; }
    say "XN GATE PASSED (smoke + cross-node RDMA + accuracy + kv-aware)"
    ((${STOP_AFTER_GATE:-0})) && { say "STOP_AFTER_GATE: gate passed"; exit 0; }
    t1=$SECONDS
    wrap golden > "$LOG_DIR/golden.log" 2>&1 || { say "golden restart failed: $(tail -2 "$LOG_DIR/golden.log" | tr '\n' ' ')"; exit 1; }
    say "decode on golden ${GOLDEN_AL:-3.51} after $((SECONDS - t1)) s; decode KV tokens/rank: $(grep -aoE 'GPU KV cache size: [0-9,]+' "$LOG_DIR/decode.log" | grep -oE '[0-9,]+$' | sort -u | tr '\n' '/')"
else
    (( SMOKE_BAD == 0 && SMOKE_OK >= ${SMOKE_MIN_OK:-8} )) || { say "smoke deployment checks FAILED ($SMOKE_BAD failed, $SMOKE_OK ok): no AgentX point"; exit 1; }
    grep -q "'rejection_sample_method': 'synthetic'" "$LOG_DIR/decode.log" || { say "decode is not on golden acceptance: no AgentX point"; exit 1; }
    say "GATE=0: accuracy gate skipped; decode on golden from start-up"
fi
golden_smoke() {
    local code
    code=$(curl -s -o "$LOG_DIR/smoke-golden.json" -w '%{http_code}' -m 600 "http://$IP:$RP/v1/chat/completions" \
        -H 'Content-Type: application/json' -d "{\"model\":\"$SERVED\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello.\"}],\"max_tokens\":64}")
    say "golden smoke HTTP $code; AgentX c$CONC (DURATION ${DURATION:-3600} s) starting"
}
jit_warm() {
    ((${JIT_WARM:-1})) || return 0
    local t=$SECONDS
    python3 "$W/scripts/jit_warm.py" "http://$IP:$RP" "$SERVED" 3 > "$LOG_DIR/jit-warm.log" 2>&1
    say "JIT warm-up in $((SECONDS - t)) s: $(tr '\n' ';' < "$LOG_DIR/jit-warm.log"); prefill JIT compiles so far: $(grep -ac 'JIT compilation during inference' "$LOG_DIR/prefill.log")"
}

AXLOG=$LOG_DIR/agentx-c$CONC/result/conc_$CONC/aiperf_artifacts/logs/aiperf.log
run_agentx() {
(
    hits=0; n=0
    while sleep 300; do
        [ -f "$AXLOG" ] || continue
        line=$(tr '\r' '\n' < "$AXLOG" | grep -a "progress |" | tail -1)
        inflight=$(grep -aoE 'in_flight=[0-9,]+' <<<"$line" | tr -dc 0-9)
        busy=0
        for leg in prefill decode; do
            busy=$((busy + $(curl -s -m 5 "http://${L_IP[$leg]}:${L_PORT[$leg]}/metrics" | grep -aE '^vllm:num_requests_(running|waiting)\{' | awk '{s+=$2} END{printf "%d", s}')))
        done
        if [ "${inflight:-0}" -gt 0 ] && [ "$busy" -eq 0 ]; then hits=$((hits + 1)); else hits=0; fi
        if ((hits >= 2)); then
            n=$((n + 1)); f=$LOG_DIR/stall-$n.txt
            { date -u; echo "$line"; ss -tnio state established "( dport = :$RP )"; curl -s -m 5 "http://$IP:$RP/metrics" | grep -aE '^infera_request_inflight'; } > "$f" 2>&1
            say "stall watch: AIPerf in_flight=$inflight with both engines idle for >=10 min -> $f (not intervening)"
            hits=0
        fi
    done
) &
watch_pid=$!
prof_pid=""
if ((PROFILE_AT > 0)); then
    (
        while ! grep -qa "Phase profiling (profiling) started" "$AXLOG" 2>/dev/null; do sleep 30; done
        sleep "$PROFILE_AT"
        for leg in "P:$XN_IP_A:$PREFILL_PORT:5" "D:$XN_IP_B:$DECODE_PORT:3"; do
            IFS=: read -r r ip port secs <<<"$leg"
            curl -s -m 120 -X POST "http://$ip:$port/start_profile" > /dev/null && echo "$(ts) $r start_profile"
            sleep "$secs"
            curl -s -m 900 -X POST "http://$ip:$port/stop_profile" > /dev/null && echo "$(ts) $r stop_profile"
            sleep 30
        done
    ) > "$LOG_DIR/profile.log" 2>&1 &
    prof_pid=$!
fi
nics agentx0
( while :; do echo "== $(date -u +%T.%N | cut -c1-12) estab_router=$(ss -Htn state established "( sport = :$RP )" 2>/dev/null | wc -l)"; grep -A1 '^TcpExt:' /proc/net/netstat; sleep 10; done ) > "$LOG_DIR/tcp-counters.txt" 2>&1 &
tcp_pid=$!
t2=$SECONDS
wrap agentx "$CONC" > "$LOG_DIR/agentx.log" 2>&1; rc=$?
nics agentx1
kill "$watch_pid" ${prof_pid:-} $tcp_pid 2>/dev/null
say "AgentX c$CONC rc=$rc in $(( (SECONDS - t2) / 60 )) min: $(sed -r 's/\x1B\[[0-9;]*m//g' "$LOG_DIR/agentx.log" | grep -aA4 '^AgentX c' | tr -s ' ' | tr '\n' ' ' | head -c 700)"
say "cross-node RDMA over AgentX: $(rail_check agentx0 agentx1 2>&1 | tail -1)"
}

golden_smoke
jit_warm
run_agentx
AX_RETRY_S=${AX_RETRY_S:-12600}
job_left_s() { # the smaller of this job's and, in a cross-QOS pair (scripts/xn_pair.sh), node B's holder job's time left
    local a b
    a=$(job_left_s1 "${SLURM_JOB_ID:-0}")
    [[ -n "${XN_B_JOBID:-}" ]] || { echo "$a"; return; }
    b=$(job_left_s1 "$XN_B_JOBID"); echo $(( b < a ? b : a ))
}
job_left_s1() { # JOBID; squeue %L: [days-]hours:minutes:seconds or minutes:seconds (as queue_loop.sh)
    local l d=0 h=0 m=0 s=0 a b c
    l=$(squeue -h -j "${1:-0}" -o %L 2>/dev/null | tr -d ' ')
    [[ -z "$l" || "$l" == INVALID || "$l" == UNLIMITED ]] && { echo 0; return; }
    [[ "$l" == *-* ]] && { d=${l%%-*}; l=${l#*-}; }
    IFS=: read -r a b c <<<"$l"
    if [[ -n "${c:-}" ]]; then h=$a; m=$b; s=$c; else m=$a; s=$b; fi
    echo $(( 10#$d * 86400 + 10#$h * 3600 + 10#$m * 60 + 10#${s:-0} ))
}
if ((rc)) && engine_died && (( $(job_left_s) - 900 >= AX_RETRY_S )); then
    say "engine died during AgentX: $(died_legs)($(grep -ah -m1 -oE 'RPC call to [a-z_]+ timed out' "$LOG_DIR/prefill.log" "$LOG_DIR/decode.log" | tr '\n' ' ')); redeploying on golden and repeating AgentX"
    mkdir -p "$LOG_DIR/ax-try1"
    for f in "agentx-c$CONC" agentx.log profile.log prefill.log decode.log decode-*.log router.log umbp.log up.log smoke.log smoke-xn.txt \
        smoke-golden.json steplog-p steplog-d trace-p trace-d hang-dumps hang-dumps-decode hang-dumps-prefill hang-watch*.log ionic-agentx*.txt stall-*.txt; do
        mv "$LOG_DIR"/$f "$LOG_DIR/ax-try1/" 2>/dev/null
    done
    docker logs "$CTR" > "$LOG_DIR/ax-try1/docker-ctr.log" 2>&1
    nodeB ctrlogs "$CTR" "$LOG_DIR/ax-try1/docker-ctr-B.log" > /dev/null 2>&1
    nodeB killwatch "$LOG_DIR" > /dev/null 2>&1
    bgB telemetry "$LOG_DIR/host-telemetry-B-ax2.txt" 2
    wrap down > "$LOG_DIR/down-ax1.log" 2>&1
    mkdir -p "$LOG_DIR"/{steplog-p,steplog-d,trace-p,trace-d} && chmod 777 "$LOG_DIR"/{steplog-p,steplog-d,trace-p,trace-d}
    t0=$SECONDS
    SPEC_MODE=golden wrap up > "$LOG_DIR/up.log" 2>&1 || { say "AgentX redeploy up FAILED after $((SECONDS - t0)) s: $(grep -a 'ERROR\|died\|never' "$LOG_DIR/up.log" | tail -3 | tr '\n' ' ' | head -c 600)"; exit 1; }
    say "redeployed on golden in $((SECONDS - t0)) s; KV tokens/rank: $(kv)"
    hang_watch ax2
    run_smoke skip-answers
    (( SMOKE_BAD == 0 && SMOKE_OK >= ${SMOKE_MIN_OK:-8} )) || { say "smoke deployment checks after the redeploy FAILED ($SMOKE_BAD failed, $SMOKE_OK ok): no AgentX point"; exit 1; }
    grep -q "'rejection_sample_method': 'synthetic'" "$LOG_DIR/decode.log" || { say "redeployed decode is not on golden acceptance: no AgentX point"; exit 1; }
    golden_smoke
    jit_warm
    run_agentx
fi

# ---- in-job analysis (on node A; the decode files come from B through the shared LOG_DIR) ----
A_DIR=$LOG_DIR/analysis
ART=$(dirname "$(find "$LOG_DIR/agentx-c$CONC" -name server_metrics_export.csv | head -1)")
T0=$(python3 - "$AXLOG" <<'PY'
import re, sys, datetime
for line in open(sys.argv[1], errors="replace"):
    if "Phase profiling (profiling) started" in line:
        ts = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)", line).group(1)
        print(datetime.datetime.strptime(ts, "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=datetime.timezone.utc).timestamp()); break
PY
)
if [[ -n "$T0" ]]; then
    T1=$(python3 -c "print($T0 + ${DURATION:-3600})")
    T0=$(python3 -c "print($T0 + ${ANALYSIS_SKIP_S:-0})")
    { python3 "$W/scripts/steplog_summary.py" "$LOG_DIR/steplog-p" prefill "$T0" "$T1"
      python3 "$W/scripts/steplog_summary.py" "$LOG_DIR/steplog-d" decode "$T0" "$T1"; } > "$A_DIR/steplog.txt" 2>&1
fi
for f in $(find "$LOG_DIR"/trace-p "$LOG_DIR"/trace-d -name "*.json*" -type f 2>/dev/null | sort); do
    timeout 1200 python3 "$W/scripts/trace_cat.py" "$f" --top 40 > "$A_DIR/trace-$(basename "$(dirname "$f")")-$(basename "$f" | cut -c1-60).txt" 2>&1
done
[[ -n "$ART" ]] && python3 "$W/scripts/compare_runs.py" "this=$ART:$PREFILL_PORT,$DECODE_PORT" ${BASELINE:+"base=$BASELINE"} > "$A_DIR/compare.txt" 2>&1
PX=$(find "$LOG_DIR/agentx-c$CONC" -name profile_export.jsonl | head -1)
[[ -n "$PX" ]] && { python3 "$W/scripts/window_metrics.py" "$PX" "$XN_WIN_A" "$XN_WIN_B" "$(echo ${PREFILL_GPU_GROUPS:-$PREFILL_GPUS},$DECODE_GPUS | tr ', ' '\n\n' | grep -c .)" > "$A_DIR/window-metrics.txt" 2>&1; say "steady ($XN_WIN_A-$XN_WIN_B s) $(cut -c1-300 "$A_DIR/window-metrics.txt")"; }
# Decode step time by running requests per rank (the D-side capacity metric; per-rank, valid for DEP8 too).
python3 "$W/scripts/d_step_bins.py" --bin 8 --al "${GOLDEN_AL:-3.51}" --skip "$XN_WIN_A" --span $((XN_WIN_B - XN_WIN_A)) "this=$LOG_DIR" > "$A_DIR/d-step-bins.txt" 2>&1
python3 "$W/scripts/pack_raw.py" "$LOG_DIR" "$W/packed/$RUN" > "$A_DIR/pack.txt" 2>&1
cp -r "$A_DIR" "$W/packed/$RUN/analysis" 2>/dev/null
for d in steplog-p steplog-d; do
    mkdir -p "$W/packed/$RUN/$d" && for f in "$LOG_DIR/$d"/*.csv; do [ -s "$f" ] && gzip -c "$f" > "$W/packed/$RUN/$d/$(basename "$f").gz"; done
done
python3 "$W/scripts/slow_steps.py" "$LOG_DIR" 5 > "$A_DIR/slow-steps.txt" 2>&1
python3 "$W/scripts/umbp_avail.py" "$LOG_DIR" 3 > "$A_DIR/umbp-avail.txt" 2>&1
cp "$A_DIR/umbp-avail.txt" "$A_DIR/d-step-bins.txt" "$W/packed/$RUN/analysis/" 2>/dev/null
python3 "$W/scripts/kfd_evict_summary.py" "$LOG_DIR" > "$A_DIR/kfd-evictions.txt" 2>&1
cp "$A_DIR/kfd-evictions.txt" "$W/packed/$RUN/analysis/" 2>/dev/null
say "KFD evictions (node A): $(head -1 "$A_DIR/kfd-evictions.txt" | cut -c1-300)"
if ((HOSTALLOC_LOG)); then
    for f in "$LOG_DIR"/hostalloc/*.log; do
        l=$(grep -a SUMMARY "$f" | tail -1); [[ $l =~ peak\ ([0-9]+) && ${BASH_REMATCH[1]} -gt 0 ]] && echo "$(basename "$f" .log) ${l:13}"
    done > "$A_DIR/hostalloc.txt" 2>/dev/null
    say "hostalloc (processes with pinned / registered host memory): $(cut -c1-160 "$A_DIR/hostalloc.txt" | tr '\n' ';')"
fi
cp "$A_DIR/slow-steps.txt" "$W/packed/$RUN/analysis/" 2>/dev/null
gzip -c "$LOG_DIR/host-telemetry.txt" > "$W/packed/$RUN/host-telemetry.txt.gz" 2>/dev/null
gzip -c "$LOG_DIR/host-telemetry-B.txt" > "$W/packed/$RUN/host-telemetry-B.txt.gz" 2>/dev/null
cp "$LOG_DIR"/ionic-*-[AB].txt "$LOG_DIR/smoke-xn.txt" "$W/packed/$RUN/analysis/" 2>/dev/null
say "analysis: $(grep -aE 'cadence|tok/s|dt =|FULL graph' "$A_DIR/steplog.txt" 2>/dev/null | tr -s ' ' | tr '\n' ';' | head -c 900)"
say "decode step bins: $(grep -aE '^ *[0-9]' "$A_DIR/d-step-bins.txt" 2>/dev/null | head -8 | tr -s ' ' | tr '\n' ';' | head -c 600)"
say "stalls > 5 s: $(grep -ac '^[pd]' "$A_DIR/slow-steps.txt") ($(grep -a '^total stalled' "$A_DIR/slow-steps.txt" | tr '\n' ';')); $(grep -avE '^  ' "$A_DIR/umbp-avail.txt" | tr '\n' ';')"
say "end"
