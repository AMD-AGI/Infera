#!/usr/bin/env bash
#SBATCH -J lyl-dsv41-gttdiag2
#SBATCH -p amd-spur-v2
#SBATCH -A amd-hyperloom
#SBATCH -q amd-burst-qos
#SBATCH -N 1
#SBATCH --gres gpu:8
#SBATCH -c 64
#SBATCH --mem 0
#SBATCH --exclusive
#SBATCH -t 00:45:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w-up/logs/job-%j.out
# UMBP / Engram host-memory GTT diagnostic v2 (analysis/umbp-gtt-card1.zh-CN.md 4B / 4C), one whole node, no vLLM engines.
# Job 412698 (logs/gttdiag-412698): every HIP VMM host allocation is created against the process's first KFD GPU: pool A
# (GPUs 0,1, 707 GiB) put 707 GiB on GPU0's GTT (+707 on GPU1 for its mapping), pool B (GPUs 4,5 via HIP_VISIBLE_DEVICES)
# also went to GPU0 and failed at chunk 334/354 (hipMemCreate error 2) at GPU0 GTT 1,373 GiB with node 1 still free.
# The open() EPERM shim (UMBP_VMM_OWN_GPUS) broke HIP (hipGetDeviceCount error 100) and is not used here. Instead every
# server / instance runs in its OWN container that gets only its GPUs' /dev/dri nodes (+ /dev/kfd), the way device
# plugins isolate GPUs; libhsakmt then enumerates only those GPUs, so its first GPU is the instance's own.
#   preflight: HIP order = KFD order (shared container); an isolated container for GPUs 0,1 and one for 4,5 sees exactly
#              those GPUs (count + bus ids, with the server's preloads); /dev/shm is the host's under --ipc=host; GEM KV
#              IPC (libhip_gem_alloc's pidfd_getfd handle) from a shared "engine" container (HIP_VISIBLE_DEVICES=4,5,
#              device 1) into an isolated 4,5 container that joins its pid namespace (non-gating; for the kit's
#              isolated-server option);
#   T1: one isolated server on GPUs 4,5, T1_GB (200) -> expect GTT on GPU4 (+GPU5 mapping), not GPU0; node 1 used grows;
#       a client in another container connects to its socket;
#   T2: isolated servers on 0,1 then 4,5, T2_GB (760 = 707.8 GiB) each, 1,415.6 GiB together > 1,376 (MemTotal / 2):
#       both build -> the cap is PER CARD (pools can be sized per instance); the second fails with error 2 while node 1
#       still has memory -> GLOBAL (KFD / TTM limit for the whole node);
#   T4: per-instance containers (GPUs 0,1 and 4,5) each holding an Engram-like T4_ENG_GIB (189) GiB VMM host buffer
#       (vmm_host_probe.py) + a T4_UMBP_GB (450) GB UMBP pool, then the 4,5 container imports the 0,1 container's table
#       over a unix socket in /dev/shm (SCM_RIGHTS, as instr/engram_xleg.py does) -> NUMA placement per instance, and
#       whether an import adds only GTT on the importer's cards (no host memory). Real allocations total 2 x 608 = 1,216
#       GiB < 1,376, so T4 alone does not decide per-card vs global; if imports counted against a global limit, the
#       import (1,405 GiB) would fail;
#   T3: control, T2 in one shared all-GPU container with HIP_VISIBLE_DEVICES (as 412698).
# Servers run as the kit's start_umbp does in GEM mode: LD_PRELOAD=libhip_gem_alloc.so:umbp_vmm_pool.so (UMBP_POOL=vmm),
# default UMBP_VMM_NUMA (the first visible GPU's node; VMM_NUMA=interleave to mirror pipeline_cr.sh). A server whose pool
# failed is killed at once (it would fall back to an anonymous pool and fault it in).
# A sampler records each GPU's mem_info_gtt_used and each node's used (MemTotal - MemFree - FilePages + Shmem) and avail
# (MemFree + FilePages - Shmem) every 2 s (samples.txt, GiB): page-cache churn moves MemFree, not "used".
# Expected ~20-25 min incl. docker load. The GPUs stay idle all along, so the job must end before the 50-min GPU-idle
# watchdog: a test starts only if its worst case fits in DIAG_BUDGET_S (2400 s), a self-kill at DIAG_BUDGET_S + 60
# (41 min) is the backstop, -t 45 min. Writes logs/gttdiag2-<job>/ + one "GTTDIAG2 ..." line in logs/summary.log.
#   cd /shared_nfs/liyingli/vllm-pd-dpsk/w-up && sbatch -x "$(paste -sd, exclude_nodes.txt)" scripts/umbp_gtt_diag.sbatch
# Knobs (--export=ALL,...): T1_GB (200), T2_GB (760), T4_ENG_GIB (189), T4_UMBP_GB (450), TESTS ("1 2 4 3"),
# DIAG_BUDGET_S (2400), VMM_NUMA (unset).
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
cd "$W" || { echo "node $(hostname -s) does not see $W"; exit 0; }
source scripts/env.sh
IMAGE=infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616
IMAGE_TAR=/shared_nfs/liyingli/images/${IMAGE//[:\/]/_}.tar
GEM_SO=/usr/local/lib/libhip_gem_alloc.so
JOB=${SLURM_JOB_ID:-manual$$}
H=$(hostname -s)
OUT=$W/logs/gttdiag2-$JOB
UDIR=/dev/shm/lyl-dsv41-gttdiag-umbp
XDIR=/dev/shm/lyl-dsv41-gttdiag-xleg
T1_GB=${T1_GB:-200} T2_GB=${T2_GB:-760} T4_ENG_GIB=${T4_ENG_GIB:-189} T4_UMBP_GB=${T4_UMBP_GB:-450}
TESTS=${TESTS:-1 2 4 3} BUDGET=${DIAG_BUDGET_S:-2400}
START=$(date +%s)
mkdir -p "$OUT/src/test" "$UDIR" "$XDIR" && chmod 777 "$OUT" "$UDIR" "$XDIR"
say() { echo "== $(ts) $*" | tee -a "$OUT/diag.log"; }
# budget_ok NEED_S: the next step's worst case still ends before BUDGET
budget_ok() { (( $(date +%s) - START + $1 < BUDGET )); }
rm_ctrs() { docker ps -a --format '{{.Names}}' | grep -E '^lyl-dsv41-gttdiag-' | xargs -r docker rm -f > /dev/null 2>&1; }

# ---- the summary line is written exactly once, also when the job dies, is preempted or runs out of budget
SUMMARY="setup did not finish" SAMPLER= KILLER=
finish() {
    [[ -n $SAMPLER ]] && kill "$SAMPLER" 2> /dev/null
    [[ -n $KILLER ]] && kill "$KILLER" 2> /dev/null
    rm_ctrs
    rm -rf "$UDIR" "$XDIR"
    if [[ ! -e $OUT/.summary-done ]]; then
        touch "$OUT/.summary-done"
        echo "$(ts) GTTDIAG2 job $JOB $H: $SUMMARY (logs/gttdiag2-$JOB)" >> "$W/logs/summary.log"
        echo "== $(ts) GTTDIAG2: $SUMMARY"
    fi
}
trap finish EXIT
trap 'SUMMARY="KILLED (signal / budget) after $(( $(date +%s) - START )) s; so far: $SUMMARY"; exit 1' TERM INT
( sleep $((BUDGET + 60)); echo "== $(ts) budget exceeded; stopping"; kill -TERM $$ ) &
KILLER=$!

say "job $JOB on $H (${SLURM_JOB_ACCOUNT:-?}/${SLURM_JOB_QOS:-?}) GPUs ${ROCR_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-?}}; T1 ${T1_GB} GB, T2/T3 ${T2_GB} GB x 2, T4 ${T4_ENG_GIB} GiB + ${T4_UMBP_GB} GB x 2, tests '$TESTS', budget ${BUDGET}s"

# ---- GPUs in KFD topology order (= HIP order, checked below): render minor, card node, PCI bus, NUMA node
MINOR=() CARD=() BUS=() GNUMA=()
for d in $(ls /sys/class/kfd/kfd/topology/nodes | sort -n); do
    p=/sys/class/kfd/kfd/topology/nodes/$d/properties
    simd=$(awk '$1 == "simd_count" {print $2}' "$p" 2> /dev/null)
    m=$(awk '$1 == "drm_render_minor" {print $2}' "$p" 2> /dev/null)
    [[ ${simd:-0} -gt 0 && ${m:-0} -gt 0 ]] || continue
    MINOR+=("$m")
    CARD+=("$(basename "$(ls -d /sys/class/drm/renderD$m/device/drm/card* 2> /dev/null | head -1)")")
    BUS+=("$(basename "$(readlink -f /sys/class/drm/renderD$m/device)")")
    GNUMA+=("$(cat /sys/class/drm/renderD$m/device/numa_node 2> /dev/null)")
done
NG=${#MINOR[@]}
NN=$(ls -d /sys/devices/system/node/node[0-9]* | wc -l)
{
    for i in "${!MINOR[@]}"; do
        echo "GPU$i renderD${MINOR[$i]} ${CARD[$i]} bus ${BUS[$i]} numa ${GNUMA[$i]} gtt_total $(( $(cat /sys/class/drm/renderD${MINOR[$i]}/device/mem_info_gtt_total 2> /dev/null || echo 0) >> 30 )) GiB"
    done
    grep -E 'MemTotal|MemFree|^Cached|Shmem:|HugePages_Total' /proc/meminfo
    for f in /sys/module/amdgpu/parameters/gttsize /sys/module/ttm/parameters/pages_limit /sys/module/ttm/parameters/dma32_pages_limit \
             /sys/module/amdgpu/version /proc/sys/kernel/numa_balancing; do echo "$f: $(cat "$f" 2> /dev/null)"; done
    ls -l /dev/dri /dev/infiniband 2> /dev/null
    echo "docker containers: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
} > "$OUT/node.txt" 2>&1
sed 's/^/   /' "$OUT/node.txt" | grep -v '^   [lc-]' | tee -a "$OUT/diag.log"
(( NG == 8 )) || { SUMMARY="ABORT: KFD topology shows $NG GPUs, need 8"; exit 0; }
(( NN >= 2 )) || { SUMMARY="ABORT: $NN NUMA nodes, need 2"; exit 0; }

# "gtt=<GPU0..7 GiB> used=<node0,node1 GiB> avail=<node0,node1 GiB>"
snap_line() {
    local g=() u=() a=() i
    for i in "${!MINOR[@]}"; do g+=("$(( $(cat /sys/class/drm/renderD${MINOR[$i]}/device/mem_info_gtt_used 2> /dev/null || echo 0) >> 30 ))"); done
    for ((i = 0; i < NN; i++)); do
        read -r x y < <(awk '$3 == "MemTotal:" {t = $4} $3 == "MemFree:" {f = $4} $3 == "FilePages:" {p = $4} $3 == "Shmem:" {s = $4}
                             END {a = f + p - s; printf "%d %d\n", (t - a) / 1048576, a / 1048576}' /sys/devices/system/node/node$i/meminfo)
        u+=("$x") a+=("$y")
    done
    local IFS=,
    echo "gtt=${g[*]} used=${u[*]} avail=${a[*]}"
}
snap() { local l; l=$(snap_line); echo "$1 $l" >> "$OUT/snaps.txt"; say "snapshot $1: $l (GiB; gtt per GPU0..7, used / avail per NUMA node)"; }
# fld LINE gtt|used|avail I: the I-th value of that field
fld() { sed -E "s/.*$2=([^ ]*).*/\1/" <<<"$1" | cut -d, -f$(( $3 + 1 )); }
snapget() { grep "^$1 " "$OUT/snaps.txt" | tail -1; }
gtt_sum() { local i s=0; for i in $(seq 0 7); do s=$((s + $(fld "$1" gtt "$i"))); done; echo $s; }
# delta A B: the GPUs / nodes whose value moved by >= 4 GiB between snapshots A and B, e.g. "GTT GPU0 +189; used node0 +190"
delta() {
    local a b i d g="" u=""
    a=$(snapget "$1") b=$(snapget "$2")
    for i in $(seq 0 7); do d=$(( $(fld "$b" gtt "$i") - $(fld "$a" gtt "$i") )); (( d >= 4 || d <= -4 )) && g+=" GPU$i $( ((d > 0)) && echo +)$d"; done
    for ((i = 0; i < NN; i++)); do d=$(( $(fld "$b" used "$i") - $(fld "$a" used "$i") )); u+=" node$i $( ((d >= 0)) && echo +)$d"; done
    echo "GTT${g:- none}; used$u"
}
dg() { echo $(( $(fld "$(snapget "$2")" gtt "$3") - $(fld "$(snapget "$1")" gtt "$3") )); }  # dg A B GPU
du() { echo $(( $(fld "$(snapget "$2")" used "$3") - $(fld "$(snapget "$1")" used "$3") )); } # du A B NODE
( while :; do echo "$(date +%s) $(snap_line)"; sleep 2; done ) >> "$OUT/samples.txt" 2> /dev/null &
SAMPLER=$!
# sext max|min T0 T1 FIELD I: extreme of FIELD[I] over the samples in [T0, T1]
sext() {
    awk -v op="$1" -v t0="$2" -v t1="$3" -v f="$4" -v i="$5" '$1 >= t0 && $1 <= t1 {
        for (k = 2; k <= NF; k++) if (index($k, f "=") == 1) { split(substr($k, length(f) + 2), a, ","); v = a[i + 1] + 0
            if (m == "" || (op == "max" ? v > m : v < m)) m = v } } END { print m + 0 }' "$OUT/samples.txt"
}

# ---- image; shim build + unit tests in the image (frozen copies of the sources)
docker image inspect "$IMAGE" > /dev/null 2>&1 || { say "loading $IMAGE_TAR"; timeout 1200 docker load -i "$IMAGE_TAR" > /dev/null 2>&1; }
docker image inspect "$IMAGE" > /dev/null 2>&1 || { SUMMARY="ABORT: no $IMAGE on $H"; exit 0; }
say "image ready after $(( $(date +%s) - START )) s"
cp instr/umbp_vmm_pool.c instr/hostalloc_log.c "$OUT/src/" && cp instr/test/*.c instr/test/*.sh "$OUT/src/test/"
cp scripts/vmm_host_probe.py scripts/gem_ipc_probe.py "$OUT/"
timeout 600 docker run --rm --name lyl-dsv41-gttdiag-build -v "$OUT:$OUT" --entrypoint bash "$IMAGE" \
    "$OUT/src/test/run_shim_tests.sh" "$OUT" > "$OUT/shim-tests.log" 2>&1
rc=$?
say "shim build + tests rc=$rc: $(tail -1 "$OUT/shim-tests.log")"
[[ $rc = 0 && -s $OUT/umbp_vmm_pool.so ]] || { SUMMARY="ABORT: shim build/tests failed rc=$rc (shim-tests.log)"; exit 0; }
SO=$OUT/umbp_vmm_pool.so
PRELOAD=$GEM_SO:$SO

gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
CTR_ARGS=(--network=host --ipc=host "${gids[@]}" --cap-add=SYS_PTRACE --cap-add=IPC_LOCK --security-opt seccomp=unconfined
          --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 -v "$OUT:$OUT" -v "$UDIR:/umbp-host/umbp")
# dev_args shared|iso GPUS -> DEV: all of /dev/dri, or only GPUS' (KFD indices) render + card nodes
dev_args() {
    local g
    DEV=(--device=/dev/kfd)
    if [[ $1 = iso ]]; then
        for g in ${2//,/ }; do
            DEV+=(--device=/dev/dri/renderD${MINOR[$g]})
            [[ -n ${CARD[$g]} && -e /dev/dri/${CARD[$g]} ]] && DEV+=(--device=/dev/dri/${CARD[$g]})
        done
    else
        DEV+=(--device=/dev/dri)
    fi
}
# vis shared|iso GPUS: the HIP env a process in that container needs to use GPUS (none in an isolated one)
vis() { [[ $1 = shared ]] && echo "HIP_VISIBLE_DEVICES=$2 CUDA_VISIBLE_DEVICES=$2"; }
# ctr_up NAME shared|iso GPUS [docker args]: a long-lived container (like the kit's $CTR) the tests docker exec into
ctr_up() {
    local name=lyl-dsv41-gttdiag-$1 mode=$2 gpus=$3
    shift 3
    dev_args "$mode" "$gpus"
    docker rm -f "$name" > /dev/null 2>&1
    timeout 120 docker run -d --name "$name" "${DEV[@]}" "${CTR_ARGS[@]}" "$@" --entrypoint '' "$IMAGE" sleep infinity > /dev/null \
        || say "docker run of $name failed"
}

# ---- preflight
cat > "$OUT/hip_order.py" << 'PYEOF'
# hip_order.py [KFD indices that HIP devices 0.. must be] -> "HIP d <bus>" lines and "... RESULT ok|MISMATCH"
import ctypes, os, sys
def norm(b):  # "0002:00:01.0" in any case / width -> (domain, bus, dev, fn)
    dom, bus, rest = b.strip().lower().split(":")
    dev, fn = rest.split(".")
    return tuple(int(x, 16) for x in (dom, bus, dev, fn))
top = "/sys/class/kfd/kfd/topology/nodes"
kfd = []
for node in sorted(os.listdir(top), key=int):
    try:  # 12-11: inside an isolated container the KFD topology of other GPUs is EPERM (= they are hidden): skip them
        props = dict(l.split()[:2] for l in open(f"{top}/{node}/properties") if len(l.split()) >= 2)
    except PermissionError:
        continue
    if int(props.get("simd_count", 0)) > 0 and int(props.get("drm_render_minor", 0)) > 0:
        kfd.append(norm(os.path.basename(os.path.realpath(f"/sys/class/drm/renderD{props['drm_render_minor']}/device"))))
idx = [int(i) for i in sys.argv[1].split(",")] if len(sys.argv) > 1 else []
# isolated container: only its own GPUs are readable, so kfd already IS the expected list (in KFD order)
want = kfd if (not idx or len(kfd) == len(idx)) else [kfd[i] for i in idx]
print("KFD-visible GPUs:", len(kfd))
print("/dev/dri:", " ".join(sorted(os.listdir("/dev/dri"))))
hip = ctypes.CDLL("libamdhip64.so")
n = ctypes.c_int()
rc = hip.hipGetDeviceCount(ctypes.byref(n))
if rc != 0:
    print("hipGetDeviceCount error", rc, "RESULT MISMATCH")
    raise SystemExit(1)
got = []
for d in range(n.value):
    b = ctypes.create_string_buffer(64)
    hip.hipDeviceGetPCIBusId(b, 64, d)
    got.append(norm(b.value.decode()))
    print("HIP", d, b.value.decode())
print("KFD-order GPUs", len(kfd), "HIP devices", n.value, "RESULT", "ok" if got == want else "MISMATCH")
PYEOF
dev_args shared
timeout 300 docker run --rm --name lyl-dsv41-gttdiag-order "${DEV[@]}" "${CTR_ARGS[@]}" --entrypoint bash "$IMAGE" \
    -c "python3 $OUT/hip_order.py" > "$OUT/hip-order.txt" 2>&1
grep -q 'RESULT ok' "$OUT/hip-order.txt" && ORDER=ok || ORDER=MISMATCH
ISO=ok
for gp in 0,1 4,5; do
    dev_args iso "$gp"
    timeout 300 docker run --rm --name lyl-dsv41-gttdiag-iso "${DEV[@]}" "${CTR_ARGS[@]}" -e LD_PRELOAD="$PRELOAD" --entrypoint bash "$IMAGE" \
        -c "python3 $OUT/hip_order.py $gp" > "$OUT/hip-iso-${gp/,/}.txt" 2>&1
    r=$(grep -aq 'HIP devices 2 RESULT ok' "$OUT/hip-iso-${gp/,/}.txt" && echo ok || echo FAILED)
    [[ $r = ok ]] || ISO=FAILED
    say "preflight: isolated container for GPUs $gp -> $r ($(grep -a '^/dev/dri\|^HIP\|RESULT\|rror' "$OUT/hip-iso-${gp/,/}.txt" | cut -c1-160 | tr '\n' ';'))"
done
touch "$XDIR/marker"
SHM=$(timeout 120 docker run --rm --ipc=host --entrypoint bash "$IMAGE" -c "test -e $XDIR/marker && echo ok || echo NOT-shared" 2>&1 | tail -1)
XSOCK=$XDIR/eng-a.sock
[[ $SHM = ok ]] || XSOCK=/umbp-host/umbp/eng-a.sock
say "preflight: HIP order vs KFD order $ORDER; isolation $ISO; host /dev/shm under --ipc=host: $SHM (T4 table socket $XSOCK)"
[[ $ORDER = ok ]] || say "WARNING: HIP order != KFD order (hip-order.txt); GPU numbers below are KFD order"

# GEM KV IPC: "engine" = shared container with all GPUs, HIP_VISIBLE_DEVICES=4,5, KV on its device 1 (GPU5); "server" =
# isolated 4,5 container in the engine container's pid namespace (--pid=container:), opening it as its device 1.
IPC=skipped
if [[ -e /dev/infiniband ]] && budget_ok 900; then
    mkdir -p "$OUT/ipc" && chmod 777 "$OUT/ipc"
    ctr_up ipcexp shared all --device=/dev/infiniband
    docker exec -d lyl-dsv41-gttdiag-ipcexp bash -c "HIP_VISIBLE_DEVICES=4,5 CUDA_VISIBLE_DEVICES=4,5 LD_PRELOAD=$GEM_SO MC_DISABLE_HIP=1 \
        MOONCAKE_DISABLE_HIP_DMABUF=0 MC_HIP_KFD_PIN_FIX=0 python3 $OUT/gem_ipc_probe.py export 1 $OUT/ipc/h > $OUT/ipc-export.txt 2>&1"
    for _ in $(seq 60); do [[ -e $OUT/ipc/h ]] || grep -q RESULT "$OUT/ipc-export.txt" 2> /dev/null && break; sleep 2; done
    dev_args iso 4,5
    timeout 200 docker run --rm --name lyl-dsv41-gttdiag-ipcimp --pid=container:lyl-dsv41-gttdiag-ipcexp "${DEV[@]}" "${CTR_ARGS[@]}" \
        -e LD_PRELOAD="$GEM_SO" --entrypoint bash "$IMAGE" -c "python3 $OUT/gem_ipc_probe.py import 1 $OUT/ipc/h" > "$OUT/ipc-import.txt" 2>&1
    grep -q 'RESULT ok' "$OUT/ipc-export.txt" && grep -q 'RESULT ok' "$OUT/ipc-import.txt" && IPC=ok || IPC=FAILED
    say "preflight: GEM KV IPC engine(shared, dev 1 of 4,5) -> isolated server (--pid=container:) $IPC: $(grep -ah 'RESULT\|hip_gem_alloc\|rror' "$OUT/ipc-export.txt" "$OUT/ipc-import.txt" | cut -c1-200 | tr '\n' ';')"
    docker rm -f lyl-dsv41-gttdiag-ipcexp > /dev/null 2>&1
fi

# ---- UMBP standalone server, as the kit's start_umbp runs it (GEM mode, UMBP_POOL=vmm)
# start_server CTR NAME VISENV GB: in container lyl-dsv41-gttdiag-CTR, socket /umbp-host/umbp/NAME.grpc.sock
start_server() {
    local ctr=lyl-dsv41-gttdiag-$1 name=$2 env=$3 gb=$4
    rm -f "$UDIR/$name".*
    : > "$OUT/umbp-$name.log"
    docker exec -d "$ctr" bash -c "P=\$(python3 -c 'import mori, os; print(os.path.dirname(mori.__file__))') && \
        $env UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/$name.grpc.sock UMBP_DRAM_CAPACITY=$((gb * 1000000000)) \
        UMBP_DRAM_USE_HUGEPAGES=0 UMBP_SSD_ENABLED=0 MORI_UMBP_LOG_LEVEL=INFO LD_LIBRARY_PATH=\$P:\$LD_LIBRARY_PATH \
        ${VMM_NUMA:+UMBP_VMM_NUMA=$VMM_NUMA} LD_PRELOAD=$PRELOAD exec \$P/umbp_standalone_server unix:///umbp-host/umbp/$name.grpc.sock \
        > $OUT/umbp-$name.log 2>&1" || say "docker exec of server $name failed"
    say "server $name in $ctr: ${env:-isolated, no HIP_VISIBLE_DEVICES}, $gb GB"
}
# wait_server CTR NAME TIMEOUT -> built | failed | listening-without-vmm-pool | died | timeout (the pool's own result)
wait_server() {
    local ctr=lyl-dsv41-gttdiag-$1 name=$2 lim=$3 t=0 log=$OUT/umbp-$2.log pat="umbp_standalone_server unix:///umbp-host/umbp/$2.grpc"
    while (( t < lim )); do
        if grep -aq 'umbp_vmm_pool\] pool of .* in HIP VMM host memory' "$log"; then
            for _ in $(seq 30); do grep -aq 'StandaloneServer\] listening' "$log" && break; sleep 2; done
            echo built; return
        fi
        if grep -aq 'umbp_vmm_pool\] HIP VMM pool of .* failed' "$log"; then
            docker exec "$ctr" pkill -9 -f "$pat" > /dev/null 2>&1 # no anonymous fallback pool
            echo failed; return
        fi
        grep -aq 'StandaloneServer\] listening' "$log" && { echo listening-without-vmm-pool; return; }
        docker exec "$ctr" pgrep -f "$pat" > /dev/null 2>&1 || { echo died; return; }
        sleep 2; t=$((t + 2))
    done
    echo timeout
}
pool_line() { grep -a 'umbp_vmm_pool\]' "$OUT/umbp-$1.log" | grep -av hipHostRegister | head -4 | cut -c23-260 | tr '\n' ';'; }
fail_chunk() { grep -aoE 'hipMemCreate of chunk [0-9]+/[0-9]+ on node [0-9]+ error [0-9-]+' "$OUT/umbp-$1.log" | head -1; }
# probe CTR TAG ARGS...: vmm_host_probe.py in that container (engine-like process: GEM preload), log probe-TAG.log
probe() {
    local ctr=lyl-dsv41-gttdiag-$1 tag=$2
    shift 2
    : > "$OUT/probe-$tag.log"
    docker exec -d "$ctr" bash -c "LD_PRELOAD=$GEM_SO python3 $OUT/vmm_host_probe.py $tag $* --stop $OUT/probe.stop > $OUT/probe-$tag.log 2>&1"
}
# wait_probe TAG STEP TIMEOUT -> ok | FAIL | timeout
wait_probe() {
    local t=0
    while (( t < $3 )); do
        grep -aq " $2 ok" "$OUT/probe-$1.log" && { echo ok; return; }
        grep -aq " FAIL \|Traceback" "$OUT/probe-$1.log" && { echo FAIL; return; }
        sleep 2; t=$((t + 2))
    done
    echo timeout
}
# stop every test container, then wait until the GTT of all GPUs is back near the job's baseline
stop_all() {
    touch "$OUT/probe.stop"
    sleep 2
    rm_ctrs
    rm -f "$OUT/probe.stop" "$XDIR"/*.sock
    local t=0
    while (( t < 180 )); do
        (( $(gtt_sum "$(snap_line)") <= BASESUM + 16 )) && break
        sleep 3; t=$((t + 3))
    done
    say "containers removed; GTT of all GPUs $(gtt_sum "$(snap_line)") GiB (baseline $BASESUM) after ${t}s"
}
# client_check NAME: a process in another (GPU-less) container connects to server NAME's socket
client_check() {
    timeout 60 docker run --rm --network=host --ipc=host -v "$UDIR:/umbp-host/umbp" --entrypoint python3 "$IMAGE" -c \
        "import socket; s = socket.socket(socket.AF_UNIX); s.connect('/umbp-host/umbp/$1.grpc.sock'); print('connect ok')" 2>&1 | tail -1
}

snap base
B=$(snapget base)
BASESUM=$(gtt_sum "$B")
for i in $(seq 0 7); do (( $(fld "$B" gtt "$i") > 16 )) && say "WARNING: GPU$i already has $(fld "$B" gtt "$i") GiB GTT before any test (docker ps: $(docker ps --format '{{.Names}}' | tr '\n' ' '))"; done
RES1="T1 skipped" RES2="T2 skipped" RES3="T3 skipped" RES4="T4 skipped" PLACE=untested CAP=undetermined T4V=untested
summ() { SUMMARY="cap $CAP | iso-placement $PLACE | T4 $T4V | preflight order=$ORDER iso=$ISO shm=$SHM gem-ipc=$IPC | $RES1 | $RES2 | $RES4 | $RES3 | $(( $(date +%s) - START ))s"; }
summ

# ---- T1: isolated server on GPUs 4,5, T1_GB
if [[ $ISO != ok ]]; then
    RES1="T1 skipped: isolation preflight $ISO"
elif [[ " $TESTS " = *" 1 "* ]] && budget_ok 600; then
    snap t1-pre
    ctr_up t1 iso 4,5
    start_server t1 t1 "" "$T1_GB"
    st=$(wait_server t1 t1 400)
    sock=$([[ $st = built ]] && client_check t1)
    snap t1-after
    pool=$(( T1_GB * 1000000000 >> 30 ))
    d0=$(dg t1-pre t1-after 0) d4=$(dg t1-pre t1-after 4) u0=$(du t1-pre t1-after 0) u1=$(du t1-pre t1-after 1)
    if [[ $st = built ]] && (( d0 < 8 && d4 >= pool * 9 / 10 )); then
        PLACE="works (GTT on own card"; (( u1 >= pool * 8 / 10 && u0 < pool / 5 )) && PLACE+=", pages on node 1)" || PLACE+=", but pages NOT on node 1: used node0 +$u0 node1 +$u1)"
    else
        PLACE="NOT-working ($st, GPU0 +$d0 GPU4 +$d4)"
    fi
    RES1="T1 isolated 4,5 ${T1_GB}GB (pool $pool GiB): $st; $(delta t1-pre t1-after); client from another container: ${sock:-not tried} -> $PLACE"
    say "$RES1"
    say "   t1 log: $(pool_line t1)"
    stop_all
fi
summ

# ---- T2 / T3: servers on GPUs 0,1 then 4,5, T2_GB each, sequentially; pair_test TAG iso|shared
pair_test() {
    local tag=$1 mode=$2 a b t0 t1 m0 m4 amin1 line
    t0=$(date +%s)
    snap "$tag-pre"
    if [[ $mode = iso ]]; then ctr_up "$tag-a" iso 0,1; else ctr_up "$tag-a" shared all; fi
    start_server "$tag-a" "$tag-a" "$(vis "$mode" 0,1)" "$T2_GB"
    a=$(wait_server "$tag-a" "$tag-a" 400)
    snap "$tag-a"
    if [[ $mode = iso ]]; then ctr_up "$tag-b" iso 4,5; else ctr_up "$tag-b" shared all; fi
    start_server "$tag-b" "$tag-b" "$(vis "$mode" 4,5)" "$T2_GB"
    b=$(wait_server "$tag-b" "$tag-b" 400)
    t1=$(date +%s)
    snap "$tag-b"
    m0=$(sext max "$t0" "$t1" gtt 0); m4=$(sext max "$t0" "$t1" gtt 4); amin1=$(sext min "$t0" "$t1" avail 1)
    line="$mode servers 0,1 then 4,5 x ${T2_GB}GB: a=$a b=$b"
    [[ $a = failed ]] && line+=" a:($(fail_chunk "$tag-a"))"
    [[ $b = failed ]] && line+=" b:($(fail_chunk "$tag-b"))"
    line+="; a: $(delta "$tag-pre" "$tag-a"); b: $(delta "$tag-a" "$tag-b"); peak GTT GPU0 $m0 GPU4 $m4 GiB; min avail node0 $(sext min "$t0" "$t1" avail 0) node1 $amin1 GiB"
    say "$tag $line"
    say "   $tag-a log: $(pool_line "$tag-a")"
    say "   $tag-b log: $(pool_line "$tag-b")"
    stop_all
    PAIR_A=$a PAIR_B=$b PAIR_M0=$m0 PAIR_M4=$m4 PAIR_A1=$amin1 PAIR_LINE=$line
}
if [[ " $TESTS " = *" 2 "* && $ISO = ok ]] && budget_ok 1000; then
    pair_test t2 iso
    RES2="T2 $PAIR_LINE"
    if [[ $PAIR_A = built && $PAIR_B = built ]] && (( PAIR_M4 >= 600 )); then
        CAP="PER-CARD (two pools of $T2_GB GB on GPU0 and GPU4, $((PAIR_M0 + PAIR_M4)) GiB > 1376: size UMBP per instance; next limits = each NUMA node's memory and the per-worker budget)"
    elif [[ $PAIR_A = built && $PAIR_B = built ]]; then
        CAP="INCONCLUSIVE (both built but GPU4 peak GTT only $PAIR_M4 GiB: the second pool did not land on GPU4)"
    elif [[ $PAIR_A = built && $PAIR_B = failed ]] && grep -aq 'error 2)' "$OUT/umbp-t2-b.log" && (( PAIR_A1 > 64 )) && (( PAIR_M4 > 64 )); then
        CAP="GLOBAL (second pool, on GPU4, hit error 2 at GPU0 $PAIR_M0 + GPU4 $PAIR_M4 GiB while node1 still had $PAIR_A1 GiB available: ~1376 GiB of VMM host memory per NODE, whatever the containers)"
    elif [[ $PAIR_A = built && $PAIR_B = failed ]]; then
        CAP="INCONCLUSIVE (second pool failed, but node1 avail fell to $PAIR_A1 GiB, GPU4 peak $PAIR_M4 GiB, or the error was not 2)"
    else
        CAP="INCONCLUSIVE (first pool $PAIR_A)"
    fi
    say "VERDICT cap: $CAP"
elif [[ $ISO != ok ]]; then
    RES2="T2 skipped: isolation preflight $ISO"
fi
summ

# ---- T4: per-instance containers, Engram-like table + UMBP pool each, then a cross-container table import
if [[ " $TESTS " = *" 4 "* && $ISO = ok ]] && budget_ok 1200; then
    rm -f "$OUT/probe.stop"
    snap t4-pre
    ctr_up t4-a iso 0,1
    ctr_up t4-b iso 4,5
    probe t4-a t4-a-eng --alloc "$T4_ENG_GIB" --serve "$XSOCK"
    ea=$(wait_probe t4-a-eng serve 300); snap t4-a-eng
    start_server t4-a t4-a "" "$T4_UMBP_GB"
    sa=$(wait_server t4-a t4-a 300); snap t4-a-umbp
    probe t4-b t4-b-eng --alloc "$T4_ENG_GIB"
    eb=$(wait_probe t4-b-eng alloc 300); snap t4-b-eng
    start_server t4-b t4-b "" "$T4_UMBP_GB"
    sb=$(wait_server t4-b t4-b 300); snap t4-b-umbp
    ib=skipped
    if [[ $ea = ok ]]; then probe t4-b t4-b-imp --import "$XSOCK"; ib=$(wait_probe t4-b-imp import 300); fi
    snap t4-b-imp
    RES4="T4 per-instance ${T4_ENG_GIB}GiB table + ${T4_UMBP_GB}GB UMBP: a(0,1) table $ea: $(delta t4-pre t4-a-eng); a umbp $sa: $(delta t4-a-eng t4-a-umbp); b(4,5) table $eb: $(delta t4-a-umbp t4-b-eng); b umbp $sb: $(delta t4-b-eng t4-b-umbp); b imports a's table $ib: $(delta t4-b-umbp t4-b-imp)"
    say "$RES4"
    for t in t4-a-eng t4-b-eng t4-b-imp; do say "   probe $t: $(grep -a ' ok \| FAIL \|Error' "$OUT/probe-$t.log" | cut -c1-220 | tr '\n' ';')"; done
    for t in t4-a t4-b; do [[ -s $OUT/umbp-$t.log ]] && say "   $t log: $(pool_line "$t")"; done
    eg=$(( T4_ENG_GIB )) pg=$(( T4_UMBP_GB * 1000000000 >> 30 ))
    a0=$(dg t4-pre t4-a-umbp 0) a4=$(dg t4-pre t4-a-umbp 4) au0=$(du t4-pre t4-a-umbp 0)
    b0=$(dg t4-a-umbp t4-b-umbp 0) b4=$(dg t4-a-umbp t4-b-umbp 4) bu1=$(du t4-a-umbp t4-b-umbp 1)
    i4=$(dg t4-b-umbp t4-b-imp 4) iu=$(( $(du t4-b-umbp t4-b-imp 0) + $(du t4-b-umbp t4-b-imp 1) ))
    T4V="placement"
    if [[ $ea = ok && $sa = built && $eb = ok && $sb = built ]]; then
        (( a0 >= (eg + pg) * 9 / 10 && a4 < 8 && b4 >= (eg + pg) * 9 / 10 && b0 < 8 )) && T4V+=" own-card" || T4V+=" NOT-own-card(a GPU0 +$a0 GPU4 +$a4, b GPU0 +$b0 GPU4 +$b4)"
        (( au0 >= (eg + pg) * 8 / 10 && bu1 >= (eg + pg) * 8 / 10 )) && T4V+=" own-NUMA" || T4V+=" NOT-own-NUMA(a node0 +$au0, b node1 +$bu1)"
    else
        T4V+=" incomplete(a $ea/$sa b $eb/$sb)"
    fi
    if [[ $ib = ok ]]; then
        T4V+="; import across containers ok: GPU4 +$i4 GiB GTT, host used +$iu GiB"
        (( iu < 8 )) && T4V+=" (GTT only)" || T4V+=" (ALSO host memory)"
    else
        T4V+="; import $ib"
    fi
    say "VERDICT T4: $T4V"
    stop_all
fi
summ

if [[ " $TESTS " = *" 3 "* ]] && budget_ok 1000; then
    pair_test t3 shared
    RES3="T3(control, shared container) $PAIR_LINE"
fi
snap end
summ
exit 0
