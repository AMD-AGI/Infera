#!/usr/bin/env bash
#SBATCH -J lyl-dsv41-gttdiag
#SBATCH -p amd-spur-v2
#SBATCH -A amd-hyperloom
#SBATCH -q amd-burst-qos
#SBATCH -N 1
#SBATCH --gres gpu:8
#SBATCH -c 64
#SBATCH --mem 0
#SBATCH --exclusive
#SBATCH -t 01:30:00
#SBATCH -D /tmp
#SBATCH -o /shared_nfs/liyingli/vllm-pd-dpsk/w/logs/job-%j.out
# UMBP host-pool GTT diagnostic (analysis/umbp-gtt-card1.zh-CN.md sections 4B / 4C), one whole node, no vLLM engines.
# Every HIP VMM host allocation is created against libhsakmt's first GPU (card0 = GPU0, NUMA node 0), and that card / the
# KFD TTM limit caps the node at ~1,376 GiB (MemTotal / 2). instr/umbp_vmm_pool.c's UMBP_VMM_OWN_GPUS=visible hides the
# other GPUs' render nodes from a UMBP server so its first GPU is its own. This job:
#   0. builds the shim in the engine image (+ its fake-HIP tests), checks HIP order = KFD order and that the shim leaves
#      a process with exactly its own GPUs (preflight; T1 / T2 are skipped if that fails);
#   1. T1: one patched server on GPUs 4,5 with a 200 GB pool -> expect the GTT on GPU4's card (not GPU0's) and the pages
#      on NUMA node 1 ("patch works");
#   2. T2 (diagnostic 4C): patched servers on GPUs 0,1 then 4,5, 760 GB (707.8 GiB) each, together 1,415.6 GiB > 1,376:
#      both build -> the cap is per card (the patch lets pools scale); the second fails with hipMemCreate error 2 while
#      node 1 still has free memory -> the cap is global (KFD max_ttm_mem_limit; only hugetlb pools, root, help);
#   3. T3: T2 without the patch (control; both pools created on card0 / node 0).
# Each UMBP server runs in its own container (lyl-dsv41-gttdiag-<test>), started the way the kit's start_umbp does; a
# server whose pool failed is removed at once (it would otherwise fault + register the anonymous fallback pool).
# A sampler records every GPU's mem_info_gtt_used and each node's MemFree every 2 s (samples.txt, GiB).
# Expected ~10-15 min (+ docker load if the node lacks the image). The GPUs stay idle all along, so the job must end
# well before the 50-min GPU-idle watchdog: a test starts only if its worst case fits in DIAG_BUDGET_S (2820 s), and
# a self-kill at DIAG_BUDGET_S + 60 is the backstop. Writes logs/gttdiag-<job>/ + one "GTTDIAG ..." line in logs/summary.log.
#   cd /shared_nfs/liyingli/vllm-pd-dpsk/w && sbatch -x "$(paste -sd, exclude_nodes.txt)" scripts/umbp_gtt_diag.sbatch
# Knobs (--export=ALL,...): T1_GB (200), T2_GB (760), TESTS ("1 2 3"), DIAG_BUDGET_S (2820).
W=/shared_nfs/liyingli/vllm-pd-dpsk/w
cd "$W" || { echo "node $(hostname -s) does not see $W"; exit 0; }
source scripts/env.sh
IMAGE=infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616
IMAGE_TAR=/shared_nfs/liyingli/images/${IMAGE//[:\/]/_}.tar
JOB=${SLURM_JOB_ID:-manual$$}
H=$(hostname -s)
OUT=$W/logs/gttdiag-$JOB
UDIR=/dev/shm/lyl-dsv41-gttdiag-umbp
T1_GB=${T1_GB:-200} T2_GB=${T2_GB:-760} TESTS=${TESTS:-1 2 3} BUDGET=${DIAG_BUDGET_S:-2820}
START=$(date +%s)
mkdir -p "$OUT/src/test" "$UDIR" && chmod 777 "$OUT" "$UDIR"
say() { echo "== $(ts) $*" | tee -a "$OUT/diag.log"; }
# budget_ok NEED_S: the next step's worst case still ends before BUDGET
budget_ok() { (( $(date +%s) - START + $1 < BUDGET )); }

# ---- the summary line is written exactly once, also when the job dies, is preempted or runs out of budget
SUMMARY="setup did not finish" SAMPLER= KILLER=
finish() {
    [[ -n $SAMPLER ]] && kill "$SAMPLER" 2> /dev/null
    [[ -n $KILLER ]] && kill "$KILLER" 2> /dev/null
    docker ps -a --format '{{.Names}}' | grep -E '^lyl-dsv41-gttdiag-' | xargs -r docker rm -f > /dev/null 2>&1
    rm -rf "$UDIR"
    if [[ ! -e $OUT/.summary-done ]]; then
        touch "$OUT/.summary-done"
        echo "$(ts) GTTDIAG job $JOB $H: $SUMMARY (logs/gttdiag-$JOB)" >> "$W/logs/summary.log"
        echo "== $(ts) GTTDIAG: $SUMMARY"
    fi
}
trap finish EXIT
trap 'SUMMARY="KILLED (signal / budget) after $(( $(date +%s) - START )) s; so far: $SUMMARY"; exit 1' TERM INT
( sleep $((BUDGET + 60)); echo "== $(ts) budget exceeded; stopping"; kill -TERM $$ ) &
KILLER=$!

say "job $JOB on $H (${SLURM_JOB_ACCOUNT:-?}/${SLURM_JOB_QOS:-?}) GPUs ${ROCR_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-?}}; T1 ${T1_GB} GB, T2/T3 ${T2_GB} GB x 2, tests '$TESTS'"

# ---- GPUs in KFD topology order (= HIP order, checked below): render minor, PCI bus, NUMA node
MINOR=() BUS=() GNUMA=()
for d in $(ls /sys/class/kfd/kfd/topology/nodes | sort -n); do
    p=/sys/class/kfd/kfd/topology/nodes/$d/properties
    simd=$(awk '$1 == "simd_count" {print $2}' "$p" 2> /dev/null)
    m=$(awk '$1 == "drm_render_minor" {print $2}' "$p" 2> /dev/null)
    [[ ${simd:-0} -gt 0 && ${m:-0} -gt 0 ]] || continue
    MINOR+=("$m")
    BUS+=("$(basename "$(readlink -f /sys/class/drm/renderD$m/device)")")
    GNUMA+=("$(cat /sys/class/drm/renderD$m/device/numa_node 2> /dev/null)")
done
NG=${#MINOR[@]}
NN=$(ls -d /sys/devices/system/node/node[0-9]* | wc -l)
{
    for i in "${!MINOR[@]}"; do
        card=$(basename "$(ls -d /sys/class/drm/renderD${MINOR[$i]}/device/drm/card* 2> /dev/null | head -1)")
        echo "GPU$i renderD${MINOR[$i]} $card bus ${BUS[$i]} numa ${GNUMA[$i]} gtt_total $(( $(cat /sys/class/drm/renderD${MINOR[$i]}/device/mem_info_gtt_total 2> /dev/null || echo 0) >> 30 )) GiB"
    done
    grep -E 'MemTotal|MemFree|HugePages_Total' /proc/meminfo
    for f in /sys/module/amdgpu/parameters/gttsize /sys/module/ttm/parameters/pages_limit /sys/module/ttm/parameters/dma32_pages_limit \
             /sys/module/amdgpu/version /proc/sys/kernel/numa_balancing; do echo "$f: $(cat "$f" 2> /dev/null)"; done
    echo "docker containers: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
} > "$OUT/node.txt" 2>&1
sed 's/^/   /' "$OUT/node.txt" | tee -a "$OUT/diag.log"
(( NG == 8 )) || { SUMMARY="ABORT: KFD topology shows $NG GPUs, need 8"; exit 0; }
(( NN >= 2 )) || { SUMMARY="ABORT: $NN NUMA nodes, need 2"; exit 0; }

gib() { echo $(( $1 >> 30 )); }
# "gtt=<GPU0..7 GiB> free=<node0,node1 GiB>"
snap_line() {
    local g=() n=() i
    for i in "${!MINOR[@]}"; do g+=("$(gib "$(cat /sys/class/drm/renderD${MINOR[$i]}/device/mem_info_gtt_used 2> /dev/null || echo 0)")"); done
    for ((i = 0; i < NN; i++)); do n+=("$(( $(awk '/MemFree/ {print $4}' /sys/devices/system/node/node$i/meminfo) >> 20 ))"); done
    local IFS=,
    echo "gtt=${g[*]} free=${n[*]}"
}
snap() { local l; l=$(snap_line); echo "$1 $l" >> "$OUT/snaps.txt"; say "snapshot $1: $l (GiB; gtt per GPU0..7, MemFree per NUMA node)"; }
# fld LINE gtt|free I: the I-th value of that field
fld() { sed -E "s/.*$2=([^ ]*).*/\1/" <<<"$1" | cut -d, -f$(( $3 + 1 )); }
snapget() { grep "^$1 " "$OUT/snaps.txt" | tail -1; }
gtt_sum() { local i s=0; for i in $(seq 0 7); do s=$((s + $(fld "$1" gtt "$i"))); done; echo $s; }
( while :; do echo "$(date +%s) $(snap_line)"; sleep 2; done ) >> "$OUT/samples.txt" 2> /dev/null &
SAMPLER=$!
# gtt_max T0 T1 I / free_min T0 T1 N over the samples in [T0, T1]
gtt_max() { awk -v t0="$1" -v t1="$2" -v i="$3" '$1 >= t0 && $1 <= t1 { sub("gtt=", "", $2); split($2, a, ","); if (a[i + 1] + 0 > m) m = a[i + 1] + 0 } END { print m + 0 }' "$OUT/samples.txt"; }
free_min() { awk -v t0="$1" -v t1="$2" -v n="$3" 'BEGIN { m = -1 } $1 >= t0 && $1 <= t1 { sub("free=", "", $3); split($3, a, ","); if (m < 0 || a[n + 1] + 0 < m) m = a[n + 1] + 0 } END { print m }' "$OUT/samples.txt"; }

# ---- image; shim build + unit tests in the image (frozen copy of the sources)
docker image inspect "$IMAGE" > /dev/null 2>&1 || { say "loading $IMAGE_TAR"; timeout 1500 docker load -i "$IMAGE_TAR" > /dev/null 2>&1; }
docker image inspect "$IMAGE" > /dev/null 2>&1 || { SUMMARY="ABORT: no $IMAGE on $H"; exit 0; }
say "image ready after $(( $(date +%s) - START )) s"
cp instr/umbp_vmm_pool.c instr/hostalloc_log.c "$OUT/src/" && cp instr/test/*.c instr/test/*.sh "$OUT/src/test/"
timeout 600 docker run --rm --name lyl-dsv41-gttdiag-build -v "$OUT:$OUT" --entrypoint bash "$IMAGE" \
    "$OUT/src/test/run_shim_tests.sh" "$OUT" > "$OUT/shim-tests.log" 2>&1
rc=$?
SOBUILD=image
if [[ $rc != 0 ]] && grep -q 'gcc: command not found\|gcc: not found' "$OUT/shim-tests.log" && command -v gcc > /dev/null; then
    # no compiler in the image: build on the host (needs a glibc >= the host's in the image; the preflight loads it there)
    mv "$OUT/shim-tests.log" "$OUT/shim-tests-image.log"
    timeout 300 bash "$OUT/src/test/run_shim_tests.sh" "$OUT" > "$OUT/shim-tests.log" 2>&1
    rc=$? SOBUILD=host
fi
say "shim build + tests ($SOBUILD) rc=$rc: $(tail -1 "$OUT/shim-tests.log")"
[[ $rc = 0 && -s $OUT/umbp_vmm_pool.so ]] || { SUMMARY="ABORT: shim build/tests failed rc=$rc (shim-tests.log)"; exit 0; }
SO=$OUT/umbp_vmm_pool.so

gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
CTR_ARGS=(--network=host --ipc=host --device=/dev/kfd --device=/dev/dri "${gids[@]}" --cap-add=SYS_PTRACE --cap-add=IPC_LOCK
          --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576
          -v "$OUT:$OUT" -v "$UDIR:/umbp-host/umbp" --entrypoint bash)

# ---- preflight: HIP order == KFD order; with the shim, a process sees exactly its own GPUs
# hip_order.py [KFD indices that HIP devices 0.. must be] -> "HIP d <bus>" lines and "RESULT ok|MISMATCH"
cat > "$OUT/hip_order.py" << 'PYEOF'
import ctypes, os, sys
def norm(b):  # "0002:00:01.0" in any case / width -> (domain, bus, dev, fn)
    dom, bus, rest = b.strip().lower().split(":")
    dev, fn = rest.split(".")
    return tuple(int(x, 16) for x in (dom, bus, dev, fn))
top = "/sys/class/kfd/kfd/topology/nodes"
kfd = []
for node in sorted(os.listdir(top), key=int):
    props = dict(l.split()[:2] for l in open(f"{top}/{node}/properties") if len(l.split()) >= 2)
    if int(props.get("simd_count", 0)) > 0 and int(props.get("drm_render_minor", 0)) > 0:
        kfd.append(norm(os.path.basename(os.path.realpath(f"/sys/class/drm/renderD{props['drm_render_minor']}/device"))))
want = [kfd[int(i)] for i in sys.argv[1].split(",")] if len(sys.argv) > 1 else kfd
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
timeout 300 docker run --rm --name lyl-dsv41-gttdiag-order "${CTR_ARGS[@]}" "$IMAGE" -c "python3 $OUT/hip_order.py" > "$OUT/hip-order.txt" 2>&1
grep -q 'RESULT ok' "$OUT/hip-order.txt" && ORDER=ok || ORDER=MISMATCH
timeout 300 docker run --rm --name lyl-dsv41-gttdiag-own "${CTR_ARGS[@]}" -e UMBP_VMM_OWN_GPUS=visible -e HIP_VISIBLE_DEVICES=4,5 \
    -e CUDA_VISIBLE_DEVICES=4,5 -e LD_PRELOAD="$SO" "$IMAGE" -c "python3 $OUT/hip_order.py 4,5" > "$OUT/hip-own.txt" 2>&1
grep -q 'RESULT ok' "$OUT/hip-own.txt" && grep -aq 'own GPUs 4,5' "$OUT/hip-own.txt" && OWN=ok || OWN=FAILED
say "preflight: HIP order vs KFD order $ORDER; shim with own GPUs 4,5 -> $OWN ($(grep -a 'own GPUs\|^HIP\|RESULT\|rror' "$OUT/hip-own.txt" | cut -c1-200 | tr '\n' ';'))"
[[ $ORDER = ok ]] || say "WARNING: HIP order != KFD order (hip-order.txt); the shim maps HIP_VISIBLE_DEVICES by KFD order; GPU numbers below are KFD order"

# ---- one UMBP standalone server per container, as the kit's start_umbp runs it
# start_server NAME GPUS GB OWN(0|1)
start_server() {
    local name=$1 gpus=$2 gb=$3 own=$4 ownenv=
    [[ $own = 1 ]] && ownenv=UMBP_VMM_OWN_GPUS=visible
    docker rm -f "lyl-dsv41-gttdiag-$name" > /dev/null 2>&1
    rm -f "$UDIR/$name".*
    : > "$OUT/umbp-$name.log"
    timeout 120 docker run -d --name "lyl-dsv41-gttdiag-$name" "${CTR_ARGS[@]}" "$IMAGE" -c "
        P=\$(python3 -c 'import mori, os; print(os.path.dirname(mori.__file__))') && \
        HIP_VISIBLE_DEVICES=$gpus CUDA_VISIBLE_DEVICES=$gpus $ownenv \
        UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/$name.grpc.sock UMBP_DRAM_CAPACITY=$((gb * 1000000000)) \
        UMBP_DRAM_USE_HUGEPAGES=0 UMBP_SSD_ENABLED=0 MORI_UMBP_LOG_LEVEL=INFO LD_LIBRARY_PATH=\$P:\$LD_LIBRARY_PATH \
        LD_PRELOAD=$SO exec \$P/umbp_standalone_server unix:///umbp-host/umbp/$name.grpc.sock > $OUT/umbp-$name.log 2>&1" \
        > /dev/null || say "docker run of server $name failed"
    say "server $name: GPUs $gpus, $gb GB, UMBP_VMM_OWN_GPUS=${ownenv:+visible}"
}
# wait_server NAME TIMEOUT -> built | failed | listening-without-vmm-pool | died | timeout (the pool's own result)
wait_server() {
    local name=$1 lim=$2 t=0 log=$OUT/umbp-$1.log
    while (( t < lim )); do
        grep -aq 'umbp_vmm_pool\] pool of .* in HIP VMM host memory' "$log" && { echo built; return; }
        if grep -aq 'umbp_vmm_pool\] HIP VMM pool of .* failed' "$log"; then
            docker rm -f "lyl-dsv41-gttdiag-$name" > /dev/null 2>&1 # no anonymous fallback pool
            echo failed; return
        fi
        grep -aq 'StandaloneServer\] listening' "$log" && { echo listening-without-vmm-pool; return; }
        [[ "$(docker inspect -f '{{.State.Running}}' "lyl-dsv41-gttdiag-$name" 2> /dev/null)" = true ]] || { echo died; return; }
        sleep 2; t=$((t + 2))
    done
    echo timeout
}
pool_line() { grep -a 'umbp_vmm_pool\]' "$OUT/umbp-$1.log" | grep -av hipHostRegister | head -4 | cut -c23-260 | tr '\n' ';'; }
fail_chunk() { grep -aoE 'hipMemCreate of chunk [0-9]+/[0-9]+ on node [0-9]+ error [0-9-]+' "$OUT/umbp-$1.log" | head -1; }
# stop every server container, then wait until the GTT of all GPUs is back near the job's baseline
stop_all() {
    docker ps -a --format '{{.Names}}' | grep -E '^lyl-dsv41-gttdiag-' | xargs -r docker rm -f > /dev/null 2>&1
    local t=0
    while (( t < 180 )); do
        (( $(gtt_sum "$(snap_line)") <= BASESUM + 16 )) && break
        sleep 3; t=$((t + 3))
    done
    say "servers removed; GTT of all GPUs $(gtt_sum "$(snap_line)") GiB (baseline $BASESUM) after ${t}s"
}

snap base
B=$(snapget base)
BASESUM=$(gtt_sum "$B")
for i in $(seq 0 7); do (( $(fld "$B" gtt "$i") > 16 )) && say "WARNING: GPU$i already has $(fld "$B" gtt "$i") GiB GTT before any test (docker ps: $(docker ps --format '{{.Names}}' | tr '\n' ' '))"; done
RES1="T1 skipped" RES2="T2 skipped" RES3="T3 skipped" PATCH=untested CAP=undetermined
SUMMARY="preflight order=$ORDER own=$OWN; tests did not run"

# ---- T1: patched server on GPUs 4,5, T1_GB
if [[ $OWN != ok ]]; then
    PATCH="BROKEN(preflight)"; RES1="T1 skipped: shim preflight $OWN (hip-own.txt)"
elif [[ " $TESTS " = *" 1 "* ]] && budget_ok 600; then
    start_server t1 4,5 "$T1_GB" 1
    st=$(wait_server t1 400)
    snap t1-after
    A=$(snapget t1-after)
    pool=$(( T1_GB * 1000000000 >> 30 ))
    d0=$(( $(fld "$A" gtt 0) - $(fld "$B" gtt 0) )) d4=$(( $(fld "$A" gtt 4) - $(fld "$B" gtt 4) )) d5=$(( $(fld "$A" gtt 5) - $(fld "$B" gtt 5) ))
    f0=$(( $(fld "$B" free 0) - $(fld "$A" free 0) )) f1=$(( $(fld "$B" free 1) - $(fld "$A" free 1) ))
    if [[ $st = built ]] && (( d0 < 8 && d4 >= pool * 9 / 10 && f1 >= pool * 8 / 10 && f0 < pool / 5 )); then PATCH=works; else PATCH=NOT-working; fi
    RES1="T1 own GPUs 4,5 ${T1_GB}GB: $st; dGTT GPU0 +$d0 GPU4 +$d4 GPU5 +$d5 GiB (pool $pool), MemFree drop node0 $f0 node1 $f1 GiB -> patch $PATCH"
    say "$RES1"
    say "   t1 log: $(pool_line t1)"
    stop_all
    [[ $PATCH = works ]] || say "WARNING: the patch did not move the pool; T2 is then the same as T3"
fi
SUMMARY="patch $PATCH | $RES1"

# ---- T2 / T3: servers on GPUs 0,1 then 4,5, T2_GB each, sequentially; pair_test TAG OWN(1 = T2, 0 = T3)
pair_test() {
    local tag=$1 own=$2 a b t0 t1 m0 m4 fmin0 fmin1 line
    t0=$(date +%s)
    start_server "$tag-a" 0,1 "$T2_GB" "$own"
    a=$(wait_server "$tag-a" 400)
    snap "$tag-a"
    start_server "$tag-b" 4,5 "$T2_GB" "$own"
    b=$(wait_server "$tag-b" 400)
    t1=$(date +%s)
    snap "$tag-b"
    m0=$(gtt_max "$t0" "$t1" 0); m4=$(gtt_max "$t0" "$t1" 4)
    fmin0=$(free_min "$t0" "$t1" 0); fmin1=$(free_min "$t0" "$t1" 1)
    line="servers 0,1 then 4,5 x ${T2_GB}GB (own=$own): a=$a b=$b"
    [[ $a = failed ]] && line+=" a:($(fail_chunk "$tag-a"))"
    [[ $b = failed ]] && line+=" b:($(fail_chunk "$tag-b"))"
    line+="; peak GTT GPU0 $m0 GPU4 $m4 GiB (sum $((m0 + m4))); min MemFree node0 $fmin0 node1 $fmin1 GiB"
    say "$tag $line"
    say "   $tag-a log: $(pool_line "$tag-a")"
    say "   $tag-b log: $(pool_line "$tag-b")"
    stop_all
    PAIR_A=$a PAIR_B=$b PAIR_M0=$m0 PAIR_M4=$m4 PAIR_F1=$fmin1 PAIR_LINE=$line
}
if [[ " $TESTS " = *" 2 "* && $OWN = ok ]] && budget_ok 1000; then
    pair_test t2 1
    RES2="T2 $PAIR_LINE"
    if [[ $PATCH != works ]]; then
        CAP="undetermined (patch not working)"
    elif [[ $PAIR_A = built && $PAIR_B = built ]]; then
        CAP="PER-CARD (two pools, $((PAIR_M0 + PAIR_M4)) GiB created on GPU0+GPU4 > 1376: the patch lets pools scale; next limit = each NUMA node's memory)"
    elif [[ $PAIR_A = built && $PAIR_B = failed ]] && grep -aq 'error 2)' "$OUT/umbp-t2-b.log" && (( PAIR_F1 > 32 )); then
        CAP="GLOBAL (second pool hit error 2 at $((PAIR_M0 + PAIR_M4)) GiB created on GPU0+GPU4 while node1 still had $PAIR_F1 GiB free: only hugetlb pools raise the node total)"
    elif [[ $PAIR_A = built && $PAIR_B = failed ]]; then
        CAP="INCONCLUSIVE (second pool failed, but node1 MemFree fell to $PAIR_F1 GiB or the error was not 2)"
    else
        CAP="INCONCLUSIVE (first pool $PAIR_A)"
    fi
    say "VERDICT cap: $CAP"
fi
SUMMARY="cap $CAP | patch $PATCH | $RES1 | $RES2"
if [[ " $TESTS " = *" 3 "* ]] && budget_ok 1000; then
    pair_test t3 0
    RES3="T3(control, no patch) $PAIR_LINE"
fi
snap end
SUMMARY="cap $CAP | patch $PATCH | shim built in $SOBUILD, preflight order=$ORDER own=$OWN | $RES1 | $RES2 | $RES3 | $(( $(date +%s) - START ))s"
exit 0
