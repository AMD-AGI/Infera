#!/usr/bin/env bash
# build_image_8a13616_mc.sh (12-11, crusoe): Mooncake #4540 + #4541 on top of the existing engine image (no vLLM rebuild)
#   base  infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616 (docker-loaded from /shared_nfs/liyingli/images/<base>.tar if absent)
#   layer scripts/mc4540/Dockerfile: Mooncake v0.3.14 source + mc4540/patches (the GLM team's v0.3.14 backports of
#         Mooncake#4540 MC_RDMA_WRITE_PREFER_DEST_NIC and #4541 MC_IB_TIMEOUT, as in their image infera-vllm:v0340-0c5e5e89),
#         built for this image's Python 3.14 and gfx950 (USE_HIP, USE_HIP_DMABUF, ENABLE_MULTI_PROTOCOL), installed over
#         the pip mooncake/engine.so. The build container needs network (apt, github clone, cmake FetchContent), like the
#         GLM build: plain `docker build` on the default bridge network.
#   tag   infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616-mc4540 -> /shared_nfs/liyingli/images/<tag>.tar (+ .info, .sitepkg)
# Checks: (1) no GPU: the knob strings in the new engine.so, ldd, `import mooncake.engine`; (2) GPU: the kit's image
# self-check verify_vllm_dsv41_image.sh; (3) log only: a one-node RDMA loopback write GPU->GPU (GEM + dma-buf, 1 GiB, the
# P8D8 Mooncake env incl. MC_RDMA_WRITE_PREFER_DEST_NIC=1 MC_IB_TIMEOUT=18) with ionic retx/seq_err/ack-timeout deltas.
# Runs ON a compute node from scripts/build_image_8a13616_mc.sbatch. Last line: "MCBUILD ok ..." or "MCBUILD FAILED: ...".
set -uo pipefail
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/env.sh
BASE_TAG=${BASE_TAG:-infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616}
BASE_TAR=${BASE_TAR:-/shared_nfs/liyingli/images/${BASE_TAG//[:\/]/_}.tar}
TAG=${TAG:-$BASE_TAG-mc4540}
TAR=${TAR:-/shared_nfs/liyingli/images/${TAG//[:\/]/_}.tar}
MCDIR=${MCDIR:-$W/scripts/mc4540}          # Dockerfile + build_mooncake_v0314.sh + patches/ (the sbatch passes a frozen copy)
HELPERS=${HELPERS:-$W/scripts}             # xnode_mc.py, ionic_counters.sh
OUT=${OUT:-$W/logs/mcbuild-manual-$$}
GPU=${HIP_VISIBLE_DEVICES:-0}
mkdir -p "$OUT"
fail() { echo "MCBUILD FAILED: $*"; exit 1; }
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [[ -n "$gid" ]] && gids+=(--group-add "$gid"); done
gpu_run() { timeout "${GPU_RUN_TIMEOUT:-900}" docker run --rm --network none --device /dev/kfd --device /dev/dri "${gids[@]}" -e HIP_VISIBLE_DEVICES="$GPU" "$@"; }
echo "$(ts) build $TAG on $(hostname -s): base $BASE_TAG, recipe $MCDIR, GPU $GPU, out $OUT"
(cd "$MCDIR" && sha256sum Dockerfile build_mooncake_v0314.sh patches/*.diff) | sed 's/^/  /'

# 1) base image on this node
if ! docker image inspect "$BASE_TAG" > /dev/null 2>&1; then
    [[ -s "$BASE_TAR" ]] || fail "base $BASE_TAG not on node and no $BASE_TAR"
    echo "$(ts) docker load $BASE_TAR"
    timeout 2400 docker load -q -i "$BASE_TAR" || fail "docker load of $BASE_TAR failed"
fi
base_id=$(docker image inspect -f '{{.Id}}' "$BASE_TAG") || fail "base $BASE_TAG missing after load"
echo "$(ts) base $BASE_TAG $base_id"

# 2) docker build (network on: apt + github + FetchContent). The image tag is only set on success.
if docker image inspect "$TAG" > /dev/null 2>&1 && [[ "${REBUILD:-0}" != 1 ]]; then
    echo "$(ts) $TAG already on this node: skipping the build (REBUILD=1 to force)"
else
    ctx=$(mktemp -d /tmp/lyl-mc4540-ctx.XXXXXX)
    trap 'rm -rf "$ctx"' EXIT
    cp -r "$MCDIR"/Dockerfile "$MCDIR"/build_mooncake_v0314.sh "$MCDIR"/patches "$ctx/" || fail "cannot stage the build context"
    echo "$(ts) docker build (log: $OUT/docker-build.log)"
    DOCKER_BUILDKIT=1 timeout "${BUILD_TIMEOUT:-7200}" docker build --progress=plain --build-arg BASE_IMAGE="$BASE_TAG" \
        -t "$TAG" "$ctx" > "$OUT/docker-build.log" 2>&1
    rc=$?
    grep -aE '\[mc-build\]' "$OUT/docker-build.log" | sed 's/^#[0-9]* *[0-9.]* */  /' | cut -c1-400
    if ((rc != 0)); then
        tail -40 "$OUT/docker-build.log" | sed 's/^/  | /'
        why=$(grep -aE '\[mc-build\] ERROR' "$OUT/docker-build.log" | tail -1 | sed 's/.*\[mc-build\] //' | cut -c1-200)
        fail "docker build rc=$rc${why:+: $why} (log $OUT/docker-build.log)"
    fi
fi
docker run --rm --network none --entrypoint cat "$TAG" /opt/infera/BUILD_INFO | sed 's/^/  /'

# 3) no-GPU checks in the final image (network off): knobs, backup, ldd, import
chk=$(timeout 600 docker run --rm --network none --entrypoint bash "$TAG" -c '
set -e
d=$(python3 -c "import mooncake, os; print(os.path.dirname(mooncake.__file__))")
so=$d/engine.so
for k in MC_RDMA_WRITE_PREFER_DEST_NIC MC_IB_TIMEOUT MC_ENABLE_DEST_DEVICE_AFFINITY MC_DISABLE_HIP MC_CUSTOM_TOPO_JSON MC_IB_TC MC_ENABLE_DEST_LOCAL_RAIL; do
    grep -qa "$k" "$so" && echo "knows $k" || echo "lacks $k"; done
[ -f "$so.pypi-0.3.14" ] && echo "pip backup present" || echo "pip backup MISSING"
m=$(ldd "$so" | grep -c "not found" || true); echo "ldd unresolved $m"
python3 -c "import mooncake.engine; from mooncake.engine import TransferEngine; print(\"import ok\", mooncake.engine.__file__)"
' 2>&1)
echo "$chk" | sed 's/^/  check: /'
grep -qx "knows MC_RDMA_WRITE_PREFER_DEST_NIC" <<<"$chk" || fail "new engine.so lacks MC_RDMA_WRITE_PREFER_DEST_NIC"
grep -qx "knows MC_IB_TIMEOUT" <<<"$chk" || fail "new engine.so lacks MC_IB_TIMEOUT"
grep -qx "ldd unresolved 0" <<<"$chk" || fail "engine.so has unresolved libs"
grep -q "^import ok" <<<"$chk" || fail "python3 -c 'import mooncake.engine' failed"
knobs=$(grep -E '^(knows|lacks) ' <<<"$chk" | sed 's/^knows /+/; s/^lacks /-/' | sed 's/MC_//' | paste -sd, -)
echo "$(ts) no-GPU checks OK ($knobs)"

# 4) GPU self-check of the kit (Mooncake connector patches, GEM allocator, Mooncake dma-buf, imports, DSv4.1 parse)
gpu_run --entrypoint bash "$TAG" /opt/infera/verify_vllm_dsv41_image.sh > "$OUT/verify.log" 2>&1
tail -1 "$OUT/verify.log" | grep -q "VERIFY OK" || { tail -15 "$OUT/verify.log" | sed 's/^/  | /'; fail "GPU self-check (verify_vllm_dsv41_image.sh) failed (log $OUT/verify.log)"; }
echo "$(ts) GPU self-check OK"

# 5) log only: one-node RDMA loopback GPU -> GPU on ionic_<GPU> with the P8D8 Mooncake env of the patched build.
#    Target and initiator are two processes on the same GPU; same flags as the kit's engine containers (no --privileged).
loop="not run"
nic=ionic_$GPU; [[ -e /sys/class/infiniband/$nic ]] || nic=$(ls /sys/class/infiniband 2>/dev/null | grep -m1 '^ionic_')
ip=$(ip -o -4 route get 8.8.8.8 2>/dev/null | awk '{for (i = 1; i < NF; i++) if ($i == "src") print $(i + 1)}')
if [[ -n "$nic" && -n "$ip" && -e /dev/infiniband ]]; then
    L=$OUT/loop; mkdir -p "$L/rdv" && chmod 777 "$L" "$L/rdv"
    cp "$HELPERS/xnode_mc.py" "$L/" && cp "$HELPERS/ionic_counters.sh" "$L/"
    printf '{"cuda:0": [["%s"], []], "cpu:0": [["%s"], []], "cpu:1": [["%s"], []]}\n' "$nic" "$nic" "$nic" > "$L/topo.json"
    bash "$L/ionic_counters.sh" > "$L/counters-before.txt" 2>/dev/null
    GEM=/usr/local/lib/libhip_gem_alloc.so
    timeout 420 docker run --rm --network host --ipc host --shm-size 8g --device /dev/kfd --device /dev/dri \
        --device /dev/infiniband "${gids[@]}" --cap-add IPC_LOCK --security-opt seccomp=unconfined \
        --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 -v "$L:$L" \
        -e HIP_VISIBLE_DEVICES="$GPU" -e MC_GID_INDEX="${MC_GID_INDEX:-1}" -e MC_DISABLE_HIP=1 -e MC_DISABLE_HIP_TRANSPORT=1 \
        -e MC_MAX_MR_SIZE=1073741824 -e MC_RDMA_NOTIFY_ENABLED=0 -e MC_CUSTOM_TOPO_JSON="$L/topo.json" \
        -e MC_RDMA_WRITE_PREFER_DEST_NIC=1 -e MC_IB_TIMEOUT=18 \
        -e INFERA_AMD_GEM_ALLOCATOR=$GEM -e LD_PRELOAD=$GEM -e MOONCAKE_DISABLE_HIP_DMABUF=0 -e MC_HIP_KFD_PIN_FIX=0 \
        --entrypoint bash "$TAG" -c "
python3 $L/xnode_mc.py target --tag loop --rdv $L/rdv --stop stop-loop --ip $ip --port 17941 --devices $nic --mem gpu --timeout 300 > $L/target.log 2>&1 &
python3 $L/xnode_mc.py init --tag loop --rdv $L/rdv --ip $ip --port 17991 --devices $nic --mem gpu --seconds 5 --out $L/res.json > $L/init.log 2>&1
touch $L/rdv/stop-loop; wait" > "$L/docker.log" 2>&1
    bash "$L/ionic_counters.sh" > "$L/counters-after.txt" 2>/dev/null
    errs=$(python3 - "$L/counters-before.txt" "$L/counters-after.txt" <<'EOF'
import re, sys
rd = lambda p: {(l.split()[0], l.split()[1]): int(l.split()[2]) for l in open(p) if len(l.split()) == 3}
b, a = rd(sys.argv[1]), rd(sys.argv[2])
d = {k: v - b.get(k, 0) for k, v in a.items() if re.search(r"retx|seq_err|ack_timeout|rnr|nak|drop|discard", k[1]) and v - b.get(k, 0) > 0}
print(" ".join(f"{n}:{c}+{v}" for (n, c), v in sorted(d.items())) or "none")
EOF
)
    gbs=$(python3 - "$L/res.json" <<'EOF' 2>/dev/null
import json, sys
r = json.load(open(sys.argv[1]))
print(f"{r.get('gb_s')}GB/s verified={r.get('verified')} rx={r.get('rx_top')} tx={r.get('tx_top')} reason={r.get('reason')}")
EOF
)
    loop="$nic ${gbs:-no result (see $L)}; counter deltas: $errs"
else
    loop="skipped (nic='$nic' ip='$ip' /dev/infiniband $([[ -e /dev/infiniband ]] && echo present || echo absent))"
fi
echo "$(ts) RDMA loopback (log only): $loop"

# 6) save + .info/.sitepkg like the base
sp=$(docker run --rm --network none --entrypoint python3 "$TAG" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
[[ "$sp" == /usr/local/lib/python3.*/dist-packages ]] || fail "unexpected site-packages '$sp'"
if [[ ! -s "$TAR" || "${REBUILD:-0}" == 1 ]]; then
    timeout 2400 docker save -o "$TAR.part" "$TAG" && mv "$TAR.part" "$TAR" || { rm -f "$TAR.part"; fail "docker save failed"; }
fi
echo "$sp" > "$TAR.sitepkg"
{ echo "tag $TAG"; echo "base $BASE_TAG $base_id"
  docker run --rm --entrypoint cat "$TAG" /opt/infera/BUILD_INFO
  echo "mooncake recipe: $(cd "$MCDIR" && sha256sum Dockerfile build_mooncake_v0314.sh patches/*.diff | awk '{printf "%s=%s ", $2, substr($1, 1, 12)}')"
  grep -aE '\[mc-build\] (Mooncake|applied|built|MC knobs|engine.so has|base mooncake|python)' "$OUT/docker-build.log" 2>/dev/null | sed 's/^#[0-9]* *[0-9.]* *//'
  echo "knobs $knobs"; echo "rdma loopback $loop"
  echo "env for P8D8: MC_RDMA_WRITE_PREFER_DEST_NIC=1 MC_IB_TIMEOUT=18 (+ kit leg.sh: MC_DISABLE_HIP=1 MC_RDMA_NOTIFY_ENABLED=0 MC_MAX_MR_SIZE=1073741824 MC_GID_INDEX=1, per-GPU topology)"
  echo "site-packages $sp"; echo "built $(ts) on $(hostname -s)"; } > "$TAR.info"
echo "$(ts) saved $TAR ($(du -h "$TAR" | cut -f1))"
echo "MCBUILD ok $TAG $TAR knobs[$knobs] loop[$loop]"
