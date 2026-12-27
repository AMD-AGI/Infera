#!/usr/bin/env bash
# build_image_8a13616.sh (12-07, crusoe): the Infera engine layer on AMD's official DeepSeek-V4.1-Flash image
#   base  vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616 (vLLM branch dsv41f-amd-kernels @ 8a136163, 286 commits past
#         our nightly 9c1d45c2; amd_kernels routes, AITER 0.1.29.post1 / FlyDSL 0.5.0, MoRI 1.2.3.post1, Python 3.14)
#   layer the kit's deploy/docker/Dockerfile.vllm.dsv41 at kit commit 054985cc1e03 (the commit of our current image
#         infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2): 3 Mooncake connector patches (strict anchors), GEM KV
#         allocator, infera + its Rust router, the image self-check
#   tag   infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616, saved to /shared_nfs/liyingli/images/<tag>.tar
# Same steps as kit examples/vllm_1p1d_dsv41_flash/build_image.sh, except that the base comes in as a build arg and the
# build context is `git archive` of KIT_COMMIT (the kit worktree may be ahead of it; image-relevant paths have not changed
# since, checked 12-07). Then: the GPU self-check (verify_vllm_dsv41_image.sh), an import probe of our runtime patches
# (instr/*.py) against the new vLLM (log only), and the site-packages path for pipeline_cr.sh (<tar>.sitepkg).
# Runs ON a compute node (docker, a GPU for the self-check): from scripts/build_image_8a13616.sbatch or queue/K/005.
# Last line: "build ok <tag> <tar>" or "build FAILED: <why>".
set -uo pipefail
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/env.sh
NEW_BASE=${NEW_BASE:-vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616}
KIT_COMMIT=${KIT_COMMIT:-054985cc1e03}
TAG=${TAG:-infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616}
TAR=${TAR:-/shared_nfs/liyingli/images/${TAG//[:\/]/_}.tar}
GPU=${HIP_VISIBLE_DEVICES:-${PREFILL_GPUS%%,*}}; GPU=${GPU:-0}
fail() { echo "build FAILED: $*"; exit 1; }
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [[ -n "$gid" ]] && gids+=(--group-add "$gid"); done
gpu_run() { timeout "${GPU_RUN_TIMEOUT:-900}" docker run --rm --network none --device /dev/kfd --device /dev/dri "${gids[@]}" -e HIP_VISIBLE_DEVICES="$GPU" "$@"; }
echo "$(ts) build $TAG on $(hostname -s): base $NEW_BASE, kit $KIT_COMMIT, GPU $GPU"

if docker image inspect "$TAG" > /dev/null 2>&1; then
    echo "$(ts) $TAG already on this node: skipping the build"
else
    # 1) base images (docker pull with a timeout and the anonymous retry of env.sh's pull_image)
    for img in "$NEW_BASE" "$RUST_IMAGE"; do
        pull_image "$img" || fail "pull of $img failed"
    done
    digest=$(docker image inspect -f '{{range .RepoDigests}}{{println .}}{{end}}' "$NEW_BASE" | grep -m1 '^vllm/vllm-openai-rocm@sha256:')
    base_ref=$NEW_BASE${digest:+@${digest#*@}}
    echo "$(ts) base pulled: $base_ref"
    docker run --rm --network none --entrypoint python3 "$NEW_BASE" -c '
import importlib.util, sys, sysconfig, vllm
print("python", sys.version.split()[0], "purelib", sysconfig.get_paths()["purelib"], "vllm", vllm.__version__)
for m in ("aiter", "mori", "mooncake", "amd_kernels", "flydsl"):
    print(" ", m, "present" if importlib.util.find_spec(m) else "MISSING")' 2>&1 | sed 's/^/  base: /'

    # 2) build context = the kit at KIT_COMMIT (local git, no network; the kit is a full clone)
    ctx=$(mktemp -d /tmp/lyl-infera-ctx.XXXXXX)
    trap 'rm -rf "$ctx"' EXIT
    git -C "$REPO" archive "$KIT_COMMIT" | tar -x -C "$ctx" || fail "git archive $KIT_COMMIT failed"
    commit=$(git -C "$REPO" rev-parse --short=12 "$KIT_COMMIT")
    desc=$(git -C "$REPO" describe --tags --long --match 'v[0-9]*' "$KIT_COMMIT" 2>/dev/null || echo v0.0.0-0-g0)
    vbase=${desc%-*-g*}; vbase=${vbase#v}; n=${desc%-g*}; n=${n##*-}
    version="${vbase%.*}.$(( ${vbase##*.} + 1 )).dev$n"
    echo "$(ts) docker build: infera $version ($commit) on $base_ref"
    # Python 3.14: pip_install_missing.py installs only requirements absent from the base (fastapi, uvicorn, httpx, xxhash,
    # pyzmq, msgspec, msgpack, transformers, prometheus-client, nats-py); a missing cp314 wheel fails here, visibly.
    DOCKER_BUILDKIT=1 timeout "${BUILD_TIMEOUT:-5400}" docker build -f "$ctx/deploy/docker/Dockerfile.vllm.dsv41" \
        --build-arg VLLM_BASE_IMAGE="$base_ref" --build-arg RUST_IMAGE="$RUST_IMAGE" \
        --build-arg INFERA_VERSION="$version" --build-arg INFERA_COMMIT="$commit" \
        -t "$TAG" "$ctx" || fail "docker build failed (log above: a '[vllm-patch] ... expected 1 anchor' line = a kit patch no longer applies)"
fi
docker run --rm --entrypoint cat "$TAG" /opt/infera/BUILD_INFO | sed 's/^/  /'

# 3) GPU self-check: the three Mooncake patches, GEM allocator exports, Mooncake dma-buf, UMBP server, router, infera
#    imports, and a DSv4.1 P-leg command-line parse where both connector stacks must claim canonical KV.
gpu_run --entrypoint bash "$TAG" /opt/infera/verify_vllm_dsv41_image.sh 2>&1 | tee /dev/stderr | tail -1 | grep -q "VERIFY OK" \
    || fail "GPU self-check (verify_vllm_dsv41_image.sh) failed"
echo "$(ts) GPU self-check OK"

# 4) site-packages for the instr mounts (pipeline_cr.sh SP; 9c1d45c2 was python3.12)
sp=$(docker run --rm --network none --entrypoint python3 "$TAG" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
[[ "$sp" == /usr/local/lib/python3.*/dist-packages ]] || fail "unexpected site-packages '$sp'"
echo "$(ts) site-packages $sp"

# 5) import probe of our runtime patches against this vLLM (log only; the smoke run is the real test). Each module is
#    env-gated and logs "[<module>] ..." when it patches or refuses.
probe_env=(VPD_P_FP4_PASSTHROUGH=1 VPD_P_FP8_COMBINE=1 VPD_P_MOE_CHUNKS=3 VPD_P_MOE_CHUNK3=1 VPD_P_MOE_SHEXP_WINDOW=1
           VPD_P_SPF=1 VPD_P_SPF_LOOKAHEAD=1 VPD_P_SMLA_ROPE=1 AUX_STREAM_PRIORITY=1 VLLM_UVA_VMM=1
           VPD_STEPLOG_DIR=/tmp/steplog-probe VPD_D_TOPK1=1)
mods="vpd_steplog thp_off uva_vmm aux_prio p_fp4_passthrough mxfp4_quant_rt p_fp8_combine p_moe_chunk3 p_spf p_smla_rope d_topk_single"
margs=(); for m in $mods; do margs+=(-v "$W/instr/$m.py:$sp/$m.py:ro"); done
eargs=(); for e in "${probe_env[@]}"; do eargs+=(-e "$e"); done
echo "$(ts) instr import probe ($mods):"
gpu_run "${margs[@]}" "${eargs[@]}" --entrypoint python3 "$TAG" -c '
import importlib, sys
mods = sys.argv[1].split()
for m in mods:
    try:
        importlib.import_module(m); print(f"  import {m}: ok")
    except Exception as e:
        print(f"  import {m}: FAILED {type(e).__name__}: {e}")
for t in ("vllm.v1.worker.gpu.model_runner", "vllm.v1.worker.gpu.buffer_utils", "vllm.utils.torch_utils",
          "vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep",
          "vllm.distributed.device_communicators.all2all", "vllm.model_executor.layers.fused_moe.modular_kernel",
          "vllm.v1.core.sched.scheduler", "vllm.models.deepseek_v41.amd.rocm", "vllm.v1.engine.core",
          "vllm.model_executor.layers.fused_moe.router.dsv4_topk"):
    try:
        importlib.import_module(t); print(f"  target {t}: imported")
    except Exception as e:
        print(f"  target {t}: FAILED {type(e).__name__}: {e}")
' "$mods" 2>&1 | grep -aE '^  (import|target)|\[[a-z0-9_]+\]' | cut -c1-240 | sort | uniq -c | sed 's/^/  /'

# 6) save for the other nodes (pipeline_cr.sh loads <tar> when an arm sets IMAGE to this tag)
if [[ ! -s "$TAR" ]]; then
    mkdir -p "$(dirname "$TAR")"
    timeout 2400 docker save -o "$TAR.part" "$TAG" && mv "$TAR.part" "$TAR" || { rm -f "$TAR.part"; fail "docker save failed"; }
fi
echo "$sp" > "$TAR.sitepkg"
{ echo "tag $TAG"; echo "base $NEW_BASE $(docker image inspect -f '{{range .RepoDigests}}{{.}} {{end}}' "$NEW_BASE" 2>/dev/null)"
  echo "kit $KIT_COMMIT"; docker run --rm --entrypoint cat "$TAG" /opt/infera/BUILD_INFO; echo "site-packages $sp"
  echo "built $(ts) on $(hostname -s)"; } > "$TAR.info"
echo "$(ts) saved $TAR ($(du -h "$TAR" | cut -f1))"
echo "build ok $TAG $TAR"
