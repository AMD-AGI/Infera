#!/usr/bin/env bash
# Unit tests and lint for the recipe's fork PR branches, each on the vLLM ROCm nightly of de7cf7f8 with the branch's
# whole diff from de7cf7f8 (its stacked base included) applied to the installed vllm; GPU tests run on this node.
# Lint: ruff 0.17.2 (vLLM's pinned version) check + format --check on the files each branch's own commits change.
set -uo pipefail
W=/perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127
U=/perf_apps/liyingli/bench_agentx/upstream
# UNIT_IMAGE / UNIT_DIFF_BASE: another nightly, and the commit the branches' own changes start from.
IMAGE=${UNIT_IMAGE:-vllm/vllm-openai-rocm:nightly-rocm100-de7cf7f8cb5dc47d2e65207e0fabbe2c8f0d73b3}
O=${OUT:-$W/results/branch-unit-$(date -u +%m%d%H%M)}; mkdir -p "$O"
log() { echo "$(date -u +%FT%TZ) $(hostname -s): $*" | tee -a "$O/summary.txt"; }
. "$W/site/env.sh"   # pull_image: anonymous retry when the stored Docker Hub token has expired
pull_image "$IMAGE" > "$O/pull.log" 2>&1 && pull_image python:3.12 >> "$O/pull.log" 2>&1 || { log "pull failed"; exit 1; }
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3 || true); [[ -n "$gid" ]] && gids+=(--group-add "$gid"); done
# name | worktree | base of the branch's own commits | test files
while IFS='|' read -r -u 3 name wt base tests; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    [[ -z "${ONLY:-}" || " $ONLY " == *" $name "* ]] || continue   # ONLY="a b": run just these items
    git -C "$U/$wt" diff "${UNIT_DIFF_BASE:-de7cf7f8c}" HEAD -- vllm > "$O/$name.vllm.diff"
    # "-nopatch": the branch's tests on the unpatched image (new cases are expected to fail there)
    [[ "$name" == *-nopatch ]] && : > "$O/$name.vllm.diff"
    files=$(git -C "$U/$wt" diff --name-only "$base" HEAD -- '*.py' | tr '\n' ' ')
    [[ -n "${tests// /}" ]] && docker run --rm --device /dev/kfd --device /dev/dri "${gids[@]}" --security-opt seccomp=unconfined \
        -v "$U/$wt:/src:ro" -v "$O/$name.vllm.diff:/p.diff:ro" --entrypoint bash "$IMAGE" -c "
        SP=\$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')
        cd \$SP && { [ ! -s /p.diff ] || git apply --include='vllm/*' /p.diff; } || { echo 'APPLY FAILED'; exit 3; }
        pip install -q pytest pytest-asyncio tblib >/dev/null 2>&1; cp -r /src/tests /tmp/tests; cd /tmp
        python3 -m pytest -q -p no:cacheprovider -rf --tb=short $tests 2>&1 | tail -60" < /dev/null > "$O/$name.pytest.log" 2>&1
    [[ -n "${tests// /}" ]] && log "$name pytest: $(grep -E "[0-9]+ (passed|failed)" "$O/$name.pytest.log" | tail -1)"
    if [[ -n "$files" ]]; then
        docker run --rm -v "$U/$wt:/src:ro" --entrypoint bash python:3.12 -c "
            pip install -q ruff==0.17.2 >/dev/null 2>&1; cd /src && ruff check --no-cache $files && ruff format --no-cache --check $files" \
            < /dev/null > "$O/$name.lint.log" 2>&1
        log "$name lint rc=$? $(tail -1 "$O/$name.lint.log")"
    fi
done 3<<'LIST'
fork13-nopatch|vllm-fork13|de7cf7f8c|tests/v1/cudagraph/test_cudagraph_manager.py tests/distributed/test_aiter_ag_rs_gate.py
fork13-de7cf7f8|vllm-fork13|de7cf7f8c|tests/v1/cudagraph/test_cudagraph_manager.py tests/distributed/test_aiter_ag_rs_gate.py
fork12|vllm-fork12|a7ec12ed9|tests/models/deepseek_v32/test_rocm_mtp_draft_indexer_cache.py
fork15|vllm-fork15|ccc5b8f06|tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py tests/kernels/moe/test_naive_dp_ep_dbo.py
fork16|vllm-fork16|ac6c5df56|tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch_pack.py tests/kernels/moe/test_naive_dp_ep_dbo.py
fork17|vllm-fork17|ccc5b8f06|tests/kernels/attention/test_rocm_triton_indexer_topk.py
fork13-upstream-lint|vllm-fork13-main|origin/main|
fork14-nopatch|vllm-fork14|de7cf7f8c|tests/utils_/test_pinned_memory.py tests/v1/kv_offload/cpu/test_gpu_worker.py tests/model_executor/model_loader/test_device_loading_context.py
fork14|vllm-fork14|de7cf7f8c|tests/utils_/test_pinned_memory.py tests/v1/kv_offload/cpu/test_gpu_worker.py tests/model_executor/model_loader/test_device_loading_context.py
fork11-nopatch|vllm-fork11|de7cf7f8c|tests/kernels/attention/test_rocm_aiter_mla_sparse_metadata_sync.py
fork11|vllm-fork11|de7cf7f8c|tests/kernels/attention/test_rocm_aiter_mla_sparse_metadata_sync.py
# on main (run with UNIT_IMAGE=<nightly of a commit whose copies match> UNIT_DIFF_BASE=<branch base>)
fork15-main|vllm-fork15-main|e9316b5bd7|tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py tests/kernels/moe/test_naive_dp_ep_dbo.py
fork16-main|vllm-fork16-main|e9316b5bd7|tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch_pack.py tests/kernels/moe/test_naive_dp_ep_dbo.py
fork16-main-nopatch|vllm-fork16-main|8aaf746bf|tests/kernels/moe/test_naive_dp_ep_dbo.py
fork13-main|vllm-fork13-main|origin/main|tests/v1/cudagraph/test_cudagraph_manager.py tests/distributed/test_aiter_ag_rs_gate.py
61985-fu|vllm-61985-fu|0c1634b03a|tests/v1/attention/test_rocm_draft_indexer_kv_dtype.py tests/v1/attention/test_rocm_paged_mxfp4_indexer_plan.py tests/model_executor/layers/test_mla_short_prefill_indexer.py
61985-fu-nopatch|vllm-61985-fu|0c1634b03a|tests/v1/attention/test_rocm_paged_mxfp4_indexer_plan.py tests/model_executor/layers/test_mla_short_prefill_indexer.py
LIST
# fork #13 on the nightly of its upstream base (217c2e30): unpatched and with the PR's three files
I2=vllm/vllm-openai-rocm:nightly-217c2e30eac02c272966b9606c5f3368fd4d08a2
P2=$U/vllm-fork13-217c2e30
if [[ -z "${ONLY:-}" || " $ONLY " == *" fork13-217c2e30 "* ]] && pull_image "$I2" >> "$O/pull.log" 2>&1; then
    SP2=$(docker run --rm --entrypoint python3 "$I2" -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))' < /dev/null)
    for arm in main pr; do
        m=(); [[ $arm == pr ]] && for x in vllm/forward_context.py vllm/v1/worker/gpu/cudagraph_utils.py vllm/distributed/device_communicators/cuda_communicator.py; do m+=(-v "$P2/$x:$SP2/$x:ro"); done
        docker run --rm -v "$P2/tests:/src-tests:ro" "${m[@]}" --entrypoint bash "$I2" -c \
            'pip install -q pytest pytest-asyncio tblib >/dev/null 2>&1; cp -r /src-tests /tmp/tests; cd /tmp &&
             python3 -m pytest -q -p no:cacheprovider -rf --tb=short tests/v1/cudagraph/test_cudagraph_manager.py tests/distributed/test_aiter_ag_rs_gate.py 2>&1 | tail -80' \
            < /dev/null > "$O/fork13-217c2e30-$arm.pytest.log" 2>&1
        log "fork13-217c2e30-$arm pytest: $(grep -E "[0-9]+ (passed|failed)" "$O/fork13-217c2e30-$arm.pytest.log" | tail -1)"
    done
fi
log done
