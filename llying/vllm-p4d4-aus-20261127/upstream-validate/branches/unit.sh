#!/usr/bin/env bash
# Unit tests and lint for the recipe's fork PR branches, each on the vLLM ROCm nightly of de7cf7f8 with the branch's
# whole diff from de7cf7f8 (its stacked base included) applied to the installed vllm; GPU tests run on this node.
# Lint: ruff 0.17.2 (vLLM's pinned version) check + format --check on the files each branch's own commits change.
set -uo pipefail
W=/perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127
U=/perf_apps/liyingli/bench_agentx/upstream
IMAGE=vllm/vllm-openai-rocm:nightly-rocm100-de7cf7f8cb5dc47d2e65207e0fabbe2c8f0d73b3
O=${OUT:-$W/results/branch-unit-$(date -u +%m%d%H%M)}; mkdir -p "$O"
log() { echo "$(date -u +%FT%TZ) $(hostname -s): $*" | tee -a "$O/summary.txt"; }
. "$W/site/env.sh"   # pull_image: anonymous retry when the stored Docker Hub token has expired
pull_image "$IMAGE" > "$O/pull.log" 2>&1 && pull_image python:3.12 >> "$O/pull.log" 2>&1 || { log "pull failed"; exit 1; }
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3 || true); [[ -n "$gid" ]] && gids+=(--group-add "$gid"); done
# name | worktree | base of the branch's own commits | test files
while IFS='|' read -r name wt base tests; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    git -C "$U/$wt" diff de7cf7f8c HEAD -- vllm > "$O/$name.vllm.diff"
    # "-nopatch": the branch's tests on the unpatched image (new cases are expected to fail there)
    [[ "$name" == *-nopatch ]] && : > "$O/$name.vllm.diff"
    files=$(git -C "$U/$wt" diff --name-only "$base" HEAD -- '*.py' | tr '\n' ' ')
    docker run --rm --device /dev/kfd --device /dev/dri "${gids[@]}" --security-opt seccomp=unconfined \
        -v "$U/$wt:/src:ro" -v "$O/$name.vllm.diff:/p.diff:ro" --entrypoint bash "$IMAGE" -c "
        SP=\$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')
        cd \$SP && { [ ! -s /p.diff ] || git apply --include='vllm/*' /p.diff; } || { echo 'APPLY FAILED'; exit 3; }
        pip install -q pytest pytest-asyncio tblib >/dev/null 2>&1; cp -r /src/tests /tmp/tests; cd /tmp
        python3 -m pytest -q -p no:cacheprovider $tests 2>&1 | tail -12" > "$O/$name.pytest.log" 2>&1
    log "$name pytest rc=$? $(tail -1 "$O/$name.pytest.log")"
    if [[ -n "$files" ]]; then
        docker run --rm -v "$U/$wt:/src:ro" --entrypoint bash python:3.12 -c "
            pip install -q ruff==0.17.2 >/dev/null 2>&1; cd /src && ruff check $files && ruff format --check $files" \
            > "$O/$name.lint.log" 2>&1
        log "$name lint rc=$? $(tail -1 "$O/$name.lint.log")"
    fi
done <<'LIST'
fork13-nopatch|vllm-fork13|de7cf7f8c|tests/v1/cudagraph/test_cudagraph_manager.py tests/distributed/test_aiter_ag_rs_gate.py
fork13-de7cf7f8|vllm-fork13|de7cf7f8c|tests/v1/cudagraph/test_cudagraph_manager.py tests/distributed/test_aiter_ag_rs_gate.py
fork12|vllm-fork12|a7ec12ed9|tests/models/deepseek_v32/test_rocm_mtp_draft_indexer_cache.py
fork15|vllm-fork15|ccc5b8f06|tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py tests/kernels/moe/test_naive_dp_ep_dbo.py
fork16|vllm-fork16|ac6c5df56|tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch.py tests/kernels/moe/test_naive_dp_ep_mxfp4_dispatch_pack.py tests/kernels/moe/test_naive_dp_ep_dbo.py
fork17|vllm-fork17|ccc5b8f06|tests/kernels/attention/test_rocm_triton_indexer_topk.py
LIST
log done
