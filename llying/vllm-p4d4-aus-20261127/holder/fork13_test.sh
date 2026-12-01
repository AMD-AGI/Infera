#!/usr/bin/env bash
# Unit tests for the rewritten llying-001/vllm#13 (uniform-decode gate under MRV2) in the recipe image,
# with the changed files copied over the installed vllm. Output: results/fork13-test-<time>/.
set -uo pipefail
. /perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127/site/env.sh
SRC=/perf_apps/liyingli/bench_agentx/upstream/vllm-fork13
O=$W/results/fork13-test-$(date -u +%m%d%H%M); mkdir -p "$O"
IMG=$(docker images --format '{{.Repository}}:{{.Tag}}' | grep -E '^infera-vllm-glm52:pr-' | head -1)
[[ -n "$IMG" ]] || IMG=infera-vllm:nightly-de7cf7f8-C1
docker image inspect "$IMG" > /dev/null 2>&1 || bash "$W/docker/build.sh" series-C1.txt infera-vllm:nightly-de7cf7f8-C1 > "$O/build.log" 2>&1
echo "image $IMG commit $(git -C "$SRC" rev-parse --short HEAD)" > "$O/summary.txt"
run() {   # run SRC_DIR LABEL: copy that tree's changed files over the installed vllm, run the two test files
docker run --rm -v "$1:/src:ro" --entrypoint bash "$IMG" -c '
SP=$(python3 -c "import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))")
for f in vllm/forward_context.py vllm/v1/worker/gpu/cudagraph_utils.py vllm/distributed/device_communicators/cuda_communicator.py; do cp /src/$f $SP/$f; done
pip install -q pytest pytest-asyncio >/dev/null 2>&1; cp -r /src/tests /tmp/tests; cd /tmp
python3 -m pytest -q -p no:cacheprovider tests/v1/cudagraph/test_cudagraph_manager.py tests/distributed/test_aiter_ag_rs_gate.py 2>&1 | tail -15' > "$O/pytest-$2.log" 2>&1
echo "$2 rc=$? $(tail -1 "$O/pytest-$2.log")" | tee -a "$O/summary.txt"
}
run "$SRC" de7cf7f8
run /perf_apps/liyingli/bench_agentx/upstream/vllm-fork13-main main
echo "rc=done" >> "$O/summary.txt"
