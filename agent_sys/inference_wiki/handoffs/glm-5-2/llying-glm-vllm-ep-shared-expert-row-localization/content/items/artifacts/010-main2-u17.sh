#!/usr/bin/env bash
# main2-u17: u17-aiter-fused-shared-ep-main (on main 8828834fb) vs that main (wt/main2), nightly image with the trees'
# Python code synced in
# key: git -C ${WIKI_PATH_004} rev-parse HEAD
# key: git -C ${WIKI_PATH_005} rev-parse HEAD
# key: sha256sum ${WIKI_PATH_009}
BRANCH=u17-aiter-fused-shared-ep-main
TESTS=(tests/kernels/moe/test_rocm_aiter_topk.py tests/model_executor/layers/test_fused_shared_expert.py tests/kernels/moe/test_naive_dp_ep_dbo.py tests/quantization/test_online_shared_expert_fusion.py)
PER_FILE=1
. ${WIKI_PATH_009}
