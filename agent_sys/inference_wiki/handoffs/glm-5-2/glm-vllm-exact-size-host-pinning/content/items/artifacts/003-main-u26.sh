#!/usr/bin/env bash
# main-u26: u26-rocm-exact-pin-main vs vLLM main (wt/main), nightly image with the trees' Python code synced in
# key: git -C ${WIKI_PATH_004} rev-parse HEAD
# key: git -C ${WIKI_PATH_005} rev-parse HEAD
# key: sha256sum ${WIKI_PATH_006}
BRANCH=u26-rocm-exact-pin-main
TESTS=(tests/v1/kv_offload/cpu)
. ${WIKI_PATH_006}
