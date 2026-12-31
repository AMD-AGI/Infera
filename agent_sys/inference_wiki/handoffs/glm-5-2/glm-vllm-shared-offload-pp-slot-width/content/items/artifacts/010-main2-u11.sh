#!/usr/bin/env bash
# main2-u11: u11-offload-pp-worker-bytes-main rebased onto main 8828834fb vs that main (wt/main2), nightly image with
# the trees' Python code synced in
# key: git -C ${WIKI_PATH_007} rev-parse HEAD
# key: git -C ${WIKI_PATH_010} rev-parse HEAD
# key: sha256sum ${WIKI_PATH_011}
BRANCH=u11-offload-pp-worker-bytes-main
TESTS=(tests/v1/core/test_kv_cache_utils.py tests/v1/core/test_kv_cache_planning.py tests/v1/kv_connector/unit/offloading_connector tests/v1/kv_offload/tiering)
. ${WIKI_PATH_011}
