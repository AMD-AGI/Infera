#!/usr/bin/env bash
# PTPC with #45800: real acceptance and correctness (smoke + 200-prompt probe + 16k x 64).
PROBE_N=200 LONGCTX_SPECS="16000:64" EVAL=0 exec bash ${WIKI_PATH_001} acc-ptpcfix 30 gate arm-C-prod-ptpcfix.env
