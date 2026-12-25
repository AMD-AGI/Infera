#!/bin/sh
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
# Compatibility entrypoint. The maintained skill owns the implementation.
set -eu
exec sh "${INFERA_REPO:?Set INFERA_REPO to your Infera checkout}/agent_sys/tools/skill/agent-sys-kernel-forge/scripts/run_entrypoint.sh" "$@"
