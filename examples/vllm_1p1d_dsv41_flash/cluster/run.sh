#!/usr/bin/env bash
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
# what: subcommand dispatch shared by the cluster wrappers (they export the site values, then exec this).
set -euo pipefail
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cmd="${1:-}"; shift || true
vars=(PREFILL_NODE PREFILL_IP INFERA_IMAGE MODEL_MOUNT RDMA_IB_DEVICES)
[ "$cmd" = agentx ] && vars+=(INFERENCEX_DIR AGENTX_HF_HOME AGENTX_RUNTIME_DIR)
for v in "${vars[@]}"; do
  case "${!v:-}" in *"<"*">"*) echo "[dsv41] ERROR: $v is still the placeholder '${!v}' — fill it in ${KIT_WRAPPER:-your cluster wrapper} or export it" >&2; exit 1 ;; esac
done
case "$cmd" in
  up)       exec bash "$KIT/engine/up.sh" ;;
  smoke)    exec bash "$KIT/engine/smoke.sh" ;;
  accuracy) exec bash "$KIT/engine/accuracy.sh" ;;
  golden)   exec bash "$KIT/engine/golden.sh" golden ;;
  block)    exec bash "$KIT/engine/golden.sh" block ;;
  agentx)   [ $# -gt 0 ] || set -- 384; rc=0; for c in "$@"; do bash "$KIT/engine/agentx.sh" "$c" || rc=1; done; exit $rc ;;
  down)     exec bash "$KIT/engine/down.sh" ;;
  *) echo "usage: $(basename "$0") up | smoke | accuracy | golden | block | agentx CONC... | down" >&2; exit 1 ;;
esac
