#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Compatibility entrypoint; the primary skill owns the implementation.
set -eu
exec sh "${INFERA_REPO:?Set INFERA_REPO to the migrated Infera checkout}/agent_sys/tools/skill/agent-sys-kernel-forge/scripts/run_entrypoint.sh" "$@"
