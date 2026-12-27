#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
PKG="${AGENT_SYS_TASK_PACKAGE:-${AGENT_SYS_DEMO_PACKAGE:?neither package variable is set}}"
exec "${AGENT_SYS_DEMO_PYTHON:-python3}" "$PKG/assets/check_agentx_evidence_contract.validator/check.py"
