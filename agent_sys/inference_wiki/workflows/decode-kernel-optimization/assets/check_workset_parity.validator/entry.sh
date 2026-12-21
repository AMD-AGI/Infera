#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Validator body: cwd is a fresh zone with inputs.json, args.json, materials.json.
set -eu
PKG="${AGENT_SYS_TASK_PACKAGE:-${AGENT_SYS_DEMO_PACKAGE:?neither package variable is set}}"
exec "${AGENT_SYS_DEMO_PYTHON:-python3}" "$PKG/assets/lib/handoff_check.py"
