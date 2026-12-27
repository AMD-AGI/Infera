#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Runs as `/bin/sh entry.sh`, cwd = the task zone. POSIX sh only.
set -eu
exec "${AGENT_SYS_DEMO_PYTHON:-python3}" "$AGENT_SYS_TASK_PACKAGE/assets/check_recomputed_parity.validator/check.py" produce
