#!/usr/bin/env bash
# Repeated cold long-prefix correctness through the router (cold_prefix.py), against the stack engine/up.sh started.
# COLD_LENGTHS / COLD_REPEATS / COLD_PAR: see cold_prefix.py.
set -euo pipefail
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=common.sh
source "$KIT/engine/common.sh"
load_run
python3 "$KIT/engine/cold_prefix.py" "$ROUTER_URL" "$SERVED_MODEL" "$RUN_DIR/cold"
