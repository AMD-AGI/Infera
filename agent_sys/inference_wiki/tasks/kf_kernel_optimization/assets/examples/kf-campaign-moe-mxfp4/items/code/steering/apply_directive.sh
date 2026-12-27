#!/usr/bin/env bash
# Inject an operator directive into a STOPPED KernelForge campaign (run before --resume):
# backs up run_state.json, sets active_hypothesis to the directive text and the stall counter to 3, so
# the next session starts with a supervisor review and the directive in the long-horizon header.
# Usage: apply_directive.sh <campaign> <directive.md>
# (Copy of the script used on 2026-10-22 for the roofline directive; workspace root now ${KF_WORK}.)
set -euo pipefail
: "${KF_WORK:?set KF_WORK to the workspace holding campaigns/}"
C=$1 DIR=$2
S=$KF_WORK/campaigns/$C/forge_experiments/run_state.json
[[ -f "$S" ]] || { echo "no run_state for $C"; exit 1; }
cp -a "$S" "$S.backup-$(date -u +%Y%m%dT%H%MZ)"
python3 - "$S" "$DIR" <<'EOF'
import json, sys
p, d = sys.argv[1], sys.argv[2]
s = json.load(open(p))
s["active_hypothesis"] = open(d).read().strip()
s.setdefault("stall", {})["no_improvement_iters"] = 3
json.dump(s, open(p, "w"), indent=1)
print("applied:", len(s["active_hypothesis"]), "chars; stall", s["stall"])
EOF
# After resume, confirm: grep -a "supervisor\] intervening" <newest forge log>
