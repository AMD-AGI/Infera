#!/usr/bin/env bash
# secret_scan.sh <dir>: the brief's regex scan plus a wider set; prints matching FILE NAMES only, never values.
# Token prefixes are assembled from pieces so this script does not match itself.
set -euo pipefail
D=${1:?dir}
G="gh""p_"; H="hf""_"; AK="AK""IA"; PK="BEGIN (RSA|OPENSSH) PRI""VATE"
BRIEF="(${G}|${H}[A-Za-z0-9]{20}|${PK}|${AK}[0-9A-Z]{16})"
WIDE="(sk""-ant-[A-Za-z0-9_-]{10}|github""_pat_[A-Za-z0-9_]{20}|gh""o_[A-Za-z0-9]{20}|xo""x[bp]-[A-Za-z0-9-]{10}|ANTHROPIC_API_KEY=[^ \$\"]{8}|BEGIN [A-Z ]*PRI""VATE KEY|\bak""-[A-Za-z0-9]{20})"
echo "brief pattern hits:"; grep -rIlE "$BRIEF" "$D" || true
echo "brief count: $(grep -rIlE "$BRIEF" "$D" | wc -l)"
echo "wide pattern hits:"; grep -rIlE "$WIDE" "$D" || true
echo "wide count: $(grep -rIlE "$WIDE" "$D" | wc -l)"
