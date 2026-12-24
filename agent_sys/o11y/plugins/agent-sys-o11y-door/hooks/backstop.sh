#!/bin/sh
# Fast path for ordinary sessions. Python verifies the grant or active child membership.
case "${AGENT_SYS_DISABLED:-}" in
  ''|0|[fF][aA][lL][sS][eE]|[nN][oO]|[oO][fF][fF]) ;;
  *) exit 0 ;;
esac
sid=${CLAUDE_CODE_SESSION_ID:-}
[ -n "$sid" ] || exit 0
prefix=${AGENT_SYS_HOME:-${HOME:?}/.infera_agent_sys}
[ -f "$prefix/state/activation/$sid.json" ] || [ -f "$prefix/state/o11y/sessions/$sid.json" ] || exit 0
here=$(cd "$(dirname "$0")/.." && pwd)
exec "$here/bin/py" "$here/hooks/ledger_backstop.py"
