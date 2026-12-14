#!/bin/sh
# Moved: the agent_sys installer is agent_sys/install.sh (plugins from the
# marketplace `agent-sys`, instead of links in ~/.claude/skills). Same options.
here=$(cd "$(dirname "$0")" && pwd -P)
exec sh "$here/../../install.sh" "$@"
