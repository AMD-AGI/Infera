#!/bin/sh
# Install agent_sys for Claude Code from this checkout: the marketplace `agent-sys`
# and its plugins (skills, entry skills, kernel registry, o11y), the o11y runtime,
# then the post-install steps. `sh agent_sys/install.sh -h` lists the options;
# tools/install/install.py is the installer.
here=$(cd "$(dirname "$0")" && pwd -P)
exec python3 "$here/tools/install/install.py" "$@"
