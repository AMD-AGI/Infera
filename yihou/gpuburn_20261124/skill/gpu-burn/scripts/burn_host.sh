#!/bin/bash
# Compatibility entry point for callers on the GPU host.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$here/gpuburn.sh" local "$@"
