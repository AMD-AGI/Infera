#!/bin/bash
# Run or observe a timed AMD GPU hardware stress experiment.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec python3 -B "$here/stress_host.py" "$@"
