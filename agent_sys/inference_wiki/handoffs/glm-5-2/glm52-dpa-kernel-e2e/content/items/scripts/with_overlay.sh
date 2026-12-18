#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
set -euo pipefail

if [[ $# -lt 2 || ( "$1" != baseline && "$1" != candidate ) ]]; then
    echo "Usage: with_overlay.sh baseline|candidate COMMAND [ARG ...]" >&2
    exit 2
fi
mode=$1
shift
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
overlay_dir=$(cd -- "$script_dir/../overlay" && pwd)
enabled=0
[[ "$mode" == candidate ]] && enabled=1
export PYTHONPATH="$overlay_dir${PYTHONPATH:+:$PYTHONPATH}"
export INFERA_KERNEL_SPARSE=$enabled INFERA_KERNEL_INDEXER=$enabled INFERA_KERNEL_MOE=$enabled
export INFERA_KERNEL_CHECK=1
exec "$@"
