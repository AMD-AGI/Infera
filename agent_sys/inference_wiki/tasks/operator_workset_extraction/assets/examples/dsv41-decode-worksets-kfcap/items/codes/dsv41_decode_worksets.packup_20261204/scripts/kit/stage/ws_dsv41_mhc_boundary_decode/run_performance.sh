#!/bin/sh
# PROTECTED independent instrument: performance of dsv41_mhc_boundary_decode on the FULL case set (every graph bucket of both bins).
# usage: ./run_performance.sh [--impl PATH] [--json OUT] [--shape CASE_ID=<id>]   (default impl = production baseline)
HERE=$(cd "$(dirname "$0")" && pwd)
exec python3 -P "$HERE/operators/dsv41_mhc_boundary_decode/scripts/forge_driver.py" --set full --bench-mode "$@"
