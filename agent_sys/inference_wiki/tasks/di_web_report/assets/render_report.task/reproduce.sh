#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
items=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
out="${1:?pass the report output directory}"
python3 "$items/script/render.py" "$items/result/evidence.json" "$out"
