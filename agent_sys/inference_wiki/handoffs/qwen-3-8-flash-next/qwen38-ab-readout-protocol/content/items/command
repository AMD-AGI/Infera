#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu
content=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
exec "${PYTHON:-python3}" "$content/items/code/check.py" "$content"
