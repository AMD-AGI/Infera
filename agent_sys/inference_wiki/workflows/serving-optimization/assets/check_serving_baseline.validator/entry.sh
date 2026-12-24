#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu

asset_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python3 "$asset_dir/../lib/check_record.py"
