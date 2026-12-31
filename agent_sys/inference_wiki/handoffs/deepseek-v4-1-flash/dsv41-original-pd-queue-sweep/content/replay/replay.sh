#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
python3 -I -B content/replay/replay.py
