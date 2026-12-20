#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
python3 -I content/replay/replay.py
