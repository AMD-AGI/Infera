#!/usr/bin/env bash
# Exit-on-marker waiter for a mxqk run: returns when <R>/out/DONE or <R>/out/STOP exists, or the container
# yihou-dsv41-mxqk is gone; prints which, the lanes' rc and the tail of ctr.log. Run it in the background on the node.
# usage: bash wait_done.sh /data/yihou/dsv41_mxqk/<TAG>. Deletes nothing.
set -uo pipefail
R=${1:?run dir}; NAME=yihou-dsv41-mxqk
until [ -e "$R/out/DONE" ] || [ -e "$R/out/STOP" ] || ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; do sleep 20; done
if [ -e "$R/out/DONE" ]; then echo "MXQK DONE"; cat "$R/out/DONE"
elif [ -e "$R/out/STOP" ]; then echo "MXQK STOP: $(cat "$R/out/STOP")"
else echo "MXQK CONTAINER GONE without a marker"; fi
tail -5 "$R/out/ctr.log" 2>/dev/null
