#!/usr/bin/env bash
# Run a snapshot of item_v2.sh: a queue item must never read the shared script while it is being edited (an NFS
# replace mid-read ends the reader with "Stale file handle"). Edit item_v2.sh freely; running items keep their copy.
s=$(mktemp /tmp/item.XXXXXX.sh) && cp /home/liyingli/bench_agentx/sglang-main-20261203/scripts/item_v2.sh "$s" && exec bash "$s" "$@"
