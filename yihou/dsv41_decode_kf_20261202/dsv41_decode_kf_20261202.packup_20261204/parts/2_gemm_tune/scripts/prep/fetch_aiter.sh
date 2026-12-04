#!/bin/bash
# fetch files from ROCm/aiter at 581579ab into prep/aiter_src (read-only research copy)
cd "$(dirname "$0")/aiter_src" || exit 1
for p in "$@"; do mkdir -p "$(dirname "$p")"; gh api "repos/ROCm/aiter/contents/$p?ref=581579ab51ca26ddd4a08a6aa6aa983a78aaf276" -H "Accept: application/vnd.github.raw" > "$p" && wc -l "$p"; done
