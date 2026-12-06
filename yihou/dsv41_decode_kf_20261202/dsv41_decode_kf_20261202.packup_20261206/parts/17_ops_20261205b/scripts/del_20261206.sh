#!/bin/bash
# User-approved 2026-12-06: delete 5 scratch items created by our workflow agents on 12-05. Literal paths only, no variables.
set -euo pipefail
rm -rf -- /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261205/parts/12_forge_overlay_e2e_0523/integration/nfs_overlays/overlay6_0523_idxoff/flydsl042
rm -f -- /dev/shm/yihou_decode_lines.txt
rm -f -- /dev/shm/yihou_decode_lines2.txt
rm -f -- /tmp/yihou_p12_big.txt
rm -f -- /tmp/yihou_dummy_ignore
echo DONE
