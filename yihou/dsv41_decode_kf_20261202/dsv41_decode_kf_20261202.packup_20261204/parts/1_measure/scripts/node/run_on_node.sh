#!/bin/bash
# run_on_node.sh <local_script> : push a script to crusoe NFS and run it inside job $JOB (spur exec). Deletes nothing.
JOB=${JOB:-377723}; f=${1:?}; b=$(basename "$f")
cat "$f" | ssh -o ConnectTimeout=15 spur005 "mkdir -p /shared_nfs/yihou/dsv41_decode_kf/node && cat > /shared_nfs/yihou/dsv41_decode_kf/node/$b"
bash ~/.claude/skills/machine-pool/scripts/spur_remote.sh "spur exec $JOB bash /shared_nfs/yihou/dsv41_decode_kf/node/$b"
