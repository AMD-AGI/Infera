#!/bin/bash
# run_on_node.sh <local_script> : push a script to the cluster NFS and run it inside job $JOB (scheduler exec). Deletes nothing.
JOB=${JOB:?scheduler job id}; f=${1:?}; b=$(basename "$f")
cat "$f" | ssh -o ConnectTimeout=15 "${LOGIN_HOST:?}" "mkdir -p ${NFS_ROOT:?}/dsv41_decode_kf/node && cat > ${NFS_ROOT:?}/dsv41_decode_kf/node/$b"
bash "${REMOTE_SH:?}" "${NODE_EXEC:?} $JOB bash ${NFS_ROOT:?}/dsv41_decode_kf/node/$b"
