# Trigger a D-engine torch profile (all DP ranks) in the steady window. Deletes nothing.
R=/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-v200mp-2p1d4-stickyp2-mr1024-m085d084
O=/tmp/prof/d_$(date -u +%H%M%S)
grep -a "Decode batch" $R/d0/server.log | tail -4 | cut -c1-260
date -u +%FT%TZ
curl -s -m 600 -X POST http://127.0.0.1:6200/start_profile -H 'Content-Type: application/json' \
  -d "{\"output_dir\": \"$O\", \"num_steps\": \"${NS:-10}\", \"activities\": [\"CPU\", \"GPU\"], \"profile_prefix\": \"d0\"}"
echo; date -u +%FT%TZ
grep -a "Decode batch" $R/d0/server.log | tail -4 | cut -c1-260
L=/mnt/m2m_nobackup/yihou/dsv41_sgl/s16-v200mp-2p1d4-stickyp2-mr1024-m085d084/d0/tmp$(echo $O | sed 's|^/tmp||'); echo $L; ls -la $L 2>&1 | head
