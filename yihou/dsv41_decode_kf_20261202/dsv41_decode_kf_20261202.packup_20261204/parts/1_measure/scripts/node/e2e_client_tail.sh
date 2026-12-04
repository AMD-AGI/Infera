R=/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-v200mp-2p1d4-stickyp2-mr1024-m085d084
tail -c 3000 $R-c320/bench/client.log | tr '\r' '\n' | grep -v "^\s*$" | tail -6 | cut -c1-250
grep -a "Decode batch" $R/d0/server.log | tail -4 | cut -c1-200
