# LARGE_FILES - part 9 (not copied: > 4 MB, or logs > 1 MB). sha256 from the file's own host (2026-12-04 ~15:50Z).

| abs path | size (bytes) | sha256 | why not copied |
| --- | --- | --- | --- |
| /var/tmp/yihou/aklr_node/aklr_20261204-101611.bundle (same name on NFS /shared_nfs/yihou/aklr_node_20261204/src/) | 55534946 | 1f912a1c7b6dd65f4eec7ef2a77712c7a1a6aef02179e573fa7142f35acdca0f | AKLR git bundle > 4 MB; content = upstream main + fork branches (patches/ has the diffs) |
| /var/tmp/yihou/aklr_node/aklr_20261204-101755.bundle (same name on NFS /shared_nfs/yihou/aklr_node_20261204/src/) | 55665410 | 99669db0bdad7d4bfbb578a2efd9f440d7d5a83bda278970f13ffb043edbe285 | AKLR git bundle > 4 MB; content = upstream main + fork branches (patches/ has the diffs) |
| /var/tmp/yihou/aklr_node/aklr_20261204-111048.bundle (same name on NFS /shared_nfs/yihou/aklr_node_20261204/src/) | 55970445 | 3395f91682a066e24ff180f6733ce80f6fa57743cfcd2cea226362fa192d9cee | AKLR git bundle > 4 MB; content = upstream main + fork branches (patches/ has the diffs) |
| /var/tmp/yihou/aklr_node/aklr_20261204-111901.bundle (same name on NFS /shared_nfs/yihou/aklr_node_20261204/src/) | 55973574 | 71fedf9a6aa03a5a006d7862652782087056c3848a473106ffa3056b547a7188 | AKLR git bundle > 4 MB; content = upstream main + fork branches (patches/ has the diffs) |
| /var/tmp/yihou/aklr_node/aklr_20261204-143801.bundle (same name on NFS /shared_nfs/yihou/aklr_node_20261204/src/) | 56130758 | 9e6f2645b7b5fa01f673e8010b6944f1278663b13ee504113d3ac9616c8d52af | AKLR git bundle > 4 MB; content = upstream main + fork branches (patches/ has the diffs) |
| /var/tmp/yihou/aklr_node/aklr_20261204-151122.bundle (same name on NFS /shared_nfs/yihou/aklr_node_20261204/src/) | 56131608 | 2eec6c735b83cf68becaea10efdd68745b74fec32555366d70fcba69b991bb96 | AKLR git bundle > 4 MB; content = upstream main + fork branches (patches/ has the diffs) |
| /var/tmp/yihou/aklr_node/aklr_20261204-151243.bundle (same name on NFS /shared_nfs/yihou/aklr_node_20261204/src/) | 56141637 | de7c3ce87fc86b7e07c2443da1fe5175a57157de6e4b5c5ba7e38729e04202f4 | AKLR git bundle > 4 MB; content = upstream main + fork branches (patches/ has the diffs) |
| /shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-nax2-2p1d4-stickyp2-mr1024-m085d084/stages.txt | 5007758 | f121c72216092e53dbb0d033835f426402b92318cf2107aee74ccb48c7badd20 | stage trace > 4 MB |
| /shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-nax3-2p1d4-stickyp2-mr1024-m085d084/stages.txt | 4818028 | 83b4a7d858e3757d45e3a52a9cb1798232b4a32c4f96436ffcde1ee892293a24 | stage trace > 4 MB |
- Local sha256 of /var/tmp/yihou/aklr_node/aklr_20261204-151243.bundle = de7c3ce8... (matches NFS). Other local bundles not re-hashed; NFS hashes shown.
- Not enumerated: server logs inside the alf3/aln3 run dirs (A/B still running).
- nax3 stages.txt was still being written when hashed (mtime 15:48Z; stack was up); its sha256 is a point-in-time value.
