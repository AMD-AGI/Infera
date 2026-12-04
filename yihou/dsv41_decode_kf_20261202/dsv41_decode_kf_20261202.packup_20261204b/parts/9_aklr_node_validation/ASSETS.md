# ASSETS - part 9 (where each asset lives; SINGLE-COPY = no second copy known to me)

| asset | location | copied here | single-copy? |
| --- | --- | --- | --- |
| node kit (scripts) | /var/tmp/yihou/aklr_node/kit (a16-19) | scripts/kit (full) | no: also NFS kit_20261204-154141 (identical) |
| kit snapshots (24) | /shared_nfs/yihou/aklr_node_20261204/kit_* | only latest (results/kit_snapshots/kit_20261204-154141); all listed with a content hash in results/kit_snapshots/nfs_manifest.txt | NFS only for the older ones |
| AKLR source bundles (7, ~56 MB each) | /var/tmp/yihou/aklr_node/aklr_*.bundle and /shared_nfs/yihou/aklr_node_20261204/src/*.bundle | no (LARGE_FILES.md); heads files copied | no (2 copies; latest sha256 matches) |
| AKLR local mirror + merge worktrees | /var/tmp/yihou/aklr_node/{mirror,merge_wt*} | merge logs + diffs (patches/) | **SINGLE-COPY** for local/dsv41-all* refs (never pushed by design); op branches are on fork dorado269/AKLR |
| AKLR PR branches | github dorado269/AKLR dsv41-decode-{mhc,gemm,smla,moe,indexer}; PRs AMD-AGI/AKLR #510-#514 | patches/aklr_dsv41-decode-*.vs_main.diff | no |
| combined 5-op merge c5d8d2ae | mirror ref local/dsv41-all(-20261204-151211); bundle aklr_20261204-151243 | patches/aklr_local-dsv41-all_c5d8d2ae.vs_main_43c6b8b4.diff | bundle on NFS + local |
| validated checkouts (with measured schemas) | node-local /mnt/m2m_nobackup/yihou/aklr_node/src/<op>.pr.<stamp> (v3-221; v3-136 released) | measured schemas via validation-report/schemas copies | v3-136 node-local copies gone with the node (not checked); report schemas copied |
| validate reports, RESULT, combined.log, pd/*.md | /shared_nfs/yihou/aklr_node_20261204/results/<host>/ | results/nfs_results (full, 8.4 MB) | no |
| v3-221 node-local results (newer than NFS) | /mnt/m2m_nobackup/yihou/aklr_node/results on v3-221 | results/node_live_v3-221 (combined.log, pd, prep at 15:51Z) | node-local until next sync_results |
| PD run dirs nax1/nax2/nax3/alf2/aln2 | /shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/s16-<tag>-2p1d4-stickyp2-mr1024-m085d084 | small files (<= 1 MB) in results/pd_run_dirs | NFS only for stages.txt of nax2/nax3 (LARGE_FILES.md) |
| gem_0523 overlay + libhip_gem_alloc.so | /shared_nfs/yihou/aklr_node_20261204/gem_0523 | patches/gem_0523/libhip_gem_alloc.so; overlay .py = scripts/kit/overlays_0523/gem (same sha256) | no |
| 0.5.23 overlay diffs (gem, engram e1) | scripts/kit/overlays_0523/*.diff | patches/*_vs_297e54fd.diff | no |
| gpu-burn jsonl (v3-136) | /shared_nfs/yihou/aklr_node_20261204/gpuburn/crsuse2-m2m-v3-136 | no (not task evidence) | NFS only |
| InferenceX client | /shared_nfs/yihou/aklr_node_20261204/src/inferencex-e2e (IX_SHA 8f29d8dc in env.sh) | no | upstream git |
| model weights | /shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash; node copy $LOC/models | no | no |
