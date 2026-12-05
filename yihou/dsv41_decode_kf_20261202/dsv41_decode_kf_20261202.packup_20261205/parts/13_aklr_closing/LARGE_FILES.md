# LARGE_FILES - part 13 (referenced, not copied)

Fetch from crusoe NFS (not mounted on the workstation) by streaming, read-only:
`~/.claude/skills/machine-pool/scripts/spur_remote.sh 'tar -C <dir> -cf - <relpath>' | tar -xf - -C <dest>`

## 1. Run-dir files > 1 MB of the 13 runs (alf3 aln3 alm3 aln5 alf6 aln6 alm6 nax10 alk6 alk7 alk9 alk11 alk12)
`results/run_dirs_large_files.txt`: 97 files, 8.97 GB total; columns = size bytes, sha256 (only for > 4 MB; `-` otherwise),
absolute NFS path under `/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/`. Typical per run: `-c320/bench/aiperf_artifacts/
server_metrics_export.json` (~620 MB), `profile_export.jsonl` (~91-97 MB), timeslices csv/json, `stages.txt` (~72 MB),
`router.log` (~10 MB), P0/P1/D0 `server.log` (~3.7-4.1 MB). The D0 server.log of each run IS copied (gzip) as
`results/run_dirs/<run>/d0_server.log.tgz`.

## 2. Overlay directories used by the overlay arms (D only)
| dir (crusoe NFS) | bytes | sha256 of sorted per-file sha256 list | used by |
|---|---|---|---|
| /shared_nfs/yihou/aklr_node_20261204/overlay6_0523 | 4,323,779 | a5ce8a2883e95881f46c11eaf9478855c2efa71ae2b4d0e99ef5cf41163fdae1 | alk6, alk9 |
| /shared_nfs/yihou/aklr_node_20261204/overlay6_0523_notopk | 4,315,911 | 53aa648b27fce5b7660069c3d1b6094aac7c09e1ed5331c62ea6235be7d5f6b6 | alk11 |
| /shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx | 282,210,558 (incl. flydsl 0.4.2) | d28717f016543b3bc03716e357d38d798a65b73360ac78c53e7f1cdf3c25ca16 | alk12, gate_idx2-5 |
| /shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idxoff | 282,210,529 | 0a5cebde5af40bf11723c835fa54e938bc8f74b963bbac3a7e4a9771d0f1f438 | alk7 |
Hash recipe: `find <dir> -type f | sort | xargs sha256sum | sha256sum` (taken 2026-12-05 ~11:35Z; overlays written 08:51-08:52Z).
Sources of these overlays (shims, sitecustomize, compat, port0523) belong to the Forge-overlay part of this packup.

## 3. AKLR git bundles (main + fork branches, input of each validate/A/B)
| file | bytes | sha256 |
|---|---|---|
| /var/tmp/yihou/aklr_node/aklr_20261204-151243.bundle (v3-221 r3, v3-158 rid 4/5) | 56,141,637 | de7c3ce87fc86b7e07c2443da1fe5175a57157de6e4b5c5ba7e38729e04202f4 |
| /var/tmp/yihou/aklr_node/aklr_20261205-034920.bundle (staged for rid 4) | 57,077,522 | 601a68338dfbd02eab18e88b4ee3a25e51fc6d9140b40304322f883b532ba63b |
| /var/tmp/yihou/aklr_node/aklr_20261205-045217.bundle (rid 6, heads in results/local_merge/) | 57,364,844 | 0a2eafe0e6a25a20664a362a21d839555da9b3b9ae24939539476431b20f9a8c |
NFS copies: `/shared_nfs/yihou/aklr_node_20261204/src/` (624 MB, all bundles + LATEST). Every PR commit is also on GitHub
(fork dorado269/AKLR branches dsv41-decode-<op>) and as format-patch in `patches/<op>/`.

## 4. Local working trees not copied (workstation)
- `/var/tmp/yihou/aklr_node/mirror` (79 MB, bare mirror incl. AKLR main 13fecdce and b2bea5af), `merge_wt_*` worktrees,
  `dry_out/` (13 MB dry runs), `ovl_check/` (14 MB overlay tar checks), `sgl_cmp/` (sglang 297e54fd source).
- `/var/tmp/yihou/aklr_pr/<op>/` venvs, caches, `sglang_0523/` sources, `kernel_src*`, `r3/work/` (smla aiter work tree),
  `*.bundle` under `indexer/r3/bundles` (excluded from `patches/<op>/porting/`).

## 5. Copied files 1-4 MB inside this part
- `results/nfs_results/results/crsuse2-m2m-v3-158/gate_idx{2,3,4,5}/a_topk_build.log` (2.9 MB each, aiter top-k JIT logs).
- `results/coverage/cov/aln3.d0.aklr.txt` (1.0 MB, AKLR_TRACE lines of aln3 D).
