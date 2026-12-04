# How to re-verify / resume (part 11, ops)

Nothing here is an experiment. These commands re-check the recorded facts read-only. Run from this host (a16-19).

```bash
# 1. deleted paths are gone (expect 9 x "gone")
while read p; do [ -e "$p" ] && echo "EXISTS $p" || echo "gone $p"; done < /var/tmp/yihou/del_list_20261204.txt

# 2. assets backup intact vs this part's manifest (expect no output)
cd /var/tmp/yihou/dsv41_decode_kf_assets_backup_20261204 && sha256sum --quiet -c <PART>/results/assets_backup_20261204.sha256

# 3. NFS packup backup file list vs local packup (expect only GIT_SLIM.md, GIT_SLIM_FILES.txt local-only)
~/.claude/skills/machine-pool/scripts/spur_remote.sh \
  'cd /shared_nfs/yihou/dsv41_decode_kf/packup_backup_20261204/dsv41_decode_kf_20261202.packup_20261204 && find . -type f | sort' \
  | grep '^\./' > /tmp/<own-scratch>/nfs.txt     # write into your own yihou scratch dir
comm -3 <PART>/results/packup_20261204_local.files.txt /tmp/<own-scratch>/nfs.txt

# 4. quota
df -h /home/yihou

# 5. pool state for the two live jobs (read-only)
grep -E 'r-1204165418-94dd|r-1204231049-2b9d' /home/yihou/machine-pool/events.log | tail
python3 -c 'import json;d=json.load(open("/home/yihou/machine-pool/util-scan.json"));print({k:v["last"] for k,v in d["jobs"].items()})'
```

`<PART>` = this directory. Never re-run `scripts/del_20261204.sh` (targets already deleted; it is a record).

Restoring a deleted item (all have second copies, per the garbage report SAFE table):
- calibprof repo: `git clone` github jiejingzhangamd/rocm-systems, checkout ae7c95f4aa (branch diag/rocm72-capture-node-map-v35);
  source tarball also on NFS `/shared_nfs/yihou/dsv41_decode_kf/calib_profiler`.
- aiter_main_826369e9a: NFS `refs/aiter_main` (HEAD 826369e9ab3f). aiter_img_581579ab: public aiter 581579ab (= W/prep/aiter_src).
- round2_refs / aklr_clone: NFS `refs/round2_refs`, `refs/aklr_clone`.
- src_5d5: sglang 5d521f0d2a (public; also `yihou/dsv41_sglang_pd_20261127/research/nightly_why/sglang_git`).
- calibprof/stage: NFS `calib_profiler`. kit/local_test/{nfs_mirror,preflight}: regenerable by the round-1/2 kit dry-run.

Resume for the in-progress nodes: see STATUS.md.
