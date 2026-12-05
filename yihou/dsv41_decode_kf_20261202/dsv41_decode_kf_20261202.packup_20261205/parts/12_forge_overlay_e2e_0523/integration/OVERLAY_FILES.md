# Overlay files per arm (md5 first 8 hex; generated 2026-12-05 from the NFS copies under nfs_overlays/)

| file | overlay6_0523 (alk6/alk9, 4-op) | overlay6_0523_notopk (alk11) | overlay6_0523_idx (gate_idx5, alk12) | overlay6_0523_idxoff (alk7) |
|---|---|---|---|---|
| ab_overlay6/HITS_EXPECTED.md | 0055528a | 0055528a | 0055528a | 0055528a |
| ab_overlay6/_compat_0523.py | 347067c9 | 347067c9 | 31467d55 | 31467d55 |
| ab_overlay6/_kfov_kf10.py | - | - | 8df3b2cc | 8df3b2cc |
| ab_overlay6/_ov_gemm.py | 491a67e5 | 491a67e5 | 491a67e5 | 491a67e5 |
| ab_overlay6/_ov_indexer.py | aacd0183 | aacd0183 | d253ed59 | d253ed59 |
| ab_overlay6/_ov_mhc.py | 5bb36fb7 | 5bb36fb7 | 5bb36fb7 | 5bb36fb7 |
| ab_overlay6/_ov_moe.py | eae852ec | eae852ec | eae852ec | eae852ec |
| ab_overlay6/_ov_smla.py | 6d5b4889 | 1a111aea | 6d5b4889 | 6d5b4889 |
| ab_overlay6/_ov_topk.py | 65510dac | 65510dac | 65510dac | 65510dac |
| ab_overlay6/build_topk_main.sh | 224d51c0 | 224d51c0 | 224d51c0 | 224d51c0 |
| ab_overlay6/check_hits.py | 08141338 | 08141338 | 08141338 | 08141338 |
| ab_overlay6/kf10_topk.py | - | - | 67bf432f | 67bf432f |
| ab_overlay6/sitecustomize.py | 981dfb4d | 981dfb4d | 981dfb4d | 981dfb4d |
| ab_overlay6/smoke_idx_0523.py | - | - | 85f7624c | 85f7624c |
| ab_overlay6/smoke_kfov5.py | f9ef1303 | f9ef1303 | f9ef1303 | f9ef1303 |
| ab_overlay6/smoke_topk_main.py | 42c99639 | 42c99639 | 42c99639 | 42c99639 |
| ab_overlay6/smoke_topk_path_0523.py | 91eff55d | - | 91eff55d | 91eff55d |
| ab_overlay6/test_ov_smla_hitkeys.py | 4e43ef9d | - | 4e43ef9d | 4e43ef9d |
| ab_overlay6/topk_main_manifest.sha256 | 5ee20601 | 5ee20601 | 5ee20601 | 5ee20601 |
| build_topk_0523.sh | e7373061 | - | e7373061 | e7373061 |
| build_topk_0523.sh.disabled | - | e7373061 | - | - |
| smoke_idx_0523_run.sh | 83675811 | - | 83675811 | 83675811 |
| summarize.py | 5ffd5e3c | 5ffd5e3c | 5ffd5e3c | 5ffd5e3c |
| env.txt | ddb6b9bf | 29251b5c | 70680269 | 25023ef3 |
| mounts.txt | c23a1939 | 6f60dc26 | 26ea9a05 | 37323995 |
| zz_kfov6_0523.pth | bbc0e211 | 84694cfc | 7e99f81f | 13eebb52 |
| GATE_READY | - | - | 0459596b | d0272920 |

## These are the NFS files as of the copy (2026-12-05 ~11:20Z), not necessarily as run
How each arm got its files: `chain_env.sh` copies `$OVL_DIR/.` node-local (`/mnt/m2m_nobackup/yihou/aklr_node/overlay/<tag>`)
at arm start and mounts that copy read-only on D. The node-local copies were not synced to NFS and the node was cleaned
10:38Z, so the as-run copies are gone. Evidence for each arm (NFS mtimes, `ls --time-style=full-iso`, read 11:2xZ):
- alk11 (copied ~08:51:46Z from overlay6_0523_notopk): every file in that dir has mtime <= 08:51:45Z -> the files above are as run.
- alk12 (copied 09:40:12Z from overlay6_0523_idx; gate_idx5 copied 09:37:53Z): only `ab_overlay6/_ov_smla.py` and
  `ab_overlay6/test_ov_smla_hitkeys.py` changed afterwards (10:39:29Z, forge2: bucket `smla_orig_big`). alk12's hit keys
  contain the unbucketed `smla_orig_big` (results/kfov_hits_alk11_alk12.md), consistent with the pre-10:39Z file. The
  pre-10:39Z `_ov_smla.py` of the idx dir was not preserved on its own; the only pre-10:39Z copy kept is md5 1a111aea
  (overlay6_0523_notopk, mtime 03:52:13Z, = NFS port0523/ovl_0523). Whether the idx dir held exactly 1a111aea before 10:39Z
  is NOT verified (unknown; it would need the node-local copy, which no longer exists).
- alk9 (07:44Z, overlay6_0523) and alk7 (08:41Z, overlay6_0523_idxoff) ran the PRE-fix `_ov_topk.py` (the fix 65510dac is
  dated 08:51:15Z). The pre-fix file is not kept anywhere I found (gap); its defect is described in notes.md.
