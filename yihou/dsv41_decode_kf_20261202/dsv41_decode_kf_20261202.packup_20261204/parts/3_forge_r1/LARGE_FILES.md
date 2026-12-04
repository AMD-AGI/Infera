# LARGE_FILES: not copied into this part (user decides)

Rule: files > 4 MB and logs > 1 MB are listed, not copied. sha256 computed at pack time (2026-12-04) on the crusoe
login node (read-only) or locally; NFS files > 2 GB: size + mtime only (sha256 not computed). Full lists:
`large_manifest/`.

## A. Crusoe NFS (single copy unless stated; see ASSETS.md)

| path | size (bytes) | sha256 / mtime | why it matters |
|---|---|---|---|
| /shared_nfs/yihou/dsv41_decode_kf/kfcap_v3121/logs/kfcap.log | 1161405 | 2c0e4d51145a6b06f8f82ee21a0771e580a922844a226e456c9a7a2e193daf9c | capture log (run 3 + wave timings); log > 1 MB |
| /shared_nfs/yihou/dsv41_decode_kf/forge_status_campaigns/final_20261203/forge_results.tgz | 36958124 | 57d786bd0865eedc0fda263386aead60169c4374985e401b6d4208282aed1c57 | round-1 Forge results from node $FR (< 5 MB files: campaign configs, events, round notes, remeasure src); node-local originals deleted with node cleanup -> only copy |
| /shared_nfs/yihou/dsv41_decode_kf/forge_status_campaigns/live/<op>/state/ (5 dirs) | 39801700 total dir | dir hashes below ("Round-1 live state dir hashes") | live KEEP sync incl. ws/engine snapshots; small files (anchor json, ANCHOR_* markers, phase) copied to results/nfs_status/forge_status_campaigns/live_small/ |
| /shared_nfs/yihou/dsv41_decode_kf/t3_abc_20261203/ab_overlay2_kit/{cache,home} | ~9.6 MB dir | not hashed | Triton/aiter JIT caches of the arm-B overlay; regenerable; code part copied |
| /shared_nfs/yihou/dsv41_decode_kf/forge_kit/ | 242 MB dir | not hashed | NFS-staged kit + Hyperloom/AKLR checkouts + skill copy; re-staged 15:07Z for round 2 (not the round-1 bytes, notes N1) |
| /shared_nfs/yihou/dsv41_decode_kf/forge/{img_src,src,stage} | 158 MB + 241 MB + 0.37 MB | not hashed | first `forge` agent's staging (superseded by forge2 kit) |

### A2. Captured DSA indexer chains `/shared_nfs/yihou/dsv41_decode_kf/kfcap_v3121/idx/` (63 files, 56449264394 bytes = 56.4 GB)
Why: the only real-text indexer inputs (kind page8/plain/source x L 4k..307k x rows); the indexer workset replays them
(`scripts/kit/build/ops/op_idx.py`). Owner root (written from the container). Recapture = sec. 2 of REPRODUCE (GPU hours).

| file | size (bytes) | mtime (UTC) | sha256 (or 'size+mtime only, > 2 GB') |
|---|---|---|---|
| idx.page8.pid514.R144.L8402.0.pt | 387867591 | 2026-12-03T06:53:36 | e59848e89172e931d227698382db24735aaf616061ace2f7c34ab6423ed525eb |
| idx.page8.pid514.R72.L8552.0.pt | 383359777 | 2026-12-03T06:53:40 | 689f931b97f0a910fdbc435d2d67d61d15c8a392fbd52fc48a17a9f7720c5869 |
| idx.page8.pid515.R12.L131354.0.pt | 3765764845 | 2026-12-03T07:06:36 | size+mtime only, > 2 GB |
| idx.page8.pid515.R12.L307266.0.pt | 5776017437 | 2026-12-03T07:06:43 | size+mtime only, > 2 GB |
| idx.page8.pid515.R120.L131138.0.pt | 3774302035 | 2026-12-03T06:53:46 | size+mtime only, > 2 GB |
| idx.page8.pid515.R192.L8306.0.pt | 390797127 | 2026-12-03T06:53:50 | b689d900c1336ebdca5c871a06e4ec507324911a5f3c9cb42d361783b1afddaa |
| idx.page8.pid515.R24.L131330.0.pt | 3766750701 | 2026-12-03T07:06:49 | size+mtime only, > 2 GB |
| idx.page8.pid515.R24.L8642.0.pt | 380325793 | 2026-12-03T06:53:53 | 9fca61a6bae5b30c44f9a34d9fd993d91d8ba5050260397e17742b400b69a999 |
| idx.page8.pid515.R6.L131366.0.pt | 3765292999 | 2026-12-03T07:06:54 | size+mtime only, > 2 GB |
| idx.page8.pid515.R96.L131186.0.pt | 3772407981 | 2026-12-03T06:53:59 | size+mtime only, > 2 GB |
| idx.page8.pid516.R12.L8678.0.pt | 379567777 | 2026-12-03T06:54:02 | e68bbb386749a8a16b78baff65a0f02d161766cdf29b0612b53a74fa49a54376 |
| idx.page8.pid516.R240.L8198.0.pt | 393709255 | 2026-12-03T06:54:06 | 5709ac8fc5c2335bf6d0c49f97c16622c7100d0f7c7b6deb099918b0995ab27f |
| idx.page8.pid516.R6.L8540.0.pt | 378631035 | 2026-12-03T06:54:09 | 03105c223011f7400952c9b9a74ded752efd357906cbb80eae2cd7157874d147 |
| idx.page8.pid516.R96.L8498.0.pt | 384877089 | 2026-12-03T06:54:12 | 42054ad2539ca7f37d24ef085e0590ea1cddff215f3fffde12b8e8e4e26345e3 |
| idx.page8.pid517.R120.L8450.0.pt | 386393799 | 2026-12-03T06:54:16 | 5028a15f614533484d3acf1b95e3ccd768ff063b87bdc0095bb991f27abf98eb |
| idx.page8.pid517.R144.L131078.0.pt | 3820090963 | 2026-12-03T06:54:22 | size+mtime only, > 2 GB |
| idx.page8.pid517.R24.L307242.0.pt | 5785832157 | 2026-12-03T07:07:00 | size+mtime only, > 2 GB |
| idx.page8.pid517.R48.L131282.0.pt | 3776444205 | 2026-12-03T07:07:06 | size+mtime only, > 2 GB |
| idx.page8.pid517.R48.L8606.0.pt | 381843105 | 2026-12-03T06:54:25 | af72a635610612a4f641b8c60db685a4316a50a02c15b90732999fe085ffa60e |
| idx.page8.pid517.R6.L307278.0.pt | 5784057079 | 2026-12-03T07:07:12 | size+mtime only, > 2 GB |
| idx.page8.pid517.R72.L131234.0.pt | 3778329517 | 2026-12-03T07:07:18 | size+mtime only, > 2 GB |
| idx.plain.pid514.R12.L65677.0.pt | 118574122 | 2026-12-03T07:07:19 | 9f757455654d7af9f55ff7a1318b4347bb7eabd0403efc9af95551fce9fb6f24 |
| idx.plain.pid514.R6.L65683.0.pt | 118238099 | 2026-12-03T07:07:19 | a3347bae1b6774e4cab79f5513ad50b51935a9b6d403d3ed8b653674b88efcbc |
| idx.plain.pid515.R12.L4339.0.pt | 12377619 | 2026-12-03T06:54:26 | 4ef77d0e52dcb46d81dc5c6fc4edfba6a772d1b212bfa6d4a92b19835be4141c |
| idx.plain.pid515.R120.L65569.0.pt | 124372673 | 2026-12-03T06:54:27 | 4e1223546427e8eaef313691dba31fc4d0d30c881e8b8481f17afe3fda8e22fc |
| idx.plain.pid515.R72.L65617.0.pt | 121687146 | 2026-12-03T07:07:20 | 2150d3128e3938de914e4b14fef0556f985b2cdd47890dd2378718443d4336b3 |
| idx.plain.pid516.R12.L153633.0.pt | 181614785 | 2026-12-03T07:07:21 | d714d4f1fce88d8323b22305de954a29a519a7230b0eee8036e5b554cc2565db |
| idx.plain.pid516.R144.L4201.0.pt | 18242090 | 2026-12-03T06:54:28 | 3065128461fd5fad066c8b975d1b19f971daeed1e12b042f63ef7d2574c62869 |
| idx.plain.pid516.R144.L65539.0.pt | 127090817 | 2026-12-03T06:54:29 | 73191dba0ee104588c28c22d4d2555adb0aae0818c200585ff9063f2102005f4 |
| idx.plain.pid516.R192.L4153.0.pt | 20374698 | 2026-12-03T06:54:30 | 32eae0f7fc6998fbe2c477d2a408626dec84cdfaaa0eb7271991fc955b01bad3 |
| idx.plain.pid516.R24.L4321.0.pt | 12910547 | 2026-12-03T06:54:30 | 777be657a979e51d33700dc8caf2ebb2f1a599a5b1af3f48878e834fd11d0d98 |
| idx.plain.pid516.R24.L65665.0.pt | 119245290 | 2026-12-03T07:07:22 | e5e5af7fb1c5f34dc23babde69f6bf463ab8bc6a0d7d0b36f3739b1e9b8bbd72 |
| idx.plain.pid516.R240.L4099.0.pt | 22507242 | 2026-12-03T06:54:31 | 48ef9fa643592c9b51a01c34c8ed628165658a3e7a8db07391f7ee54973c502e |
| idx.plain.pid516.R48.L65641.0.pt | 120588138 | 2026-12-03T07:07:23 | bae0114a270335aef3a6db3c79cb3309fca77262ba5aef19506462f4e91a725c |
| idx.plain.pid516.R6.L153639.0.pt | 181180074 | 2026-12-03T07:07:23 | fb5aa78a2e5787f7bca7555db68d5757b065ff82bfe1900f12a58caeb706bd9b |
| idx.plain.pid516.R6.L4270.0.pt | 12093308 | 2026-12-03T06:54:32 | 8ee557a974dc76241a0acbe91b54f18527b38c578aafd6b5a64ea23ad1b80031 |
| idx.plain.pid516.R72.L4276.0.pt | 15043155 | 2026-12-03T06:54:33 | 364a6a377f5519df64f29a64115c505bff1fedbca83476614c8d13f54cdcd176 |
| idx.plain.pid516.R96.L4249.0.pt | 16109523 | 2026-12-03T06:54:34 | ec6fb0a51c6ea7269d9d9d1af28377c6176fe881598a223d71bcb11881be6258 |
| idx.plain.pid516.R96.L65593.0.pt | 123273706 | 2026-12-03T06:54:35 | 1d83dae80d663b8c6854c7d53fe73494b3f6c91c7f28f1c64046719ea4647809 |
| idx.plain.pid517.R120.L4225.0.pt | 17175722 | 2026-12-03T06:54:35 | 43026a088b2863ffce724f7d0bad0d82cf70f0b54935ee57fdfc7dc1039f01fe |
| idx.plain.pid517.R24.L153621.0.pt | 182483905 | 2026-12-03T07:07:24 | 4c07f27dbf3641bc6b25c2d4a4b247f27389e1ea82e34075d2128097aa38a468 |
| idx.plain.pid517.R48.L4303.0.pt | 13976915 | 2026-12-03T06:54:36 | 585587e8f2a3f289c460193f0cef60105d8992833459af781a41dcd3358e98f6 |
| idx.source.pid514.R12.L131354.0.pt | 237111233 | 2026-12-03T07:07:26 | 2320060a1d0f33ef14761b4c19f5ec04c0723644c4501702bd9df99c3f3685ee |
| idx.source.pid514.R12.L8678.0.pt | 24718217 | 2026-12-03T06:54:38 | e9f4e8540279984ad7f385b6abfa553748b86d398e874059fd2825802b5964f9 |
| idx.source.pid514.R240.L8198.0.pt | 44376357 | 2026-12-03T06:54:39 | 91452f3a0eb9ca7dd3f49b91c6e368e404b47473e2c48c4d0872e213c9811dec |
| idx.source.pid514.R6.L131366.0.pt | 236455269 | 2026-12-03T07:07:27 | 69f553a6a2f5ddd0bc5c922053d31a481ad2580634a7a7e70cbe7ebb4512eb0e |
| idx.source.pid516.R120.L131138.0.pt | 251174045 | 2026-12-03T06:54:41 | ad56b12d452351c9cb6935d61e5870699d6929bdea6056bbd313427c25db362f |
| idx.source.pid516.R120.L8450.0.pt | 34029669 | 2026-12-03T06:54:42 | 2120cd9d70920b89b3fa9738f4d0c769f92edf310e8564a07de7633f2b5f918a |
| idx.source.pid516.R144.L131078.0.pt | 253796573 | 2026-12-03T06:54:44 | ca7b2e31c2acf6f85b558c53c8e1e5d69ec628669fc96f135cba462bfc520295 |
| idx.source.pid516.R24.L131330.0.pt | 238421953 | 2026-12-03T07:07:29 | 580f8a0162a933aa8f8ff1356d8ae0c187616d66b30a8dbdc27e2f5a3e734bac |
| idx.source.pid516.R24.L307242.0.pt | 364899137 | 2026-12-03T07:07:30 | 9fcf9eb5bced4f8120b9f2ae0fc84e4037b081f673bad54ee13433454d4b186e |
| idx.source.pid516.R48.L131282.0.pt | 241044417 | 2026-12-03T07:07:32 | d87de3e1ec55076082ce01756d96c2802e060b89e19940d773d6df97c4367eac |
| idx.source.pid516.R48.L8606.0.pt | 27821961 | 2026-12-03T06:54:46 | 5f828763d934983a4a6e2c14d23fe16f0318c3b5c8aa205423bb1a02b88ea506 |
| idx.source.pid516.R6.L307278.0.pt | 362338789 | 2026-12-03T07:07:33 | 78a2894cc8ca5211ee59954da39457cd9298369f7dc5afa5105e367d7f4311e0 |
| idx.source.pid516.R6.L8540.0.pt | 24165677 | 2026-12-03T06:54:47 | 98d9f61740e27732cbda5130015491cb8d706ebd1a6e00c6cd1a708eda188a4b |
| idx.source.pid516.R72.L131234.0.pt | 243666497 | 2026-12-03T07:07:35 | fef8a4ad76507c5831394c4a8022d4131096251fc217f83ec6d3ede83660d4d0 |
| idx.source.pid517.R12.L307266.0.pt | 363192705 | 2026-12-03T07:07:37 | 1a1c6771758178fbd084111075baf458df4eb81de87b05b7e03f87e93a010609 |
| idx.source.pid517.R144.L8402.0.pt | 36099173 | 2026-12-03T06:54:49 | 716ad78d4df496afe3328ecda4c8630e9d57d12725e3cb5308b156333e887223 |
| idx.source.pid517.R192.L8306.0.pt | 40237797 | 2026-12-03T06:54:51 | 4aa4ea4c7245c80fef18c4a2a08b56fc1134daaaf44a03a4c1641d23f48773db |
| idx.source.pid517.R24.L8642.0.pt | 25752457 | 2026-12-03T06:54:52 | 9acd6b3aa1b24f634650f80e82e1873640dce167934bf471660fc6ab168a4c5a |
| idx.source.pid517.R72.L8552.0.pt | 29891081 | 2026-12-03T06:54:54 | 846baebd1677b9ffaf2b38d5458814f074654aed15b6b4f93c7b8b6a7886da76 |
| idx.source.pid517.R96.L131186.0.pt | 246288961 | 2026-12-03T06:54:55 | 9a9178d0f898ad3fab21c029dee8c7344362a22619d9ffbdb1c36f993ecb7f4e |
| idx.source.pid517.R96.L8498.0.pt | 31960585 | 2026-12-03T06:54:57 | 871c6bcbbe0a260f1db8591086d53885c110b9763d04cb92b4f2414b6919c617 |

## B. Local (dev host a16-19)

| path | size | sha256 | why |
|---|---|---|---|
| /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/forge/kit/local_test/preflight/sources/aklr-fallback-5d59c935e7e4/.git/objects/pack/pack-e34add6edb23d22d89a684f16fb4a8d760255627.pack | 89389077 | 6f222125924fbd7ef097b416d2dc329a8809dba7cc9f989d3cfbc86069c4aa75 | KB option B source (AKLR 5d59c935, not used); git pack, reproducible from GitHub |
| /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/forge/kit/local_test/preflight/sources/hyperloom-fa94e001b88d/.git/objects/pack/pack-6f82dd467a89b65db241b028c17bd0faf6f51a94.pack | 12158428 | 27ebd52c37c1936231526a80d0c4f077630e5600cf259167d49d3c1935915013 | KB option B Hyperloom fa94e001 (not used) |
| /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/forge/kit/local_test/preflight/sources/hyperloom-fa94e001b88d/.git/objects/pack/pack-fa45a2a6474f22f83909e8961d2924925f8973e2.pack | 21277359 | 3bfa5416ec6136ca1f05650ef329ed778a851cb8094834e11070409020adb2dd | same |
| /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/forge/kit/local_test/nfs_mirror/yihou_forge_kit/src/{aklr,hyperloom}/.git/objects/pack/*.pack | same 3 packs | same 3 hashes (verified equal) | dry-run NFS mirror; duplicates |
| /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/forge/src/aklr (git, 3e4ed98) and /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/forge/src/hyperloom (git, 7d51b4af) | 242 MB | commits recorded, trees not hashed | KB option A sources used by round 1; public repos AMD-AGI/AKLR, AMD-AGI/Hyperloom; do not copy (task rule) |
| /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/prep/aiter_src | 263 MB | git tree, not hashed; HEAD 581579ab51ca26ddd4a08a6aa6aa983a78aaf276 (origin https://github.com/ROCm/aiter.git, clean, submodule 3rdparty/composable_kernel not initialised) | aiter checkout read by make_ws.py (`AITER_FULL`) and by part 2 step 1; re-clonable at that commit (REPRODUCE sec. 1.0) |
| /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/research/sgl5d5/python | 69 MB | not hashed; not a git repo | sglang 5d521f0d2a python/ tree read by make_ws.py (`SGL_FULL`); regenerable from a sglang checkout at 5d521f0d2a (REPRODUCE sec. 1.0) |
| /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/forge/img_src/{aiter,sglang} | 76 MB | not hashed | sources extracted from the image; make_ws.py input; regenerable from the image digest |
| /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/forge/kit/local_test/{capture_test_*,node_test_*,mtest_yihou} | ~1.2-1.3 MB each | not hashed | CPU test outputs of the kit tests; regenerable |

## Round-1 live state dir hashes (added 2026-12-04, read-only on the crusoe login node)
Method (same as part 5): `cd <dir> && find . -type f -readable -print0 | sort -z | xargs -0 sha256sum | sha256sum`.
Caveat: the `engine/` subdirs are owned by root (mode 755) and many files under `engine/forge_experiments/` are NOT readable
by yihou; those files are excluded from the hash and counted below, so the hash covers the readable files only.
Base: `/shared_nfs/yihou/dsv41_decode_kf/forge_status_campaigns/live/<op>/state`.
| op | files | unreadable (excluded) | bytes (du -sb) | sha256 of the sorted readable list |
|---|---|---|---|---|
| dsv41_indexer_decode | 223 | 85 | 4262142 | fd507684be5ae5235b8031d8c16b8f25fc88f1bfb3659d4c182dfdc32e4f5455 |
| dsv41_mhc_boundary_decode | 389 | 139 | 7529152 | 2c971f78a20f53263aa617865b085cd43c42de8c4063d1aabd03bef10de7ebf0 |
| dsv41_moe_experts_decode | 354 | 138 | 10617422 | 47aa1afc87cfb78dc2328fbb360a065bd44e92471cf0c0bceb96965fb04d9301 |
| dsv41_mxfp8_gemm_decode | 334 | 147 | 11210858 | be822a3a5a976b41d4a13a2636123bd2a1a863d2c966e430bdef1318e15ca25a |
| dsv41_sparse_mla_decode | 274 | 101 | 5566527 | a6c69ada7e7d6400bfd4a098ccd12edfc48b8f5813655a5a906487583f94ab88 |
The du -sb total (39,186,101) differs from the 39,801,700 recorded above; the earlier figure's method is not recorded.
